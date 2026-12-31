#!/usr/bin/env python3
"""Host memory pressure: keep MemAvailable near a target so the kernel keeps reclaiming and compacting.

    python3 host_pressure.py --target-gb 24 --seconds 600            # one generator
    for i in 1 2 3 4 5 6; do python3 host_pressure.py --target-gb 24 --seconds 600 & done   # several, as a load

It allocates and touches anonymous chunks while MemAvailable is above the target plus one chunk, frees the
oldest when it is below the target, and otherwise (every 0.2 s) frees the oldest chunk, if any, and allocates
a new one, so page reclaim and compaction never settle. Every third chunk asks for huge pages (MADV_HUGEPAGE) to
force compaction. Every 4 KiB page of every chunk is touched (a huge-page request can fall back to small
pages), and MemAvailable is read again after each 64 MiB touched: a chunk stops growing at the target, so
generators in parallel also stop near it (each can go below it by about 64 MiB). Every 10 s it prints
MemAvailable, the memory it holds, the churn cycles and the /proc/vmstat deltas that show the churn
(pgmigrate_success, compact_stall). It frees everything and exits after --seconds, or on SIGTERM/SIGINT.

Only on an exclusive node: at too low a target the OOM killer ends processes. --target-gb is an absolute
MemAvailable value, not a fraction of RAM; start high and lower it while watching dmesg for OOM kills.
Linux only (/proc/meminfo, /proc/vmstat); stdlib only.
Last line: HOST_PRESSURE_DONE held_max_gb=<x> chunks_max=<n> allocations=<n> churn=<n> ...
"""
import argparse
import mmap
import signal
import sys
import time

GB = 1 << 30
PAGE = 4096
RECHECK = 64 << 20          # read MemAvailable again after touching this much of a chunk
COUNTERS = ('pgmigrate_success', 'compact_stall')


def mem_available():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) << 10
    sys.exit('host_pressure: no MemAvailable in /proc/meminfo')


def vmstat():
    out = {}
    for line in open('/proc/vmstat'):
        k, v = line.split()
        if k in COUNTERS:
            out[k] = int(v)
    return out


def touch(m, size, target):
    """Write one byte per 4 KiB page; stop when MemAvailable falls below target. Returns the bytes touched."""
    off = 0
    while off < size:
        end = min(off + RECHECK, size)
        for o in range(off, end, PAGE):
            m[o] = 1
        off = end
        if off < size and mem_available() < target:
            break
    return off


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--target-gb', type=float, required=True, help='MemAvailable to hold, in GB (absolute)')
    ap.add_argument('--chunk-gb', type=float, default=4.0, help='allocation unit (default 4)')
    ap.add_argument('--seconds', type=float, default=600.0, help='run time (default 600)')
    a = ap.parse_args(argv)
    if a.target_gb <= 0 or a.chunk_gb <= 0:
        ap.error('--target-gb and --chunk-gb must be > 0')
    target, chunk = int(a.target_gb * GB), int(a.chunk_gb * GB)
    stop = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.append(1))
    chunks = []                         # (mmap, bytes touched), oldest first
    n = churn = peak = held_max = 0

    def alloc():
        nonlocal n
        m = mmap.mmap(-1, chunk, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        if n % 3 == 0 and hasattr(m, 'madvise') and hasattr(mmap, 'MADV_HUGEPAGE'):
            m.madvise(mmap.MADV_HUGEPAGE)
        chunks.append((m, touch(m, chunk, target)))
        n += 1

    t0 = last = time.time()
    v0 = vmstat()
    while not stop and time.time() - t0 < a.seconds:
        avail = mem_available()
        if avail > target + chunk:
            alloc()
        elif avail < target and chunks:
            chunks.pop(0)[0].close()
        else:                           # churn, every pass: give the oldest chunk back, take a new one
            time.sleep(0.2)
            if chunks:
                chunks.pop(0)[0].close()
            alloc()
            churn += 1
        held = sum(t for _, t in chunks)
        peak, held_max = max(peak, len(chunks)), max(held_max, held)
        if time.time() - last >= 10:
            last = time.time()
            v = vmstat()
            print('t=%.0fs chunks=%d held=%.1fGB churn=%d MemAvailable=%.1fGB %s' % (
                last - t0, len(chunks), held / GB, churn, avail / GB,
                ' '.join('%s+=%d' % (k, v.get(k, 0) - v0.get(k, 0)) for k in COUNTERS)), flush=True)
    for m, _ in chunks:
        m.close()
    v = vmstat()
    print('HOST_PRESSURE_DONE held_max_gb=%.1f chunks_max=%d allocations=%d churn=%d seconds=%.0f %s' % (
        held_max / GB, peak, n, churn, time.time() - t0,
        ' '.join('%s+=%d' % (k, v.get(k, 0) - v0.get(k, 0)) for k in COUNTERS)), flush=True)


if __name__ == '__main__':
    main()
