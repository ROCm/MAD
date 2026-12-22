#!/usr/bin/env python3
"""Host memory pressure: keep MemAvailable near a target so the kernel keeps reclaiming and compacting.

    python3 host_pressure.py --target-gb 24 --seconds 600            # one generator
    for i in 1 2 3 4 5 6; do python3 host_pressure.py --target-gb 24 --seconds 600 & done   # several, as a load

It allocates and touches anonymous chunks while MemAvailable is above the target, frees the oldest when it
is below, and otherwise keeps freeing and re-allocating one chunk, so page reclaim and compaction never
settle. Every third chunk asks for huge pages (MADV_HUGEPAGE) to force compaction. Every 10 s it prints
MemAvailable and the /proc/vmstat deltas that show the churn (pgmigrate_success, compact_stall). It frees
everything and exits after --seconds, or on SIGTERM/SIGINT.

Only on an exclusive node: at too low a target the OOM killer ends processes. --target-gb is an absolute
MemAvailable value, not a fraction of RAM; start high and lower it while watching dmesg for OOM kills.
Linux only (/proc/meminfo, /proc/vmstat); stdlib only. Last line: HOST_PRESSURE_DONE chunks_max=<n> ...
"""
import argparse
import mmap
import signal
import sys
import time

GB = 1 << 30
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


def touch(m, size, huge):
    step = 2 << 20 if huge else 4096
    for off in range(0, size, step):
        m[off] = 1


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
    chunks, n, peak = [], 0, 0
    t0 = last = time.time()
    v0 = vmstat()
    while not stop and time.time() - t0 < a.seconds:
        avail = mem_available()
        if avail > target + chunk:
            m = mmap.mmap(-1, chunk, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            huge = n % 3 == 0
            if huge and hasattr(m, 'madvise') and hasattr(mmap, 'MADV_HUGEPAGE'):
                m.madvise(mmap.MADV_HUGEPAGE)
            touch(m, chunk, huge)
            chunks.append(m)
            n += 1
            peak = max(peak, len(chunks))
        elif avail < target and chunks:
            chunks.pop(0).close()
        else:
            time.sleep(0.2)
            if chunks and n % 2 == 0:          # churn: give one chunk back, the next pass takes it again
                chunks.pop(0).close()
        if time.time() - last >= 10:
            last = time.time()
            v = vmstat()
            print('t=%.0fs chunks=%d MemAvailable=%.1fGB %s' % (
                last - t0, len(chunks), avail / GB,
                ' '.join('%s+=%d' % (k, v.get(k, 0) - v0.get(k, 0)) for k in COUNTERS)), flush=True)
    for m in chunks:
        m.close()
    v = vmstat()
    print('HOST_PRESSURE_DONE chunks_max=%d allocations=%d seconds=%.0f %s' % (
        peak, n, time.time() - t0, ' '.join('%s+=%d' % (k, v.get(k, 0) - v0.get(k, 0)) for k in COUNTERS)),
        flush=True)


if __name__ == '__main__':
    main()
