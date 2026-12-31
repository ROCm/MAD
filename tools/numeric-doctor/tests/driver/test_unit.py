"""host_pressure.py and page_search.py (the step-7 driver page's tools) on fake memory and small files (CPU only).

    python3 tests/driver/test_unit.py

host_pressure runs its real main loop against a fake MemAvailable, a fake mmap that counts the memory each
touched page holds, and a fake clock; page_search runs on files it writes to a temporary directory.
Last line: DRIVER_UNIT=PASS|FAIL <n> <failed>.
"""
import contextlib
import io
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import host_pressure as hp  # noqa: E402
import page_search as ps  # noqa: E402

FAILS, N = [], [0]
MiB = 1 << 20


def check(name, ok, why=""):
    N[0] += 1
    print("%-34s %s  %s" % (name, "ok  " if ok else "FAIL", why), flush=True)
    if not ok:
        FAILS.append(name)


# ---- host_pressure: fake memory -------------------------------------------------------------------

class Mem:
    """MemAvailable = base - what the live chunks hold - other; thp: a madvised chunk holds 2 MiB per touch."""

    def __init__(self, base, thp=False, other=None):
        self.base, self.thp, self.other_fn = base, thp, other
        self.live, self.events, self.other, self.low, self.held_at_close = [], [], 0, None, []

    def avail(self):
        a = self.base - sum(m.held() for m in self.live) - self.other
        self.low = a if self.low is None else min(self.low, a)
        return a


class FakeMap:
    mem = None

    def __init__(self, fd, size, flags=0):
        self.size, self.touched, self.huge = size, set(), False
        self.mem.live.append(self)
        self.mem.events.append("A")

    def madvise(self, advice):
        self.huge = True

    def __setitem__(self, off, value):
        self.touched.add(off // (2 * MiB) if self.huge and self.mem.thp else off // 4096)
        if self.mem.other_fn:
            self.mem.other_fn(self.mem)
        self.mem.avail()

    def held(self):
        return len(self.touched) * (2 * MiB if self.huge and self.mem.thp else 4096)

    def close(self):
        self.mem.held_at_close.append(self.held())
        self.mem.live.remove(self)
        self.mem.events.append("F")


class FakeMmap:
    MAP_PRIVATE, MAP_ANONYMOUS, MADV_HUGEPAGE = 2, 32, 14
    mmap = FakeMap


class FakeTime:
    def __init__(self, mem):
        self.t, self.mem = 0.0, mem

    def time(self):
        self.t += 0.001
        return self.t

    def sleep(self, s):
        self.mem.events.append("s")
        self.t += s


def run_hp(mem, target, chunk, seconds):
    saved = hp.mmap, hp.time, hp.mem_available, hp.vmstat
    FakeMap.mem = mem
    hp.mmap, hp.time, hp.mem_available, hp.vmstat = FakeMmap, FakeTime(mem), mem.avail, lambda: {}
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            hp.main(["--target-gb", repr(target / hp.GB), "--chunk-gb", repr(chunk / hp.GB),
                     "--seconds", str(seconds)])
    finally:
        hp.mmap, hp.time, hp.mem_available, hp.vmstat = saved
    return out.getvalue().strip().splitlines()[-1]


def t_churn_never_stops():
    chunk = 16 * MiB
    mem = Mem(base=4096 * MiB, thp=True)
    last = run_hp(mem, target=4096 * MiB - 10 * chunk - chunk // 2, chunk=chunk, seconds=30)
    ev = "".join(mem.events)
    tail = ev[len(ev) // 2:ev.rfind("s") + 1]          # the second half of the run, before the final frees
    check("hp: churn in every quiet pass", tail.count("A") >= 20 and tail.count("F") >= 20,
          "second half: %d alloc, %d free, %d sleep" % (tail.count("A"), tail.count("F"), tail.count("s")))
    check("hp: done line counts the churn", " churn=" in last and int(last.split(" churn=")[1].split()[0]) >= 40, last)


def t_churn_with_no_chunk_held():
    chunk = 256 * MiB
    mem = Mem(base=4096 * MiB)
    target = 4096 * MiB - 100 * MiB                    # the rest of the node already holds MemAvailable in the band
    last = run_hp(mem, target=target, chunk=chunk, seconds=10)
    churn = int(last.split(" churn=")[1].split()[0])
    check("hp: churn without a chunk held", churn >= 20 and target - mem.low <= hp.RECHECK,
          "churn=%d, lowest %d MiB below the target" % (churn, max(0, target - mem.low) // MiB))


def t_parallel_stops_at_target():
    chunk = 1024 * MiB
    target = 4096 * MiB - chunk - chunk // 2           # both generators see room for one chunk

    def other(mem):                                    # the other one faults in its chunk while we touch ours
        if mem.other < chunk and len(mem.live) == 1:
            mem.other += 2 * 4096
    mem = Mem(base=4096 * MiB, other=other)
    run_hp(mem, target=target, chunk=chunk, seconds=2)
    below = max(0, target - mem.low)
    check("hp: two generators stop near the target", below <= hp.RECHECK,
          "lowest MemAvailable %d MiB below the target (chunk %d MiB)" % (below // MiB, chunk // MiB))


def t_every_page_touched_without_thp():
    chunk = 64 * MiB
    mem = Mem(base=4096 * MiB, thp=False)              # a huge-page request that fell back to 4 KiB pages
    run_hp(mem, target=4096 * MiB - 3 * chunk // 2 - chunk, chunk=chunk, seconds=0.5)
    held = mem.held_at_close[0] if mem.held_at_close else 0
    check("hp: madvised chunk is fully touched", held == chunk, "first chunk holds %.1f MiB" % (held / MiB))


# ---- page_search -----------------------------------------------------------------------------------

def run_ps(args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            rc = ps.main(args)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue().strip().splitlines()


def t_page_search(tmp):
    rnd = random.Random(370)
    pages = [bytes(rnd.getrandbits(8) for _ in range(4096)) for _ in range(48)]
    lib = os.path.join(tmp, "lib")
    os.makedirs(lib)
    open(os.path.join(lib, "libfoo.so"), "wb").write(b"".join(pages))

    # a copy from a host buffer 256 B past a page boundary: 3840 B head, 3 whole pages, 1000 B tail
    addr = 0x7F0000000100
    bad = os.path.join(tmp, "bad.bin")
    open(bad, "wb").write(os.urandom(3840) + pages[10] + pages[3] + pages[40] + pages[7][:1000])
    rc, out = run_ps(["--host-address", hex(addr), bad, lib])
    hits = sorted(line for line in out if line.startswith("PAGE "))
    check("ps: host pages cut at the address", out[-1] == "PAGES_FOUND=3/3 files=1 skipped=0 head=3840 tail=1000"
          and rc == 0, out[-1])
    check("ps: each page at its file offset", hits == ["PAGE 0 in %s/libfoo.so @ %#x" % (lib, 10 * 4096),
                                                     "PAGE 1 in %s/libfoo.so @ %#x" % (lib, 3 * 4096),
                                                     "PAGE 2 in %s/libfoo.so @ %#x" % (lib, 40 * 4096)], str(hits))
    rc, out = run_ps([bad, lib])
    check("ps: without the address, head and tail show", out[-1].startswith("PAGES_FOUND=0/4 ") and
          out[-1].endswith("head=0 tail=744"), out[-1])

    bad0 = os.path.join(tmp, "bad0.bin")
    open(bad0, "wb").write(pages[5] + bytes(4096) + pages[6])
    rc, out = run_ps([bad0, os.path.join(lib, "libfoo.so")])
    check("ps: aligned dump, zero page skipped", out[-1].startswith("PAGES_FOUND=2/2 files=1 "), out[-1])

    rc, out = run_ps([bad0, os.path.join(tmp, "no-such-dir")])
    check("ps: a missing path is an error", rc == 2, "rc=%s" % rc)

    locked = os.path.join(tmp, "locked")
    os.makedirs(locked)
    lf = os.path.join(locked, "libbar.so")
    open(lf, "wb").write(b"".join(pages))
    os.chmod(lf, 0)
    if os.access(lf, os.R_OK):
        check("ps: unreadable file is reported", True, "skipped: running as root, the file stays readable")
    else:
        rc, out = run_ps([bad0, locked])
        check("ps: unreadable file is reported", rc == 1 and any(line.startswith("SKIP " + lf) for line in out)
              and out[-1].startswith("PAGES_FOUND=0/2 files=0 skipped=1 "), "rc=%s %s" % (rc, out[-1]))
    os.chmod(lf, 0o600)

    # a page at an unaligned file offset: not found by the block search, found by --unaligned,
    # also across the boundary of two reads
    shifted = os.path.join(tmp, "shifted")
    os.makedirs(shifted)
    open(os.path.join(shifted, "heap.bin"), "wb").write(os.urandom(5000) + pages[20] + os.urandom(300))
    bad20 = os.path.join(tmp, "bad20.bin")
    open(bad20, "wb").write(pages[20])
    rc, out = run_ps([bad20, shifted])
    check("ps: block search skips unaligned copies", out[-1].startswith("PAGES_FOUND=0/1 files=1 "), out[-1])
    saved = ps.UNALIGNED_BLOCK
    ps.UNALIGNED_BLOCK = 6000                          # the page straddles the first two reads
    try:
        rc, out = run_ps(["--unaligned", bad20, shifted])
    finally:
        ps.UNALIGNED_BLOCK = saved
    check("ps: --unaligned across a read boundary", out[-1].startswith("PAGES_FOUND=1/1 ") and
          "PAGE 0 in %s @ 0x1388" % os.path.join(shifted, "heap.bin") in out, out[-1])

    saved = ps.BLOCK
    ps.BLOCK = 2                                       # many reads of 2 pages each
    try:
        rc, out = run_ps([bad, lib, "--host-address", str(addr)])
    finally:
        ps.BLOCK = saved
    check("ps: block search over many reads", out[-1].startswith("PAGES_FOUND=3/3 "), out[-1])


def t_page_search_all():
    with tempfile.TemporaryDirectory() as tmp:
        t_page_search(tmp)


for f in (t_churn_never_stops, t_churn_with_no_chunk_held, t_parallel_stops_at_target,
          t_every_page_touched_without_thp, t_page_search_all):
    try:
        f()
    except Exception as e:                                         # noqa: BLE001
        import traceback
        traceback.print_exc()
        check(f.__name__, False, repr(e))
print("DRIVER_UNIT=%s %d %s" % ("FAIL" if FAILS else "PASS", N[0], ",".join(FAILS)))
sys.exit(1 if FAILS else 0)
