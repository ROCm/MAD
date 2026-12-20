#!/usr/bin/env python3
"""The op capsule on CPU: the op check saves a WRONG GEMM call (a lower dispatch mode plays the broken kernel, as in
test_opcheck.py) as opcheck_<op>_<i>.pt; modcheck_replay.py (-> op_replay.py) replays it -- WRONG under the broken
'kernel', CLEAN without it, the bound flagged again; the sweep's parser reads its lines; kernel_lane reads the probe
dir's op capsule as a WRONG capsule.

    <python with torch> tests/converge/test_op_capsule.py      (skips without torch)   Last line: OP_CAPSULE_UNIT=PASS|FAIL <n>
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "..", "scripts")
sys.path.insert(0, os.path.join(SCRIPTS, "diff_tap"))
sys.path.insert(0, SCRIPTS)
try:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
except ImportError:
    print("OP_CAPSULE_UNIT=SKIP (no torch)")
    sys.exit(0)

FAILS = []


def check(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
        print("FAIL", name, str(detail)[:600])


class Broken(TorchDispatchMode):
    """from16: stores stop at byte 2^16 of every mm / addmm output (zeros past it); unwritten: rows past the half
    keep what the buffer held (the stores never land)."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        res0 = kwargs.get("out")
        before = res0.clone() if self.kind == "unwritten" and torch.is_tensor(res0) else None
        out = func(*args, **kwargs)
        if func.overloadpacket.__name__ in ("mm", "addmm") and self.kind:
            res = kwargs.get("out", out)
            with torch.no_grad():
                if self.kind == "from16":
                    res.view(-1)[(1 << 16) // res.element_size():] = 0
                elif before is not None:
                    res[res.shape[0] // 2:] = before[res.shape[0] // 2:]
        return out


def pop_modes():
    from torch.utils import _python_dispatch as pd
    while pd._get_current_dispatch_mode_stack():
        pd._pop_mode()


def capture(kind, extra=None):
    d = tempfile.mkdtemp()
    os.environ.update({"ND_DIFF_OUT": d, "ND_DIFF_OPCHECK": r"aten\.(mm|addmm)", "ND_DIFF_LOCKSTEP_FROM": "0",
                       "ND_DIFF_LOCKSTEP_STEPS": "1", "ND_DIFF_OPCHECK_MAXEL": "4096", "ND_DIFF_OPCHECK_FULL": str(1 << 28),
                       "ND_DIFF_OPCHECK_CAPSULES": "2", "ND_DIFF_OPCHECK_CAPSULE_MAX": str(4 << 30)})
    os.environ.update(extra or {})
    import importlib
    import nd_lockstep
    import nd_opcheck
    importlib.reload(nd_opcheck)
    nd_lockstep._L["step"] = 0
    torch.manual_seed(0)
    with Broken(kind):
        nd_opcheck.install(torch)
        a = torch.randn(64, 32)
        b = torch.randn(1024, 32).t()                 # a transposed operand: its layout must survive the capsule
        buf = torch.empty(64, 1024)
        torch.mm(a, b, out=buf)
        torch.mm(a, b, out=buf)                       # the same signature again: still one capsule for it
        torch.addmm(torch.randn(1024), a, b)
    pop_modes()
    nd_opcheck._C["file"] = None
    return d, [json.loads(x) for x in open(os.path.join(d, "opcheck.jsonl"))]


def replay(cap, kind=None, *args):
    import modcheck_replay as mr
    f = io.StringIO()
    with contextlib.redirect_stdout(f):
        if kind:
            with Broken(kind):
                rc = mr.main([cap, "--device", "cpu", "--iters", "3"] + list(args))
        else:
            rc = mr.main([cap, "--device", "cpu", "--iters", "3"] + list(args))
    pop_modes()
    return rc, f.getvalue()


def last(txt, p):
    return next((l for l in reversed(txt.splitlines()) if l.startswith(p)), "")


d, recs = capture("from16")
caps = sorted(x for x in os.listdir(d) if x.endswith(".pt"))
check("capture: one capsule per wrong signature", caps == ["opcheck_addmm_1.pt", "opcheck_mm_0.pt"], caps)
check("capture: the records name it", [r.get("capsule") for r in recs][0] == os.path.join(d, "opcheck_mm_0.pt"), recs)
cap = os.path.join(d, "opcheck_mm_0.pt")
c = torch.load(cap, weights_only=False)  # nosec B614 # the capsule this test just wrote
check("capsule: kind / op", c["kind"] == "op" and c["op"] == "aten.mm.out" and c["name"] == "mm", c.get("op"))
check("capsule: transposed operand's strides kept", c["args"][1]["stride"] == [1, 32] and c["args"][1]["shape"] == [32, 1024],
      c["args"][1].get("stride"))
check("capsule: out= layout, no data", c["kwargs"]["out"].get("__out__") and "data" not in c["kwargs"]["out"]
      and c["kwargs"]["out"]["shape"] == [64, 1024], c["kwargs"]["out"])
check("capsule: verdict kept", c["verdict"].get("first_bad_near_pow2") == 16, c["verdict"])

rc, txt = replay(cap, "from16")
check("replay broken: WRONG every iteration", last(txt, "MODCHECK_REPLAY_RESULT=").startswith("MODCHECK_REPLAY_RESULT=WRONG bad=3/3"), txt)
check("replay broken: the bound again", "near=2^16" in last(txt, "OP_REPLAY worst"), txt)
check("replay broken: deterministic", "identical=3/3" in last(txt, "MODCHECK_REPLAY result=out"), txt)
rc, txt = replay(cap)
check("replay healthy: CLEAN", last(txt, "MODCHECK_REPLAY_RESULT=").startswith("MODCHECK_REPLAY_RESULT=CLEAN bad=0/3"), txt)
rc, txt2 = replay(os.path.join(d, "opcheck_addmm_1.pt"))
check("replay addmm (no out=): CLEAN", last(txt2, "MODCHECK_REPLAY_RESULT=").startswith("MODCHECK_REPLAY_RESULT=CLEAN"), txt2)
rc, txt3 = replay(cap, "unwritten")
check("replay unwritten rows: WRONG (out= NaN-filled)", last(txt3, "MODCHECK_REPLAY_RESULT=").startswith(
    "MODCHECK_REPLAY_RESULT=WRONG bad=3/3"), txt3)
rc, txt4 = replay(cap, None, "--floor", "0.5")
check("--floor accepted", "floor=0.5" in last(txt4, "MODCHECK_REPLAY_RESULT="), txt4)
env = dict(os.environ)
os.environ["ND_DIFF_AUTOCAST"] = "0"
rc, txt5 = replay(cap)
os.environ.clear()
os.environ.update(env)
check("an autocast switch is not applicable to an op", "switch=not-applicable" in last(txt5, "MODCHECK_REPLAY_RESULT="), txt5)

import gemm_solution_sweep as gs  # noqa: E402
r = gs.parse_replay(replay(cap, "from16")[1])
check("sweep parser: verdict and result out", r["verdict"] == "WRONG" and r["results"]["out"]["bad"] == 3
      and r["results"]["out"]["identical"] == 3, r)

d2, recs2 = capture("from16", {"ND_DIFF_OPCHECK_CAPSULE_MAX": "100"})
check("size cap: no capsule, the record says why", not [x for x in os.listdir(d2) if x.endswith(".pt")]
      and "capsule_skipped" in recs2[0], recs2[:1])
d3, recs3 = capture(None)
check("clean run: no capsule", not [x for x in os.listdir(d3) if x.endswith(".pt")], os.listdir(d3))

# kernel_lane reads the probe dir's op capsule as a WRONG capsule (no module WRONG)
import kernel_lane as kl  # noqa: E402
p = tempfile.mkdtemp()
os.makedirs(os.path.join(p, "A"))
shutil.copy(cap, os.path.join(p, "A", "opcheck_mm_0.pt"))
open(os.path.join(p, "probe.txt"), "w").write("MODULE_PROBE_RESULT=CLEAN modules=2\n")
open(os.path.join(p, "opprobe.txt"), "w").write(
    "OP_PROBE op=aten.mm.out step=2 shapes=[[64, 32], [32, 1024]] dtype=float32 rel=0.9 max_abs=3 frac_off=0.9 "
    "rows_off=48/64 first_bad=row16,col0@65536B (=2^16+: a bound) WRONG\n"
    "OP_PROBE_RESULT=WRONG op=aten.mm.out shapes=[[64, 32], [32, 1024]] rel=0.9 frac_off=0.9 rows_off=48/64 "
    "first_bad_bytes=65536 near=2^16\n")
pr = kl.read_probe(p)
check("lane: op capsule WRONG", list(pr["wrong"]) == ["opcheck_mm_0"] and pr["first"] == "opcheck_mm_0", pr["wrong"])
check("lane: capsule path", kl.capsule_of(pr, "opcheck_mm_0") == os.path.join(p, "A", "opcheck_mm_0.pt"))
check("lane: replay alone", kl.replay_mode(pr) == ("none", False), kl.replay_mode(pr))
print("OP_CAPSULE_UNIT=%s %d" % ("FAIL" if FAILS else "PASS", len(FAILS)))
sys.exit(1 if FAILS else 0)
