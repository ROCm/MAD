"""Convergence mode without a GPU (U): curve_compare.py's verdicts on synthetic training curves and its log readers.

    python3 tests/converge/test_unit.py         (no torch needed: the login node)

Last line: CONVERGE_UNIT=PASS|FAIL <n checks> <n failed>.

The synthetic curves model what a real run shows: a decaying loss, per-step batch noise (~2%, the same for two
runs that share a seed and data order) and a slow run-to-run drift (independent per run: backward atomics,
amplified step by step).
"""
import io
import json
import math
import os
import random
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import curve_compare as cc  # noqa: E402

FAILS, N = [], [0]
TMP = tempfile.mkdtemp(prefix="converge-unit-")
T = 600


def check(name, cond, detail=""):
    N[0] += 1
    print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)) if detail else ""))
    if not cond:
        FAILS.append(name)


def curve(seed, impl, bias=0.0, offset=0.0, batch_sd=0.02, drift_sd=1e-4, spike=None, nan_at=None):
    """{step: loss}. `seed` fixes init and data (the batch noise), `impl` the run's own drift; `bias` = A's loss
    grows to (1 + bias) x by the last step (a drift), `offset` = a constant relative gap."""
    data, own = random.Random(seed), random.Random("%s/%s" % (seed, impl))
    w, out = 0.0, {}
    for t in range(T):
        w += own.gauss(0.0, drift_sd)
        v = (3.0 * math.exp(-t / 300.0) + 2.0) * math.exp(data.gauss(0.0, batch_sd) + w)
        v *= (1.0 + offset) * (1.0 + bias * t / T)
        if spike is not None and t == spike:
            v *= 5.0
        if nan_at is not None and t >= nan_at:
            v = float("nan")
        out[t] = v
    return out


def write(name, c, gnorm=None):
    p = os.path.join(TMP, name + ".jsonl")
    with open(p, "w") as f:
        f.write(json.dumps({"kind": "meta", "framework": "torch"}) + "\n")
        for t, v in c.items():
            f.write(json.dumps({"kind": "step", "i": t, "loss": v}) + "\n")
            if gnorm is not None:     # the tap writes the grad norm as a second record of the same step
                f.write(json.dumps({"kind": "step", "i": t, "gnorm": gnorm[t]}) + "\n")
    return p


def arm(tag, seeds, impl, **kw):
    return [write("%s_%d" % (tag, s), curve(s, impl, **kw)) for s in seeds]


def run(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        cc.main([str(a) for a in argv])
    out = buf.getvalue()
    last = [x for x in out.splitlines() if x.startswith("CONVERGE_RESULT=")]
    return (last[0] if last else ""), out


def verdict(line):
    return line.split()[0].split("=", 1)[1] if line else None


def field(line, k):
    for tok in line.split():
        if tok.startswith(k + "="):
            return tok.split("=", 1)[1]
    return None


PA, PB = [0, 1, 2], [3, 4, 5]

# ---- the t-distribution (no scipy) ---------------------------------------------------------------------------
for t, df, p in [(2.776, 4, 0.05), (12.706, 1, 0.05), (3.169, 10, 0.01), (1.96, 1e6, 0.05), (0.0, 5, 1.0)]:
    check("t_pvalue t=%g df=%g" % (t, df), abs(cc.t_pvalue(t, df) - p) < 2e-4, cc.t_pvalue(t, df))
check("t_crit df=4", abs(cc.t_crit(4, 0.05) - 2.776) < 1e-3, cc.t_crit(4, 0.05))

# ---- verdicts ------------------------------------------------------------------------------------------------
line, _ = run("--a", *arm("same_a", PA, "A"), "--ref", *arm("same_r", PB, "R"))
check("same configuration -> SAME", verdict(line) == "SAME", line)

line, _ = run("--a", *arm("b3_a", PA, "A", bias=0.03), "--ref", *arm("b3_r", PB, "R"))
check("3% drift -> DIVERGE", verdict(line) == "DIVERGE", line)
check("3% drift: direction +", field(line, "direction") == "+", line)
check("3% drift: growing", field(line, "growing") == "yes", line)

line, _ = run("--a", *arm("b15_a", PA, "A", bias=0.015), "--ref", *arm("b15_r", PB, "R"))
check("1.5% drift, 3 seeds -> never SAME", verdict(line) in ("DIVERGE", "NOISE_TOO_HIGH"), line)

# pairing pays when per-step batch noise dominates the run-to-run drift (a short horizon, a noisy loss): seed i of A
# and of ref see the same batches, so the batch noise cancels in the difference
kw = dict(batch_sd=0.1, drift_sd=1e-5, offset=0.015)
line_p, _ = run("--paired", "--a", *arm("pp_a", PA, "A", **kw), "--ref", *arm("pp_r", PA, "R", batch_sd=0.1,
                                                                                drift_sd=1e-5))
line_u, _ = run("--a", *arm("pu_a", PA, "A", **kw), "--ref", *arm("pu_r", PA, "R", batch_sd=0.1, drift_sd=1e-5))
check("noisy batches, 1.5% offset: paired -> DIVERGE", verdict(line_p) == "DIVERGE", line_p)
check("noisy batches, 1.5% offset: unpaired -> not DIVERGE", verdict(line_u) != "DIVERGE", line_u)

line, _ = run("--paired", "--a", *arm("dn_a", PA, "A", bias=-0.03), "--ref", *arm("dn_r", PA, "R"))
check("A converging lower -> DIVERGE direction -", verdict(line) == "DIVERGE" and field(line, "direction") == "-",
      line)

line, _ = run("--a", *arm("off_a", PA, "A", offset=0.003), "--ref", *arm("off_r", PB, "R"))
check("0.3% constant offset (below MIN_EFFECT) -> SAME", verdict(line) == "SAME", line)

line, _ = run("--paired", "--a", *arm("off3_a", PA, "A", offset=0.03), "--ref", *arm("off3_r", PA, "R"))
check("3% constant offset -> DIVERGE, not growing",
      verdict(line) == "DIVERGE" and field(line, "growing") == "no", line)

a = arm("sp_a", PA[:2], "A") + [write("sp_a_2", curve(2, "A", spike=300))]
line, _ = run("--a", *a, "--ref", *arm("sp_r", PB, "R"))
check("one-step spike in one seed -> no DIVERGE", verdict(line) != "DIVERGE", line)

line, _ = run("--a", *arm("nz_a", PA, "A", batch_sd=0.3, drift_sd=3e-3),
              "--ref", *arm("nz_r", PB, "R", batch_sd=0.3, drift_sd=3e-3))
check("huge noise, unpaired -> NOISE_TOO_HIGH", verdict(line) == "NOISE_TOO_HIGH", line)

# an arm that repeats REF seed by seed is SAME even where the spread between seeds hides it (2026-12-23); an arm on
# other seeds stays unproven, and a nondeterministic A is never paired
nz = dict(batch_sd=0.3, drift_sd=1e-4)
bad, ref = arm("pj_a", PA, "A", bias=0.6, **nz), arm("pj_r", PA, "R", **nz)
_, o = run("--a", *bad, "--ref", *ref, "--arm", "fix=" + ",".join(ref))
al = next(l for l in o.splitlines() if l.startswith("CONVERGE_ARM name=fix"))
check("an arm equal to REF on every seed -> SAME paired", "verdict=SAME" in al and " paired" in al, al)
_, o = run("--a", *bad, "--ref", *ref, "--arm", "fix=" + ",".join(arm("pj_x", PB, "X", **nz)))
al = next(l for l in o.splitlines() if l.startswith("CONVERGE_ARM name=fix"))
check("an arm on other seeds, huge noise -> not SAME", "verdict=SAME" not in al, al)
_, o = run("--same-seed", "A=%s,%s" % (bad[0], bad[1]), "--a", *bad, "--ref", *ref, "--arm", "fix=" + ",".join(ref))
al = next(l for l in o.splitlines() if l.startswith("CONVERGE_ARM name=fix"))
check("A differs on one seed: the arm is not paired", " paired" not in al, al)

a = arm("nan_a", PA[:2], "A") + [write("nan_a_2", curve(2, "A", nan_at=400))]
line, _ = run("--a", *a, "--ref", *arm("nan_r", PB, "R"))
check("a run goes NaN -> NONFINITE at its step", verdict(line) == "NONFINITE" and field(line, "at") == "400", line)

line, _ = run("--a", *arm("one_a", [0], "A"), "--ref", *arm("one_r", [1], "R"))
check("one run per arm -> NEED_SEEDS", verdict(line) == "NEED_SEEDS", line)
line, _ = run("--a", write("fg_a", curve(0, "A", bias=0.06)), "--ref", write("fg_r", curve(0, "R")))
fg = field(line, "first_gap")
check("one run per arm, a 6% drift: first_gap where it passes 1%", verdict(line) == "NEED_SEEDS" and fg not in
      (None, "-") and 60 <= int(fg) <= 240, line)

line, _ = run("--a", *arm("ex_a", [0, 1], "A"), "--ref", write("ex_r", {t: 3.0 for t in range(1000, 1010)}))
check("no common step -> NO_OVERLAP", verdict(line) == "NO_OVERLAP", line)

# ---- switch bisection ----------------------------------------------------------------------------------------
fx = arm("fx_ok", PA, "F")
bad = arm("fx_bad", PA, "G", bias=0.03)
line, out = run("--paired", "--a", *arm("fx_a", PA, "A", bias=0.03), "--ref", *arm("fx_r", PA, "R"),
                "--arm", "tf32=" + ",".join(bad), "--arm", "optimizer=" + ",".join(fx))
check("bisection names the switch that removes the drift", "CONVERGE_SWITCH=optimizer" in out, out[-600:])

near = arm("fx_near", PB, "N", offset=0.006)        # the switch's arm: off REF by a harmless 0.6%, not SAME-proven
line, out = run("--a", *arm("fx2_a", PA, "A", bias=0.06), "--ref", *arm("fx2_r", PB, "R"),
                "--arm", "blas=" + ",".join(near), "--arm", "tf32=" + ",".join(arm("fx2_bad", PB, "G", bias=0.06)))
check("bisection: an arm near REF (not proven SAME) that A diverges from names the switch",
      "CONVERGE_SWITCH=blas" in out and "name=blas" in out and "vs_a=DIVERGE+" in out, out[-700:])

# ---- several metrics, JSON -----------------------------------------------------------------------------------
gn_a = [write("gn_a_%d" % s, curve(s, "A"), gnorm=curve(s + 100, "A", bias=0.5)) for s in PA]
gn_r = [write("gn_r_%d" % s, curve(s, "R"), gnorm=curve(s + 100, "R")) for s in PA]
js = os.path.join(TMP, "gn.json")
line, out = run("--paired", "--json", js, "--a", *gn_a, "--ref", *gn_r)
check("grad norm climbs, loss does not -> DIVERGE metric=gnorm",
      verdict(line) == "DIVERGE" and field(line, "metric") == "gnorm", line)
check("per-metric lines for loss and gnorm", out.count("ND_CURVE ") == 2, out)
with open(js) as f:
    j = json.load(f)
check("json has per-window rows", j["verdict"] == "DIVERGE" and len(j["metrics"]["gnorm"]["rows"]) >= 10)

# ---- log readers ---------------------------------------------------------------------------------------------


def text(name, lines):
    p = os.path.join(TMP, name)
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    return p


tt = text("titan.log", ["\x1b[31m[rank0]:[titan] step: %2d  loss:  %.4f  grad_norm:  %.4f  memory: 10GiB\x1b[39m"
                        % (t, 7.0 - t * 0.01, 1.5) for t in range(1, 6)])
r = cc.load_run(tt)
check("torchtitan log: loss and grad_norm by step", r.get("loss", {}).get(3) == 6.97 and r["gnorm"][5] == 1.5, r)

mg = text("megatron.log", [" [2026-12-01 10:00:00] iteration       %d/    1000 | consumed samples: 32 | "
                           "lm loss: %.6E | loss scale: 1.0 | grad norm: %.3f | number of skipped iterations:   0 |"
                           % (t, 7.0 - t * 0.01, 2.0) for t in range(1, 6)])
r = cc.load_run(mg)
check("Megatron / Primus log: lm loss and grad norm", abs(r["loss"][2] - 6.98) < 1e-9 and r["gnorm"][4] == 2.0, r)

hf = text("hf.log", ["{'loss': %.4f, 'grad_norm': 0.5, 'learning_rate': 1e-05, 'epoch': 0.0%d}" % (2.0 - t * 0.1, t)
                     for t in range(4)])
r = cc.load_run(hf)
check("HF Trainer dicts: loss by index", r["loss"] == {0: 2.0, 1: 1.9, 2: 1.8, 3: 1.7} and r["gnorm"][3] == 0.5, r)

cv = text("curve.csv", ["step,loss,eval_acc", "0,3.0,0.1", "10,2.5,0.2", "20,2.2,0.3"])
r = cc.load_run(cv)
check("CSV with a step column", r["loss"][10] == 2.5 and r["eval_acc"][20] == 0.3, r)
cv = text("curve_gs.csv", ["train/global_step,loss", "0,3.0", "10,2.5"])
r = cc.load_run(cv)
check("CSV with a global_step column", r.get("loss") == {0: 3.0, 10: 2.5}, r)
cv = text("curve_ns.csv", ["steps_per_s,loss", "1.5,3.0"])
check("CSV without a step column is read as a log, not a crash", isinstance(cc.load_run(cv), dict))

own = text("own.log", ["it=%d val=%.2f" % (t, 1.0 + t) for t in range(3)])
r = cc.load_run(own, [("loss", r"it=(\d+) val=" + cc.NUM)])
check("--re pattern replaces the built-ins", r == {"loss": {0: 1.0, 1: 2.0, 2: 3.0}}, r)

# ---- the step tap on SIGTERM: the queued scalars are read only when the GPU's streams go idle ----------------------
import importlib.util  # noqa: E402
import types  # noqa: E402

os.environ.pop("ND_DIFF_OUT", None)
spec = importlib.util.spec_from_file_location(
    "nd_tap", os.path.join(HERE, "..", "..", "scripts", "diff_tap", "sitecustomize.py"))
tap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tap)


class Stream:
    def __init__(self, busy):          # busy: how many queries say so
        self.busy = busy

    def query(self):
        self.busy -= 1
        return self.busy < 0


CUR = Stream(0)
real_torch = sys.modules.get("torch")
sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(current_stream=lambda d: CUR))
val = types.SimpleNamespace(device="cuda:0")
for name, own, cur, want in (("idle", 0, 0, True), ("a step in flight, then idle", 2, 0, True),
                             ("a kernel that never ends", 10**9, 0, False),
                             ("another kernel on the reading stream never ends", 0, 10**9, False)):
    tap._PEND["q"], CUR = [(0, "loss", val, Stream(own))], Stream(cur)
    check("tap on SIGTERM, %s: %s" % (name, "flush" if want else "no flush"), tap._drained(0.3) is want)
tap._PEND["q"] = [(0, "loss", types.SimpleNamespace(device="cpu"), None)]
check("tap on SIGTERM, CPU scalars: flush", tap._drained(0.3) is True)
tap._PEND["q"] = []
sys.modules.pop("torch")
if real_torch:
    sys.modules["torch"] = real_torch

print("CONVERGE_UNIT=%s %d %d" % ("FAIL" if FAILS else "PASS", N[0], len(FAILS)))
sys.exit(1 if FAILS else 0)
