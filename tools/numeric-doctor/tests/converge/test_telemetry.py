"""telemetry_compare.py without a GPU: synthetic per-tensor telemetry of A, A2 and REF.

    python3 tests/converge/test_telemetry.py        (login node, no torch)

Last line: TELEMETRY_UNIT=PASS|FAIL <n checks> <n failed>.

A tensor's record is [l2, l2_sub, s1..s4]; a run's projections are the true ones plus its own relative noise
(rounding of a correct implementation), plus a fault's shift where one is planted.
"""
import io
import json
import os
import random
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import telemetry_compare as tc  # noqa: E402

FAILS, N = [], [0]
TMP = tempfile.mkdtemp(prefix="telemetry-unit-")
K, STEPS, LAYERS = 4, 6, 16
PARAMS = ["model.layers.%d.%s.weight" % (i, w) for i in range(LAYERS) for w in ("self_attn.q_proj", "mlp.up_proj")]
MODS = ["model.layers.%d.%s" % (i, w) for i in range(LAYERS) for w in ("self_attn.q_proj", "mlp.up_proj")]
NOISE = {"act": 0.01, "grad": 0.03, "param": 1e-5}     # a correct implementation's relative difference


def check(name, cond, detail=""):
    N[0] += 1
    print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)) if detail else ""))
    if not cond:
        FAILS.append(name)


def truth():
    g = random.Random(7)
    return {(t, kind): {n: [g.gauss(0, 1) for _ in range(K)] for n in (MODS if kind == "act" else PARAMS)}
            for t in range(STEPS) for kind in ("act", "grad", "param")}


TRUE = truth()


def run(tag, seed, fault=None):
    """fault(step, kind, name) -> relative shift of this run's projections (deterministic: the same in A and A2)."""
    g = random.Random(seed)
    p = os.path.join(TMP, tag + ".jsonl")
    with open(p, "w") as f:
        for (t, kind), vals in sorted(TRUE.items(), key=lambda kv: (kv[0][0], tc.ORDER[kv[0][1]])):
            v = {}
            for n, s in vals.items():
                shift = fault(t, kind, n) if fault else 0.0
                fs = random.Random("%s|%d|%s" % (n, t, kind))       # the fault's direction: fixed per tensor
                proj = [x + NOISE[kind] * g.gauss(0, 1) + shift * fs.gauss(0, 1) for x in s]
                v[n] = [2.0, 2.0] + [2.0 * x for x in proj]
            f.write(json.dumps({"step": t, "kind": kind, "v": v}) + "\n")
    return p


def result(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        tc.main(list(argv))
    out = buf.getvalue()
    lines = [ln for ln in out.splitlines() if ln.startswith("TELEMETRY_RESULT=")]
    return (lines[-1] if lines else ""), out


def field(line, k):
    for tok in line.split():
        if tok.startswith(k + "="):
            return tok.split("=", 1)[1]
    return None


# ---- rel ------------------------------------------------------------------------------------------------------
check("rel: identical -> 0", tc.rel([1.0, 1.0, 0.3, -0.2], [1.0, 1.0, 0.3, -0.2]) == 0.0)
check("rel: one projection off by 0.1 of 2 -> sqrt(0.01/2)/1", abs(tc.rel([1, 1, 0.1, 0], [1, 1, 0, 0]) - 0.0707) < 1e-3)
check("rel: non-finite -> inf", tc.rel([1, 1, float("nan"), 0], [1, 1, 0, 0]) == float("inf"))

# ---- verdicts -------------------------------------------------------------------------------------------------
line, _ = result("--a", run("cA", 1), "--a2", run("cA2", 2), "--ref", run("cR", 3))
check("clean A, A2, REF -> NONE_ABOVE", field(line, "TELEMETRY_RESULT") == "NONE_ABOVE", line)


def bwd(t, kind, n):            # a biased wgrad in layers 10 and 12 from step 0; the weights follow
    hit = ".layers.10." in n or ".layers.12." in n
    return {"grad": 1.0, "param": 1e-3}.get(kind, 0.0) if hit and kind != "act" else 0.0


line, out = result("--a", run("bA", 1, bwd), "--a2", run("bA2", 2, bwd), "--ref", run("bR", 3))
check("wgrad bias in layers 10, 12 -> FIRST step 0 phase bwd",
      line.startswith("TELEMETRY_RESULT=FIRST step=0 phase=bwd kind=grad"), line)
check("... names layers 10,12 and only them", field(line, "layers") == "10,12" and field(line, "tensors") == "4", line)


def fwd(t, kind, n):            # layer 5's attention projection computes wrong; everything after it moves too
    if kind == "act" and "layers.5.self_attn" in n:
        return 0.5
    if kind == "act" and int(n.split(".")[2]) > 5:
        return 0.02
    return 0.3 if kind == "grad" else 0.0


line, _ = result("--a", run("fA", 1, fwd), "--a2", run("fA2", 2, fwd), "--ref", run("fR", 3))
check("forward fault in layer 5 -> FIRST phase fwd, layer 5",
      line.startswith("TELEMETRY_RESULT=FIRST step=0 phase=fwd kind=act") and field(line, "layers") == "5", line)


def optim(t, kind, n):          # the update is wrong for every parameter alike (an eps, a missing bias correction)
    return 5e-3 if kind == "param" else 0.0             # 5 x the param floor


line, _ = result("--a", run("oA", 1, optim), "--a2", run("oA2", 2, optim), "--ref", run("oR", 3))
check("optimizer fault on every parameter -> GLOBAL phase optim",
      line.startswith("TELEMETRY_RESULT=GLOBAL step=0 phase=optim kind=param"), line)


def fluke(t, kind, n):          # one tensor off at one event only
    return 2.0 if (t, kind) == (2, "grad") and ".layers.3.mlp" in n else 0.0


line, _ = result("--a", run("kA", 1, fluke), "--a2", run("kA2", 2, fluke), "--ref", run("kR", 3))
check("a single-event outlier does not persist -> NONE_ABOVE", field(line, "TELEMETRY_RESULT") == "NONE_ABOVE", line)

line, _ = result("--a", run("nA", 1, bwd), "--a2", run("nA2", 2, lambda t, k, n: 0.0), "--ref", run("nR", 3))
check("A alone differs (A2 sides with REF) -> a one-run spike: INTERMITTENT run=A, not FIRST",
      line.startswith("TELEMETRY_RESULT=INTERMITTENT run=A step=0"), line)

# both A runs off alike (a deterministic fault) is never a spike: FIRST, as before
line, _ = result("--a", run("dA", 1, bwd), "--a2", run("dA2", 1, bwd), "--ref", run("dR", 3))
check("A and A2 off alike -> no INTERMITTENT", "INTERMITTENT" not in line, line)

line, _ = result("--a", run("xA", 1, bwd), "--ref", run("xR", 3))
check("no A2: the floors and the median decide -> still FIRST bwd 10,12",
      line.startswith("TELEMETRY_RESULT=FIRST step=0 phase=bwd") and field(line, "layers") == "10,12", line)

def noisy(t, kind, n):          # layer 2's k bias: rounding noise by nature (~0.3 every step, x4 at steps 4-6);
    if kind == "grad" and n.startswith("model.layers.2.self_attn.q_proj"):          # layer 9's: a real onset
        return 1.2 if t >= 4 else 0.3
    if kind == "grad" and n.startswith("model.layers.9.mlp.up_proj"):
        return 1.2 if t >= 3 else 0.0
    return 0.0


line, out = result("--a", run("hA", 1, noisy), "--a2", run("hA2", 2, noisy), "--ref", run("hR", 3), "--top", "3")
check("own history: a tensor noisy by nature (x4 its past) is not flagged; a quiet one that jumps at step 3 is",
      line.startswith("TELEMETRY_RESULT=FIRST step=3 phase=bwd kind=grad tensors=1 layers=9 "), line)


def adam(t, kind, n):           # a backward error under the grad floor that Adam scales past the param floor
    hit = ".layers.10." in n or ".layers.12." in n
    return {"grad": 0.25, "param": 5e-3}.get(kind, 0.0) if hit else 0.0


line, _ = result("--a", run("dA", 1, adam), "--a2", run("dA2", 2, adam), "--ref", run("dR", 3))
check("weights first but their gradients elevated -> phase bwd, grad_ratio on the line",
      line.startswith("TELEMETRY_RESULT=FIRST step=0 phase=bwd kind=param") and "grad_ratio=" in line, line)
line, _ = result("--a", run("oA", 1, optim), "--a2", run("oA2", 2, optim), "--ref", run("oR", 3), "--m", "1000")
check("weights first, gradients not elevated -> phase optim", "phase=optim" in line, line)

def shape(t, kind, n):          # a GEMM wrong for one shape: every layer's up_proj weight gradient
    return 0.8 if kind == "grad" and n.endswith("mlp.up_proj.weight") else 0.0


line, _ = result("--a", run("sA", 1, shape), "--a2", run("sA2", 2, shape), "--ref", run("sR", 3))
check("the same tensor off in every layer -> CLASS step 0 bwd, its group",
      line.startswith("TELEMETRY_RESULT=CLASS step=0 phase=bwd kind=grad group=model.layers.#.mlp.up_proj.weight "
                      "tensors=16"), line)

def with_hp(path, lr_of):
    """Append hparam records (lr per step) to a synthetic telemetry file."""
    with open(path, "a") as f:
        for t in range(STEPS):
            f.write(json.dumps({"step": t, "kind": "hparam", "h": {"g0.lr": lr_of(t), "g0.eps": 1e-8}}) + "\n")
    return path


line, out = result("--a", with_hp(run("hpA", 1), lambda t: 1e-4 * (t + 1)), "--a2", with_hp(run("hpA2", 2), lambda t: 1e-4 * (t + 1)),
                   "--ref", with_hp(run("hpR", 3), lambda t: 1e-4 * min(t + 1, 2)))
check("a schedule that differs from step 2 -> TELEMETRY_HPARAM step=2 g0.lr, hparam_step on the result line",
      "TELEMETRY_HPARAM step=2 g0.lr:A=0.0003" in out and "hparam_step=2" in line, out[-400:])
line, out = result("--a", with_hp(run("hqA", 1), lambda t: 1e-4), "--ref", with_hp(run("hqR", 3), lambda t: 1e-4))
check("equal hyperparameters -> no TELEMETRY_HPARAM line", "TELEMETRY_HPARAM" not in out, out[-300:])

_, out = result("--calibrate", "--a", run("calA", 1), "--ref", run("calR", 3))
check("--calibrate: one line per kind", out.count("TELEMETRY_CALIBRATE kind=") == 3, out)

# ---- NaN / Inf (2026-12-23 review: a tensor NaN in both A runs made the noise inf and was never flagged) ----------


def poison(path, hit, order=None):
    """The same telemetry with the tensors hit(step, kind, name) NaN; order: the grad records' order (as backward ran)."""
    out = path.replace(".jsonl", "_nan.jsonl")
    with open(path) as f, open(out, "w") as g:
        for ln in f:
            r = json.loads(ln)
            r["v"] = {n: ([float("nan")] * len(x) if hit(r["step"], r["kind"], n) else x) for n, x in r["v"].items()}
            if order and r["kind"] == "grad":
                r["v"] = dict(sorted(r["v"].items(), key=lambda kv: order(kv[0])))
            g.write(json.dumps(r) + "\n")
    return out


def from9(t, kind, n):          # layer 9's gradient goes NaN at step 2, the ones below it with it; then the weights
    lay = int(n.split(".")[2])
    return (kind == "grad" and t >= 2 and lay <= 9) or (kind == "param" and t >= 2) or (kind == "act" and t >= 3)


back = lambda n: -int(n.split(".")[2])          # noqa: E731
A, A2, R = run("nfA", 1), run("nfA2", 2), run("nfR", 3)
line, _ = result("--a", poison(A, from9, back), "--a2", poison(A2, from9, back), "--ref", R)
check("NaN in both A runs -> NONFINITE, the first tensor in backward order",
      line.startswith("TELEMETRY_RESULT=NONFINITE step=2 phase=bwd kind=grad tensor=model.layers.9.") and "runs=A,A2 " in line, line)
line, _ = result("--a", poison(A, from9), "--a2", A2, "--ref", R)
check("NaN in one A run -> NONFINITE runs=A, not a spike of inf", " runs=A " in line and "NONFINITE" in line, line)
line, _ = result("--a", A, "--a2", A2, "--ref", poison(R, from9))
check("NaN in REF alone -> NONFINITE runs=REF", " runs=REF " in line, line)
line, _ = result("--a", poison(run("nbA", 1, bwd), from9), "--a2", poison(run("nbA2", 2, bwd), from9), "--ref", R)
check("a fault two steps before the NaN stays the result, nonfinite_step says the rest",
      line.startswith("TELEMETRY_RESULT=FIRST step=0 phase=bwd kind=grad") and "nonfinite_step=2" in line, line)
skip = lambda t, kind, n: kind == "grad" and t == 1          # noqa: E731
line, _ = result("--a", poison(A, skip), "--a2", poison(A2, skip), "--ref", poison(R, skip))
check("non-finite in every run at one event (a skipped fp16 step) -> NONE_ABOVE, counted",
      line.startswith("TELEMETRY_RESULT=NONE_ABOVE") and "nonfinite_all=32" in line, line)
line, _ = result("--a", poison(run("nsA", 1, bwd), skip), "--a2", poison(run("nsA2", 2, bwd), skip), "--ref", poison(R, skip))
check("... and it breaks no fault's persistence", line.startswith("TELEMETRY_RESULT=FIRST step=0 phase=bwd kind=grad"), line)

# ---- several ranks: which are replicas (2026-12-23 review: a rank off at the first record was alone, and AGREE) -----


def ranks(tag, spec, init=True, topo=None):
    """One run's rank files. spec: per rank (slice, shift before training, shift after the first update)."""
    d = tempfile.mkdtemp(prefix=tag, dir=TMP)
    paths = []
    for r, (piece, s0, s1) in enumerate(spec):
        p = os.path.join(d, "telemetry.jsonl" if r == 0 else "telemetry.r%d.jsonl" % r)
        paths.append(p)
        with open(p, "w") as f:
            for t in range(-1 if init else 0, 3):
                v = {}
                for n in PARAMS[:6]:
                    g = random.Random("%s|%s|%d" % (n, piece if "q_proj" in n else 0, t))     # up_proj: not sliced
                    k = (s0 if t < 0 else s0 + s1) if n == PARAMS[2] else 0.0
                    v[n] = [2.0 + k, 2.0] + [g.gauss(0, 1) + k for _ in range(K)]
                f.write(json.dumps({"step": max(t, 0), "kind": "init" if t < 0 else "param", "v": v}) + "\n")
        if topo:
            with open(os.path.join(d, "topology.json" if r == 0 else "topology.r%d.json" % r), "w") as f:
                json.dump({"rank": r, "dp_ranks": next(g for g in topo if r in g)}, f)
    return tc.replicas(paths)


dp4, one = [("a", 0, 0)] * 4, lambda s0, s1: [("a", 0, 0)] * 3 + [("a", s0, s1)]      # noqa: E731
want = "TELEMETRY_REPLICAS=DIVERGE step=0 kind=%s tensor=" + PARAMS[2] + " ranks=%s (vs rank %d"
out = ranks("ok", dp4)
check("4 equal replicas -> AGREE groups=1", out[-1] == "TELEMETRY_REPLICAS=AGREE groups=1", out)
for tag, kw in (("weights before the first update recorded", {}), ("an older recording", {"init": False}),
                ("Megatron's topology", {"init": False, "topo": [[0, 1, 2, 3]]})):
    out = ranks("late", one(0, 0.5), **kw)
    check("a rank off after the first update -> DIVERGE (%s)" % tag, out[-1].startswith(want % ("param", "3", 0)), out)
out = ranks("half", [("a", 0, 0)] * 2 + [("a", 0, 0.5)] * 2)
check("half the ranks off after the first update -> DIVERGE", out[-1].startswith(want % ("param", "2,3", 0)), out)
out = ranks("bc", one(0.5, 0))
check("a rank whose weights already differ before training -> DIVERGE kind=init",
      out[-1].startswith(want % ("init", "3", 0)) and "before the first update" in out[-1], out)
tp2 = [("a", 0, 0), ("b", 0, 0)] * 4
out = ranks("tp", tp2)
check("TP 2 x DP 4: two groups, no false DIVERGE", out[-1] == "TELEMETRY_REPLICAS=AGREE groups=2" and "0,2,4,6 | 1,3,5,7" in out[0], out)
for init in (True, False):
    out = ranks("tpbad", tp2[:7] + [("b", 0.3 if init else 0, 0 if init else 0.3)], init=init)
    check("TP 2 x DP 4, one odd rank (init=%s): compared with its own slice, not the bigger group" % init,
          out[-1].startswith(want % ("init" if init else "param", "7", 1)), out)
out = ranks("tponly", [("a", 0, 0), ("b", 0, 0)])
check("no replicas at all -> NONE, not AGREE", out[-1].startswith("TELEMETRY_REPLICAS=NONE groups=0"), out)
nan4 = ranks("n4", [("a", 0, float("nan"))] * 4)
check("every replica NaN alike -> AGREE", nan4[-1] == "TELEMETRY_REPLICAS=AGREE groups=1", nan4)
out = ranks("n1", one(0, float("nan")))
check("one replica NaN -> DIVERGE names it", out[-1].startswith(want % ("param", "3", 0)), out)

print("TELEMETRY_UNIT=%s %d %d" % ("FAIL" if FAILS else "PASS", N[0], len(FAILS)))
sys.exit(1 if FAILS else 0)
