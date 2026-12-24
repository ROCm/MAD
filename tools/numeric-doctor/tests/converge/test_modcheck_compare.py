"""modcheck_compare.py without a GPU: synthetic module-check records of A and REF.

    python3 tests/converge/test_modcheck_compare.py      (login node)

Last line: MODCHECK_UNIT=PASS|FAIL <n checks> <n failed>.
"""
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import modcheck_compare as mc  # noqa: E402

FAILS, N = [], [0]
TMP = tempfile.mkdtemp(prefix="modcheck-unit-")


def check(name, cond, detail=""):
    N[0] += 1
    print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)) if detail else ""))
    if not cond:
        FAILS.append(name)


def write(tag, rels, cons):
    p = os.path.join(TMP, tag + ".jsonl")
    with open(p, "w") as f:
        for (mod, res), vs in rels.items():
            for t, v in enumerate(vs, 1):
                f.write(json.dumps({"step": t, "module": mod, "result": res, "rel": v, "calls": 1}) + "\n")
        for (mod, res), c in cons.items():
            f.write(json.dumps({"summary": True, "module": mod, "result": res, "steps": 3, "consistency": c}) + "\n")
    return p


def last(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        mc.main(list(argv))
    return buf.getvalue().splitlines()[-1]


M = "model.layers.5.mlp.down_proj"
base = {(M, "out"): [4e-3, 4e-3, 4e-3], (M, "grad_in0"): [5e-3] * 3, (M, "grad.weight"): [6e-3] * 3}
ref = write("ref", base, {k: 0.01 for k in base})
bad = {**base, (M, "grad.weight"): [0.09, 0.1, 0.11]}
line = last("--a", write("a", bad, {k: (0.97 if k[1] == "grad.weight" else 0.0) for k in base}), "--ref", ref)
check("A's weight gradient 16x further from float64 -> WRONG grad.weight, consistency shown",
      line.startswith("MODCHECK_RESULT=WRONG module=%s result=grad.weight" % M) and "consistency=0.970" in line, line)
line = last("--a", write("same", base, {k: 0.0 for k in base}), "--ref", ref)
check("A as close to float64 as REF -> CLEAN", line == "MODCHECK_RESULT=CLEAN results=3", line)
tiny = {k: [v[0] * 1e-4] * 3 for k, v in base.items()}
line = last("--a", write("tinyA", {k: [x * 10 for x in v] for k, v in tiny.items()}, {}), "--ref",
            write("tinyR", tiny, {}))
check("10x but under the floor (fp32 rounding) -> CLEAN", line.startswith("MODCHECK_RESULT=CLEAN"), line)
line = last("--a", write("other", {("x", "out"): [1.0]}, {}), "--ref", ref)
check("different modules -> NO_OVERLAP", line == "MODCHECK_RESULT=NO_OVERLAP", line)

# one call off in a 10-step window (a race): the median hides it, the spike rule does not
W = {(M, "out"): [2e-3] * 10, (M, "grad.weight"): [2e-3] * 4 + [8e-3] + [2e-3] * 5, (M, "grad_in0"): [2e-3] * 10}
line = last("--a", write("raceA", W, {}), "--ref", write("raceR", {k: [2e-3] * 10 for k in W}, {}))
check("one step of ten 4x its median -> WRONG intermittent=1/10",
      line.startswith("MODCHECK_RESULT=WRONG module=%s result=grad.weight step=" % M) and "intermittent=1/10" in line, line)
line = last("--a", write("nrA", {k: [2e-3, 2.2e-3, 1.9e-3, 2.1e-3] for k in W}, {}), "--ref", write("nrR", {k: [2e-3] * 4 for k in W}, {}))
check("clean spread (<= 1.2x) -> CLEAN", line.startswith("MODCHECK_RESULT=CLEAN"), line)
# REF in fp32 (1e-7) and A in bf16 (2e-3): not every module WRONG
line = last("--a", write("bfA", {k: [2e-3] * 10 for k in W}, {}), "--ref", write("fpR", {k: [1.3e-7] * 10 for k in W}, {}))
check("fp32 REF, bf16 A, no spike -> CLEAN (precision note)", line.startswith("MODCHECK_RESULT=CLEAN"), line)
line = last("--a", write("bfB", W, {}), "--ref", write("fpS", {k: [1.3e-7] * 10 for k in W}, {}))
check("fp32 REF, bf16 A with one spike -> WRONG intermittent", "intermittent=1/10" in line, line)
# an exact module (a gather: rel 0 on its clean steps) with one step off: the median is 0, not a crash
E = {(M, "out"): [0.0] * 9 + [0.4], (M, "grad_in0"): [2e-3] * 10}
line = last("--a", write("exactA", E, {}), "--ref", write("exactR", {(M, "out"): [0.0] * 10, (M, "grad_in0"): [2e-3] * 10}, {}))
check("rel 0 on all steps but one -> WRONG x inf", line.startswith("MODCHECK_RESULT=WRONG module=%s result=out" % M)
      and "xinf" in line, line)

# ---- NaN / Inf: a result of its own, named at its first producer (2026-12-23 review: CLEAN, or the next module WRONG)
NAN, INF, U, V, X = float("nan"), float("inf"), "layers.0.fc", "layers.1.fc", "layers.2.fc"


def nfile(tag, recs):
    """recs: (step, module, result, rel, nonfinite origin or None)."""
    p = os.path.join(TMP, tag + ".jsonl")
    with open(p, "w") as f:
        for t, m, res, v, o in recs:
            f.write(json.dumps(dict({"step": t, "module": m, "result": res, "rel": v, "calls": 1},
                                    **({"nonfinite": o} if o else {}))) + "\n")
    return p


ok = [(t, m, r, 4e-3, None) for t in (1, 2, 3) for m in (U, V, X) for r in ("out", "grad_in0")]
nref = nfile("nref", ok)


def put(changes):
    return [(t, m, r) + changes.get((t, m, r), (v, o)) for t, m, r, v, o in ok]


line = last("--a", nfile("n1", put({(2, U, "out"): (NAN, "input"), (2, V, "out"): (INF, "here"), (2, X, "out"): (NAN, "input")})),
            "--ref", nref)
check("NaN in three modules at one step -> NONFINITE names the one whose call made it",
      line.startswith("MODCHECK_RESULT=NONFINITE module=%s result=out step=2 origin=here nonfinite=3" % V), line)
line = last("--a", nfile("n2", put({(2, U, "out"): (NAN, "here"), **{(t, V, "out"): (0.5, None) for t in (1, 2, 3)}})), "--ref", nref)
check("a NaN and a WRONG module -> NONFINITE, the other on the line",
      line.startswith("MODCHECK_RESULT=NONFINITE module=%s " % U) and "wrong=%s:out" % V in line, line)
line = last("--a", nfile("n3", put({(3, m, "grad_in0"): (NAN, "here") for m in (U, V, X)})), "--ref", nref)
check("NaN gradients: backward visits the last module first", "module=%s result=grad_in0 step=3" % X in line, line)
same = {(1, m, "grad_in0"): (NAN, "input") for m in (U, V, X)}
line = last("--a", nfile("n4", put(same)), "--ref", nfile("n4r", put(same)))
check("non-finite in both arms at one step (a skipped fp16 step) -> CLEAN, counted",
      line == "MODCHECK_RESULT=CLEAN results=6 nonfinite_both=3", line)
line = last("--a", nfile("n5", put({**same, **{(t, V, "out"): (0.5, None) for t in (1, 2, 3)}})), "--ref", nfile("n5r", put(same)))
check("... and it hides no fault", line.startswith("MODCHECK_RESULT=WRONG module=%s result=out" % V) and "nonfinite_both=3" in line, line)
line = last("--a", nfile("n6", put({(2, U, "out"): (NAN, None)})), "--ref", nref)
check("a record without the origin: NaN is still NONFINITE", "NONFINITE module=%s result=out step=2 origin=unknown" % U in line, line)
line = last("--a", nfile("n7", put({(2, U, "out"): (NAN, "ref")})), "--ref", nref)
check("only the float64 recompute is non-finite -> not A's fault", line.startswith("MODCHECK_RESULT=CLEAN"), line)

print("MODCHECK_UNIT=%s %d %d" % ("FAIL" if FAILS else "PASS", N[0], len(FAILS)))
sys.exit(1 if FAILS else 0)
