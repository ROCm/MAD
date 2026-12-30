#!/usr/bin/env python3
"""converge_finish.py on a synthetic wave (no torch, no GPU): refuses what is not proven, finishes what is."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "..", "..", "scripts", "converge_finish.py")
OK = ("CONVERGE_ARM name=fix verdict=SAME metric=loss end_gap=-0.002 end_bound=0.003 runs=3/3 paired vs_a=DIVERGE+\n"
      "CONVERGE_SWITCH=fix\nCONVERGE_RESULT=DIVERGE metric=loss at=210 direction=+ gap=+0.01 p=0.002 runs=3/3\n")
ARGS = ["--arm", "flip_fix", "--source", "train.py:hook", "--component", "model_code", "--verdict",
        "MODEL_WRONG_VALUE", "--mechanism", "m", "--fix-kind", "source_patch", "--change", "train.py:hook"]


def run(curve, extra=()):
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "art", "diff", "1"))
    open(os.path.join(d, "art", "ledger.md"), "w").write("")
    open(os.path.join(d, "art", "diff", "1", "curve.txt"), "w").write(curve)
    r = subprocess.run([sys.executable, S, os.path.join(d, "art"), "--wave", os.path.join(d, "art", "diff", "1")] + ARGS + list(extra),
                       capture_output=True, text=True)
    return d, (r.stdout + r.stderr).strip().splitlines()[-1]


fails = []
d, last = run(OK)
if not last.startswith("CONVERGE_FINISH=DONE card=OK escalate=no"):
    fails.append("proven: " + last)
else:
    c = json.load(open(os.path.join(d, "art", "result.json")))
    if c["root_cause"]["component"] != "model_code" or c["bug"]["verdict"] != "MODEL_WRONG_VALUE" \
            or c["fix"]["changes"] != ["train.py:hook"] or c["root_cause"]["location"]["kernel"] is not None:
        fails.append("card fields: %s" % json.dumps(c)[:300])
    for f in ("ROOT_CAUSE.md", "report.md", "fix/README.md"):
        if not os.path.isfile(os.path.join(d, "art", f)):
            fails.append("missing " + f)
for name, curve in (("not DIVERGE", OK.replace("CONVERGE_RESULT=DIVERGE", "CONVERGE_RESULT=NOISE_TOO_HIGH")),
                    ("arm diverges", OK.replace("verdict=SAME", "verdict=DIVERGE")),
                    ("arm vs A same", OK.replace("vs_a=DIVERGE+", "vs_a=SAME")),
                    ("arm moves away from REF", OK.replace("vs_a=DIVERGE+", "vs_a=DIVERGE-")),
                    ("A nondeterministic", "CONVERGE_SAME_SEED arm=A differs step=3 rel=0.1\n" + OK)):
    _, last = run(curve)
    if not last.startswith("CONVERGE_FINISH=REFUSED"):
        fails.append("%s not refused: %s" % (name, last))
# what the report and the card say (2026-12-23, seven runs corrected them by hand)
d, last = run(OK.replace("verdict=SAME", "verdict=NOISE_TOO_HIGH"),
              ["--alt", "--dither-layers=", "--reproducer", "stock 20/20 -> fixed 0/20", "--repro-cmd", "python3 r.py"])
if not last.startswith("CONVERGE_FINISH=DONE card=OK escalate=no"):
    fails.append("closed, not proven equal: " + last)
else:
    txt = open(os.path.join(d, "art", "report.md")).read() + open(os.path.join(d, "art", "fix", "README.md")).read()
    c = json.load(open(os.path.join(d, "art", "result.json")))
    if "SAME" in txt or "equality is not proven" not in txt:
        fails.append("a NOISE_TOO_HIGH arm reported as SAME")
    if c["fix"]["alternatives"] != ["--dither-layers="]:
        fails.append("a flag as --alt's value: %s" % c["fix"]["alternatives"])
    if c["fix"]["validated"]["reproducer"] != "stock 20/20 -> fixed 0/20" or "python3 r.py" not in txt:
        fails.append("the reproducer's counts / command are not in the card / report")
    if "## Time per step" in txt:
        fails.append("an empty time table (no step visits in the ledger)")
for f in fails:
    print("FAIL", f)
print("CONVERGE_FINISH_UNIT=%s %d" % ("FAIL" if fails else "PASS", len(fails)))
sys.exit(1 if fails else 0)
