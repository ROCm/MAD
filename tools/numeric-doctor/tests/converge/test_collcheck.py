"""collcheck_compare.py without a GPU: synthetic collective records of 4 ranks -- one rank's all-reduce result 5% off.

    python3 tests/converge/test_collcheck.py        (login node)

Last line: COLLCHECK_UNIT=PASS|FAIL.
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
import collcheck_compare as cc  # noqa: E402


def write(d, bad_rank=None, K=4, W=4):
    g = random.Random(0)
    fs = {r: open(os.path.join(d, "collcheck.jsonl" if r == 0 else "collcheck.r%d.jsonl" % r), "w") for r in range(W)}
    inp = {r: [g.gauss(0, 1) for _ in range(K)] for r in range(W)}
    tot = [sum(inp[r][k] for r in range(W)) for k in range(K)]
    chunks = {r: [[g.gauss(0, 1) for _ in range(K)] for _ in range(W)] for r in range(W)}
    for r in range(W):
        out = [x * 1.05 for x in tot] if r == bad_rank else list(tot)
        base = {"step": 1, "group": list(range(W)), "rank": r, "dtype": "float32", "n": 10}
        fs[r].write(json.dumps(dict(base, seq=1, op="all_reduce", red="ReduceOp.SUM", inp=inp[r], out=out)) + "\n")
        rs = [sum(chunks[k][r][j] for k in range(W)) for j in range(K)]
        fs[r].write(json.dumps(dict(base, seq=2, op="reduce_scatter", red="ReduceOp.SUM", inp_chunks=chunks[r], out=rs)) + "\n")
        fs[r].write(json.dumps(dict(base, seq=3, op="all_gather", red=None, inp=inp[r],
                                    out_chunks=[inp[c] for c in range(W)])) + "\n")
    for f in fs.values():
        f.close()


def last(d):
    buf = io.StringIO()
    with redirect_stdout(buf):
        cc.main([d])
    return buf.getvalue().strip().splitlines()[-1]


fails = []
d = tempfile.mkdtemp(); write(d, bad_rank=2)
line = last(d); print(line)
if not (line.startswith("COLLCHECK_RESULT=WRONG step=1 seq=1 op=all_reduce ranks=2") and "calls=3 wrong=1" in line):
    fails.append("wrong rank")
d = tempfile.mkdtemp(); write(d)
line = last(d); print(line)
if not line.startswith("COLLCHECK_RESULT=OK calls=3"):
    fails.append("clean")
print("COLLCHECK_UNIT=%s" % ("FAIL " + ",".join(fails) if fails else "PASS"))
sys.exit(1 if fails else 0)
