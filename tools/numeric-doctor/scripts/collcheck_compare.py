#!/usr/bin/env python3
"""Did every collective return what its inputs say it must? (debug-numeric convergence mode, several ranks)

    python3 scripts/collcheck_compare.py <arm dir with collcheck*.jsonl> [--tol16 2e-2] [--tol32 1e-4] [--json f]

Input: the collective check's records (scripts/diff_tap/nd_collcheck.py, ND_DIFF_COLLCHECK=1): per rank and call,
K random-sign projections of the call's input and output, the signs the same on every rank. A projection is linear,
so per call:
  all_reduce SUM      every member's out          = the sum of the members' in   (AVG: / the group size)
  reduce_scatter SUM  member i's out              = the sum of the members' input chunk i
  all_gather          every member's output chunk c = member c's in
rel = rms(out - expected) / rms(expected) over the projections; a call is WRONG above the tolerance of its dtype
(16-bit: the summation order of a correct reduction moves the last bits).

  COLLCHECK step=<t> seq=<s> op=<op> rank=<r> rel=<..>            each WRONG call (the first 10)
  COLLCHECK_RESULT=WRONG step=<t> seq=<s> op=<op> ranks=<r,..> rel=<worst>   the first wrong call
  COLLCHECK_RESULT=NONFINITE step=<t> seq=<s> op=<op> ranks=<r,..> origin=<output|input>   NaN / Inf in a call:
      origin=output  every member's input is finite, the output of <ranks> is not: the collective made it (a cast that
                     overflows, a corrupted buffer) -- reported like a WRONG call, whichever comes first
      origin=input   it came in with the input of <ranks>: made before this call, on those ranks. Said only when no
                     call is at fault itself (an fp16 loss-scale step that is skipped has one in every arm)
      A finite output where the inputs make it non-finite is a WRONG call (rel=inf). `nonfinite_in=<n>` on another
      result: that many calls had a non-finite input
  COLLCHECK_RESULT=OK calls=<n> worst=<rel>                           every call checked within tolerance
  COLLCHECK_RESULT=NONE                                               no records (one rank, or the check off)

Records missing a member rank (a rank that wrote no file) are reported as `incomplete=<n>` and not judged.
No torch: runs on the login node.
"""
import argparse
import glob
import json
import math
import os
import sys


def load(d):
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "collcheck*.jsonl"))):
        with open(f) as fh:
            recs += [json.loads(x) for x in fh if x.strip()]
    return recs


def _fin(v):
    return all(math.isfinite(x) for x in v)


def _rel(out, exp):
    if not _fin(exp):                    # what must come out is non-finite: any non-finite output is right
        return float("inf") if _fin(out) else 0.0
    if not _fin(out):
        return float("nan")
    num = math.sqrt(sum((a - b) ** 2 for a, b in zip(out, exp)) / len(exp))
    den = math.sqrt(sum(b * b for b in exp) / len(exp))
    return num / den if den > 0 else (0.0 if num == 0 else float("inf"))


def _worst(vs):
    """The largest, a NaN above all: max() keeps or drops one by its position."""
    vs = list(vs)
    return next((v for v in vs if v != v), max(vs))


def _sum(vs):
    return [sum(x) for x in zip(*vs)]


def check(recs, tol16=2e-2, tol32=1e-4):
    """(wrong, judged, incomplete, worst, nonfinite): wrong = [(step, seq, op, {rank: rel})], rel NaN = a non-finite
    output from finite inputs; nonfinite = the calls whose input already was: [(step, seq, op, ranks)]."""
    calls = {}
    for r in recs:
        calls.setdefault((r["step"], tuple(r["group"]), r["seq"], r["op"]), {})[r["rank"]] = r   # seq: per group
    wrong, judged, incomplete, worst, came_in = [], 0, 0, 0.0, []
    for (t, _g, seq, op), by in sorted(calls.items()):
        any_r = next(iter(by.values()))
        if any_r.get("skipped"):
            continue
        group = any_r["group"]
        if any(m not in by for m in group):
            incomplete += 1
            continue
        tol = tol16 if any_r["dtype"] in ("bfloat16", "float16") else tol32
        red = (any_r.get("red") or "").upper()
        if op == "all_reduce":
            if "SUM" not in red and "AVG" not in red:
                continue
            exp = _sum([by[m]["inp"] for m in group])
            if "AVG" in red:
                exp = [x / len(group) for x in exp]
            got = {m: _rel(by[m]["out"], exp) for m in group}
        elif op == "reduce_scatter":
            if "SUM" not in red and "AVG" not in red:
                continue
            got = {}
            for i, m in enumerate(group):
                exp = _sum([by[k]["inp_chunks"][i] for k in group])
                if "AVG" in red:
                    exp = [x / len(group) for x in exp]
                got[m] = _rel(by[m]["out"], exp)
        elif op == "all_gather":
            got = {m: _worst(_rel(by[m]["out_chunks"][c], by[g]["inp"]) for c, g in enumerate(group)) for m in group}
        else:
            continue
        judged += 1
        src = [m for m in group if not all(_fin(v) for v in by[m].get("inp_chunks") or [by[m]["inp"]])]
        if src:
            came_in.append((t, seq, op, src))
        bad = {m: v for m, v in got.items() if not v <= tol}          # NaN is not within a tolerance
        worst = max([worst] + [v for v in got.values() if math.isfinite(v)])
        if bad:
            wrong.append((t, seq, op, bad))
    return wrong, judged, incomplete, worst, came_in


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dir")
    p.add_argument("--tol16", type=float, default=2e-2)
    p.add_argument("--tol32", type=float, default=1e-4)
    p.add_argument("--json")
    a = p.parse_args(argv)
    recs = load(a.dir)
    if not recs:
        print("COLLCHECK_RESULT=NONE")
        return 0
    wrong, judged, incomplete, worst, came_in = check(recs, a.tol16, a.tol32)
    for t, seq, op, ranks in came_in[:10]:
        print("COLLCHECK step=%d seq=%d op=%s ranks=%s non-finite input" % (t, seq, op, ",".join(map(str, ranks))))
    for t, seq, op, bad in wrong[:10]:
        for m, v in sorted(bad.items()):
            print("COLLCHECK step=%d seq=%d op=%s rank=%d rel=%.3g" % (t, seq, op, m, v))
    tail = (" incomplete=%d" % incomplete) if incomplete else ""
    if wrong or not came_in:
        tail = (" nonfinite_in=%d" % len(came_in) if came_in else "") + tail
    if wrong and any(v != v for v in wrong[0][3].values()):
        t, seq, op, bad = wrong[0]
        print("COLLCHECK_RESULT=NONFINITE step=%d seq=%d op=%s ranks=%s origin=output calls=%d wrong=%d%s" % (
            t, seq, op, ",".join(str(m) for m in sorted(bad) if bad[m] != bad[m]), judged, len(wrong), tail))
    elif came_in and not wrong:
        t, seq, op, ranks = min(came_in, key=lambda c: c[:2])
        print("COLLCHECK_RESULT=NONFINITE step=%d seq=%d op=%s ranks=%s origin=input calls=%d nonfinite_in=%d%s" % (
            t, seq, op, ",".join(map(str, ranks)), judged, len(came_in), tail))
    elif wrong:
        t, seq, op, bad = wrong[0]
        print("COLLCHECK_RESULT=WRONG step=%d seq=%d op=%s ranks=%s rel=%.3g calls=%d wrong=%d%s" % (
            t, seq, op, ",".join(map(str, sorted(bad))), max(bad.values()), judged, len(wrong), tail))
    else:
        print("COLLCHECK_RESULT=OK calls=%d worst=%.3g%s" % (judged, worst, tail))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"wrong": [[t, s, o, b] for t, s, o, b in wrong], "judged": judged, "incomplete": incomplete,
                       "worst": worst, "nonfinite_in": [list(c) for c in came_in]}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
