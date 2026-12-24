#!/usr/bin/env python3
"""Is a module computed wrong in A but not in REF? (debug-numeric convergence mode, `step4-lockstep.md`)

    python3 scripts/modcheck_compare.py --a A/modcheck.jsonl --ref REF/modcheck.jsonl [--ratio 3] [--floor 1e-3]

Input: the module check of a lockstep wave (scripts/diff_tap/nd_lockstep.py) -- per window step, module and
result (out, grad_in<i>, grad.<param>) the relative error against the same call in float64, and per result the
consistency of its error over the window (the mean pairwise cosine: ~0 for rounding, -> 1 for a kernel wrong
the same way every call). A result is WRONG in A when its median error exceeds --ratio x REF's and --floor:
the same call, from the same state, is further from float64 in A's configuration.

  MODCHECK module=<m> result=<r> rel=<A's median> ref_rel=<REF's> ratio=<..> consistency=<A's> ref_consistency=<..>
  MODCHECK_RESULT=WRONG module=<m> result=<r> rel=<..> ratio=<..> consistency=<..>   (the largest ratio)
  MODCHECK_SPIKE module=<m> result=<r> step=<t> rel=<..> median=<A's median> x<..>
      one window step far above the same result's other steps (>= SPIKE x its median, and above REF's own spread):
      a fault that fires in some calls only -- a race, a contention-dependent kernel. The median hides it
  MODCHECK_RESULT=WRONG module=<m> result=<r> step=<t> rel=<..> x<..> intermittent=<k>/<n>   (no median WRONG)
  MODCHECK_NOTE ref_precision=higher ...    REF's errors are >= 100x below A's everywhere (REF in fp32, A in bf16 --
      the fp32 switch): REF's rounding is no yardstick, A is judged against its own results' median instead
  MODCHECK_NONFINITE module=<m> result=<r> step=<t> origin=<o>      each result that is NaN / Inf in A and finite in REF
  MODCHECK_RESULT=NONFINITE module=<m> result=<r> step=<t> origin=<here|math|input|unknown> nonfinite=<k> [wrong=<m>:<r>]
      the first of them, before any WRONG (`wrong=`: what the finite results say, often its victim). First = the
      earliest step, there the call that made it before one that received it, then forward order, then backward.
      origin: here = the float64 recompute of the same call is finite, this module made it; math = the recompute is
      non-finite too, from finite inputs; input = it came in with the call's inputs (made upstream, by a module that
      was not checked); unknown = records from before 2026-12-24
      A result non-finite in both arms at the same step (an fp16 step that is skipped) is no difference between them:
      left out, counted as `nonfinite_both=<n>`
  MODCHECK_RESULT=CLEAN results=<n>        no result of A is further from float64 than REF's
  MODCHECK_RESULT=NO_OVERLAP               the arms checked different modules

`consistency` > 0.5 on a WRONG result = a systematic (biased) error: what a slow convergence gap is made of.
No torch: runs on the login node.
"""
import argparse
import json
import math
import sys

SPIKE = 2.5     # x the result's median over the window: clean modules stay <= 1.2 (2026-12-16/17 waves); a fault
                # firing in one call of ten hit 3.9 (2026-12-17). Optimizer updates swing by nature (x87 clean): not judged


def _med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else 0.0


def origin(r):
    """A record's non-finite origin (nd_lockstep._origin), or None: finite. Older records have only rel: NaN there is a
    non-finite result; inf may also be a zero reference, and stays a number."""
    return r.get("nonfinite") or ("unknown" if isinstance(r["rel"], float) and math.isnan(r["rel"]) else None)


def nonfinite(path):
    """[(step, (module, result), origin)] in the order recorded; `ref` (only the recompute is non-finite) is not A's."""
    with open(path) as f:
        rs = [json.loads(x) for x in f if x.strip()]
    return [(r.get("step"), (r["module"], r["result"]), origin(r)) for r in rs
            if "rel" in r and not r.get("summary") and "error" not in r and origin(r) not in (None, "ref")]


def first_nonfinite(nf):
    """The producer: earliest step; made there before received; then as the step runs -- outputs in the order recorded,
    gradients in the reverse (backward visits the last module first), optimizer updates last."""
    def when(i):
        t, (m, res), o = nf[i]
        phase = 2 if m.startswith("optim:") else 0 if res == "out" else 1
        return (t if t is not None else -1, {"here": 0, "math": 0}.get(o, 1), phase, -i if phase == 1 else i)
    return nf[min(range(len(nf)), key=when)]


def load_steps(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "rel" in r and not r.get("summary") and "error" not in r and origin(r) is None:
                    out.setdefault((r["module"], r["result"]), []).append((r.get("step"), r["rel"]))
    return out


def spikes(sa, sr, floor):
    """Per result of A (modules, not optimizer updates): steps >= SPIKE x its own median, and above 2 x REF's own
    max / median spread for the same result."""
    found = []
    for k, v in sa.items():
        if k[0].startswith("optim:") or len(v) < 3:
            continue
        med = _med([x for _, x in v])
        rv = [x for _, x in sr.get(k, [])]
        spread = (max(rv) / _med(rv)) if rv and _med(rv) > 0 else 1.0
        thr = max(SPIKE, 2 * spread) * med
        for t, x in v:
            if x > thr and x > floor:
                found.append((k, t, x, med, len(v), sum(1 for _, y in v if y > thr)))
    return sorted(found, key=lambda f: -times(f[2], f[3]))


def times(x, med):
    """x as a multiple of its median: inf for a result exact (rel 0) on its other steps."""
    return x / med if med > 0 else float("inf")


def load(path):
    rel, cons = {}, {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:                       # a recompute or a reproducer that failed: said, not compared
                print("MODCHECK_ERROR arm=%s step=%s module=%s %s" % (path.split("/")[-2] if "/" in path else path,
                                                                    r.get("step"), r["module"], r["error"][:200]))
                continue
            key = (r["module"], r["result"])
            if r.get("summary"):
                cons[key] = r.get("consistency")
            elif origin(r) is None:
                rel.setdefault(key, []).append(r["rel"])
    return {k: _med(v) for k, v in rel.items()}, cons


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--ratio", type=float, default=3.0)
    p.add_argument("--floor", type=float, default=1e-3)
    a = p.parse_args(argv)
    ra, ca = load(a.a)
    rr, cr = load(a.ref)
    na, nr = nonfinite(a.a), {(t, k) for t, k, _ in nonfinite(a.ref)}
    both = [x for x in na if (x[0], x[1]) in nr]
    na = [x for x in na if (x[0], x[1]) not in nr]
    for t, k, o in na[:10]:
        print("MODCHECK_NONFINITE module=%s result=%s step=%s origin=%s" % (k[0], k[1], t, o))
    tail = " nonfinite_both=%d" % len(both) if both else ""
    keys = sorted(set(ra) & set(rr))
    base = dict(rr)
    # the precision test reads module results only: optimizer updates are float32 in either arm, and a wrong
    # optimizer touches every parameter -- a majority of the results, enough to move the medians
    mods = [k for k in keys if not k[0].startswith("optim:")]
    ma, mr = _med([ra[k] for k in mods]), _med([rr[k] for k in mods])
    if mods and mr > 0 and ma / mr >= 100:
        # REF computes in a higher precision than A (the fp32 switch): every A result would be "WRONG" by its dtype
        # alone (2026-12-17: ratio ~1e4 on every bf16 module). A's own results are the yardstick
        print("MODCHECK_NOTE ref_precision=higher a_median=%.3g ref_median=%.3g: A judged against its own results' "
              "median (a result WRONG at > %g x it); keep REF in A's dtype for lockstep where you can" % (ma, mr, a.ratio))
        base.update({k: ma for k in mods})
    worst = None
    for k in keys:
        rr[k] = base[k]
        ratio = ra[k] / rr[k] if rr[k] > 0 else float("inf")
        ok = ra[k] > a.floor and ratio > a.ratio
        fmt = lambda c: "-" if c is None else "%.3f" % c  # noqa: E731
        print("MODCHECK module=%s result=%s rel=%.4g ref_rel=%.4g ratio=%.3g consistency=%s ref_consistency=%s%s"
              % (k[0], k[1], ra[k], rr[k], ratio, fmt(ca.get(k)), fmt(cr.get(k)), "  WRONG" if ok else ""))
        if ok and (worst is None or ratio > worst[1]):
            worst = (k, ratio)
    sp = spikes(load_steps(a.a), load_steps(a.ref), a.floor) if keys else []
    for k, t, x, med, n, cnt in sp[:10]:
        print("MODCHECK_SPIKE module=%s result=%s step=%s rel=%.4g median=%.4g x%.2f" % (k[0], k[1], t, x, med, times(x, med)))
    if na:
        t, k, o = first_nonfinite(na)
        w = worst[0] if worst else sp[0][0] if sp else None
        print("MODCHECK_RESULT=NONFINITE module=%s result=%s step=%s origin=%s nonfinite=%d%s%s" % (
            k[0], k[1], t, o, len(na), " wrong=%s:%s" % w if w else "", tail))
    elif not keys and not both:
        print("MODCHECK_RESULT=NO_OVERLAP")
    elif not worst and sp:
        k, t, x, med, n, cnt = sp[0]
        print("MODCHECK_RESULT=WRONG module=%s result=%s step=%s rel=%.4g x%.2f intermittent=%d/%d  (one call off, the "
              "others right: replay it under contention -- step4-lockstep.md)" % (k[0], k[1], t, x, times(x, med), cnt, n))
    elif worst:
        k, ratio = worst
        c = ca.get(k)
        print("MODCHECK_RESULT=WRONG module=%s result=%s rel=%.4g ratio=%.3g consistency=%s%s" % (
            k[0], k[1], ra[k], ratio, "-" if c is None else "%.3f" % c, tail))
    else:
        print("MODCHECK_RESULT=CLEAN results=%d%s" % (len(keys), tail))
    return 0


if __name__ == "__main__":
    sys.exit(main())
