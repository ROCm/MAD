#!/usr/bin/env python3
"""Do two training configurations converge differently, beyond seed noise? (debug-numeric convergence mode)

    python3 scripts/curve_compare.py --a A.s0/outputs.jsonl A.s1/outputs.jsonl A.s2/outputs.jsonl \
        --ref REF.s0/outputs.jsonl REF.s1/outputs.jsonl REF.s2/outputs.jsonl \
        [--arm NAME=F1,F2,F3 ...] [--paired] [--metrics loss,gnorm] [--window W] [--json curve.json]

Each file is one run (one seed) of an arm: a diff_tap `outputs.jsonl` (`{"kind": "step", "i", "loss", "gnorm"}`),
a JSONL of per-step dicts (`{"step": n, "loss": x, ...}`), a CSV with a `step` column, or a text log read with
`--re NAME=REGEX` (group 1 the step, group 2 the value; or one group, the value, the step then being the
match's index) -- built-in patterns cover torchtitan, Megatron / Primus and HF Trainer logs (`--re` replaces them).

The question is statistical: two runs of ONE configuration drift apart by themselves (backward atomics,
amplified step by step), so a single pair of curves cannot show a slow divergence. Per metric, the steps are cut
into windows; each run gives one number per window (the mean of log(value) for a positive metric); the arms
are compared per window across their runs with Welch's t-test (`--paired`: seed i of A and seed i of ref
share init and data order -- a paired t-test on the differences, far more sensitive). Verdicts, per metric and
overall, last line:

  CONVERGE_RESULT=DIVERGE metric=<m> at=<step> direction=<+|-> gap=<..> p=<..> growing=<yes|no> ...
      the earliest window from which PERSIST consecutive windows differ (p < ALPHA, same sign, |gap| >= the
      metric's MIN_EFFECT); `gap` = A minus ref (relative, from logs: +0.01 = A 1% higher), `growing` = the gap
      widens over the rest of the run (a drift, not an offset)
  CONVERGE_RESULT=SAME            no such run of windows, and over the last third of the run the gap is shown to
                                  be inside +-MIN_EFFECT (equivalence test: `end_bound` = |gap| + its 90% half-width)
  CONVERGE_RESULT=NOISE_TOO_HIGH  neither: more seeds, a longer horizon, or the tensor-level comparison (lockstep)
  CONVERGE_RESULT=NONFINITE       a run went non-finite: the NaN path (step 4), not this one
  CONVERGE_RESULT=NEED_SEEDS      fewer than 2 runs in both arms: no noise estimate; `first_gap=<step>` = where
                                  the gap opens for good (>= MIN_EFFECT from there on; `-`: it does not) -- the
                                  seeds wave's horizon (two good and bad logs of the user's, step1-converge.md)
  CONVERGE_RESULT=NO_OVERLAP      the arms share no logged steps

`--arm NAME=F1,F2,...` (A with one switch flipped, its runs): `CONVERGE_ARM name=<n> verdict=... vs_a=<verdict><dir>`
-- against ref, and A against the arm; while A DIVERGEs, an arm that does not diverge from ref and from which A
diverges in the same direction names the switch (`CONVERGE_SWITCH=<n>`; several: they share the component; none:
NONE_SINGLE).

No torch, no scipy: runs on the login node.
"""
import argparse
import csv
import json
import math
import re
import sys

ALPHA = 0.01           # per-window two-sided p threshold
PERSIST = 3            # consecutive significant windows, same sign
N_WINDOWS = 20         # default window = ceil(steps / N_WINDOWS)
# smallest gap that matters, in log space for a positive metric (0.01 = 1%): two CORRECT implementations (bf16
# vs an fp32 reference) may differ by a real but harmless offset that enough seeds make significant; and with 3
# seeds the confidence interval cannot get much below ~1% of the loss (run-to-run drift), so a smaller floor
# would leave every clean comparison at NOISE_TOO_HIGH
MIN_EFFECT = {"loss": 0.01, "gnorm": 0.1, "default": 0.01}

# built-in log patterns: (metric, regex with groups (step, value))
NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf|-inf)"
BUILTIN_RE = [
    # torchtitan: "step:  10  loss:  7.1234  grad_norm:  1.2345 ..."
    ("loss", r"step:\s*(\d+)\s.*?\bloss:\s*" + NUM),
    ("gnorm", r"step:\s*(\d+)\s.*?\bgrad_norm:\s*" + NUM),
    # Megatron / Primus: " iteration       10/    1000 | ... lm loss: 7.123E+00 | ... grad norm: 1.234 |"
    ("loss", r"iteration\s+(\d+)\s*/.*?\blm loss:\s*" + NUM),
    ("gnorm", r"iteration\s+(\d+)\s*/.*?\bgrad norm:\s*" + NUM),
]
# HF Trainer prints dicts without a step: "{'loss': 2.31, 'grad_norm': 1.2, 'learning_rate': ..., 'epoch': 0.1}"
HF_RE = [("loss", r"\{'loss': " + NUM), ("gnorm", r"\{'loss': [^}]*'grad_norm': " + NUM)]


# ---- input -------------------------------------------------------------------------------------------------


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_run(path, res=None):
    """-> {metric: {step: value}}"""
    out = {}

    def put(m, step, v):
        v = _num(v)
        if v is not None:
            out.setdefault(m, {})[int(step)] = v

    with open(path, errors="replace") as f:
        head = f.read(4096)
        f.seek(0)
        if res is None and head.lstrip().startswith("{") and '"' in head.split("\n", 1)[0]:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("kind") == "meta":
                    continue
                step = r.get("i", r.get("step", r.get("iteration")))
                if step is None:
                    continue
                for k, v in r.items():
                    if k not in ("kind", "i", "step", "iteration", "inp") and not isinstance(v, (list, dict, str)):
                        put(k, step, v)
            return out
        if res is None and "," in head.split("\n", 1)[0] and "step" in head.split("\n", 1)[0].lower():
            rd = csv.DictReader(f)
            cols = [k.strip().lower() for k in rd.fieldnames or []]
            # `step`, else one that ends with it (`global_step`, `train/step`); none: the file is read as a log
            sk = next((k for k, c in zip(rd.fieldnames or [], cols) if c == "step"), None) or \
                next((k for k, c in zip(rd.fieldnames or [], cols) if re.search(r"(^|[^a-z])step$", c)), None)
            if sk is not None:
                for r in rd:
                    for k, v in r.items():
                        if k != sk:
                            put(k.strip(), r[sk], v)
                return out
            f.seek(0)
        text = f.read()
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)          # log colours
    pats = res if res is not None else BUILTIN_RE
    for m, rx in pats:
        rc = re.compile(rx, re.M)        # a log is many lines: ^ / $ are a line's (2026-12-17: `^` matched nothing)
        for n, mt in enumerate(rc.finditer(text)):
            if rc.groups >= 2:
                put(m, mt.group(1), mt.group(2))
            else:
                put(m, n, mt.group(1))
    if res is None and not out:
        for m, rx in HF_RE:
            for n, mt in enumerate(re.finditer(rx, text)):
                put(m, n, mt.group(1))
    return out


# ---- statistics (no scipy) -----------------------------------------------------------------------------------


def _tiny(x):
    return x if abs(x) > 1e-300 else 1e-300


def _betacf(a, b, x):
    """Continued fraction of the incomplete beta (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 / _tiny(1.0 - qab * x / qap)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 / _tiny(1.0 + aa * d)
            c = _tiny(1.0 + aa / c)
            h *= d * c
        if abs(d * c - 1.0) < 3e-14:
            break
    return h


def _ibeta(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def t_pvalue(t, df):
    """Two-sided p of Student's t."""
    if not math.isfinite(t):
        return 0.0
    if df <= 0:
        return 1.0
    return _ibeta(df / 2.0, 0.5, df / (df + t * t))


def t_crit(df, alpha=ALPHA):
    lo, hi = 0.0, 1e6
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_pvalue(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def _mean(xs):
    return sum(xs) / len(xs)


def _var(xs):
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1) if len(xs) > 1 else 0.0


def welch(a, r):
    """-> (diff, se, df). One arm may have a single run: its variance is taken from the other (pooled)."""
    d = _mean(a) - _mean(r)
    va, vr = _var(a), _var(r)
    if len(a) < 2:
        va = vr
    if len(r) < 2:
        vr = va
    sa, sr = va / len(a), vr / len(r)
    se = math.sqrt(sa + sr)
    if se == 0:
        return d, 0.0, max(len(a) + len(r) - 2, 1)
    num, den = (sa + sr) ** 2, 0.0
    if len(a) > 1:
        den += sa * sa / (len(a) - 1)
    if len(r) > 1:
        den += sr * sr / (len(r) - 1)
    return d, se, (num / den if den > 0 else max(len(a) + len(r) - 2, 1))


def paired(a, r):
    ds = [x - y for x, y in zip(a, r)]
    return _mean(ds), (math.sqrt(_var(ds) / len(ds)) if len(ds) > 1 else 0.0), max(len(ds) - 1, 1)


# ---- comparison ----------------------------------------------------------------------------------------------


def compare_metric(runs_a, runs_r, metric, window=None, is_paired=False, alpha=ALPHA, persist=PERSIST,
                   min_effect=None):
    """runs_*: list of {step: value}. -> dict with verdict and per-window rows."""
    me = MIN_EFFECT.get(metric, MIN_EFFECT["default"]) if min_effect is None else min_effect
    steps = set(runs_a[0])
    for r in runs_a[1:] + runs_r:
        steps &= set(r)
    steps = sorted(steps)
    if not steps:
        return {"metric": metric, "verdict": "NO_OVERLAP"}
    for name, runs in (("A", runs_a), ("REF", runs_r)):
        for k, r in enumerate(runs):
            bad = [t for t in steps if not math.isfinite(r[t])]
            if bad:
                return {"metric": metric, "verdict": "NONFINITE", "arm": name, "run": k, "at": bad[0]}
    pos = all(r[t] > 0 for r in runs_a + runs_r for t in steps)
    tf = math.log if pos else (lambda x: x)
    w = window or max(1, math.ceil(len(steps) / N_WINDOWS))
    if len(runs_a) < 2 and len(runs_r) < 2:
        # no noise estimate, but where the gap opens sizes the seeds wave's horizon: the first window from which
        # |gap| >= MIN_EFFECT on every later window
        gaps = [(steps[k], _mean([tf(runs_a[0][t]) - tf(runs_r[0][t]) for t in steps[k:k + w]]))
                for k in range(0, len(steps), w)]
        first = None
        for k in range(len(gaps) - 1, -1, -1):
            if abs(gaps[k][1]) < me:
                break
            first = gaps[k][0]
        return {"metric": metric, "verdict": "NEED_SEEDS", "steps": len(steps), "first_gap": first,
                "end_gap": gaps[-1][1], "log_scale": pos, "min_effect": me}
    if is_paired and len(runs_a) != len(runs_r):
        is_paired = False
    rows = []
    for s0 in range(0, len(steps), w):
        win = steps[s0:s0 + w]
        if len(win) < max(1, w // 2) and rows:          # a short tail window joins nothing: dropped
            break
        xa = [_mean([tf(r[t]) for t in win]) for r in runs_a]
        xr = [_mean([tf(r[t]) for t in win]) for r in runs_r]
        d, se, df = paired(xa, xr) if is_paired else welch(xa, xr)
        if se > 0:
            p = t_pvalue(d / se, df)
        else:
            p = 0.0 if d != 0 else 1.0
        half = t_crit(df, 0.05) * se
        sig = p < alpha and abs(d) >= me
        rows.append({"from": win[0], "to": win[-1], "gap": d, "se": se, "df": df, "p": p, "ci95": half,
                     "sig": sig, "sign": (d > 0) - (d < 0)})
    at, run_ = None, 0
    for k, row in enumerate(rows):
        if row["sig"] and run_ and row["sign"] == rows[k - 1]["sign"]:
            run_ += 1
        else:
            run_ = 1 if row["sig"] else 0
        if run_ >= persist:
            at = k - persist + 1
            break
    res = {"metric": metric, "window": w, "steps": len(steps), "first_step": steps[0], "last_step": steps[-1],
           "runs_a": len(runs_a), "runs_ref": len(runs_r), "paired": is_paired, "log_scale": pos,
           "min_effect": me, "rows": rows}
    if at is not None:
        tail = rows[at:]
        # growing: the gap's least-squares slope over the windows from `at` on has the gap's sign, and the last
        # third's mean gap exceeds the first third's by > 1.5x
        n = len(tail)
        xs = list(range(n))
        mx, my = _mean(xs), _mean([r["gap"] for r in tail])
        sxx = sum((x - mx) ** 2 for x in xs) or 1.0
        slope = sum((x - mx) * (r["gap"] - my) for x, r in zip(xs, tail)) / sxx
        third = max(1, n // 3)
        g0 = abs(_mean([r["gap"] for r in tail[:third]]))
        g1 = abs(_mean([r["gap"] for r in tail[-third:]]))
        growing = (slope * rows[at]["sign"] > 0) and g1 > 1.5 * g0
        sig_after = sum(1 for r in tail if r["sig"] and r["sign"] == rows[at]["sign"])
        res.update(verdict="DIVERGE", at=rows[at]["from"], direction="+" if rows[at]["sign"] > 0 else "-",
                   gap=rows[at]["gap"], p=rows[at]["p"], end_gap=rows[-1]["gap"], growing=growing,
                   sig_windows="%d/%d" % (sig_after, n))
        return res
    # SAME is an equivalence test (TOST, 5% each side) on one pooled window over the last third of the steps
    # (per-step noise averages out; run-to-run drift does not): the gap's 90% interval must lie inside
    # +-MIN_EFFECT. A false SAME tells the user there is no bug, so it must be earned; anything else is
    # NOISE_TOO_HIGH. Simulated (tests/converge noise model, 3 + 3 seeds, 200 trials each, 2026-12-16): no bias ->
    # SAME 186, NOISE 14, DIVERGE 0; a 1.5% drift -> NOISE 187, DIVERGE 13, SAME 0; 3% -> DIVERGE 168, NOISE 32
    tail = steps[-max(1, len(steps) // 3):]
    xa = [_mean([tf(r[t]) for t in tail]) for r in runs_a]
    xr = [_mean([tf(r[t]) for t in tail]) for r in runs_r]
    d, se, df = paired(xa, xr) if is_paired else welch(xa, xr)
    bound = abs(d) + t_crit(df, 0.10) * se
    res.update(verdict="SAME" if bound < me else "NOISE_TOO_HIGH", end_gap=d, end_bound=bound)
    return res


ORDER = {"NONFINITE": 0, "DIVERGE": 1, "NOISE_TOO_HIGH": 2, "SAME": 3, "NEED_SEEDS": 4, "NO_OVERLAP": 5}


def overall(per_metric):
    """The earliest DIVERGE across metrics (ties: loss first); else the worst verdict."""
    if not per_metric:
        return {"verdict": "NO_OVERLAP"}
    vs = list(per_metric.values())
    nf = [v for v in vs if v["verdict"] == "NONFINITE"]
    if nf:
        return min(nf, key=lambda v: v["at"])
    dv = [v for v in vs if v["verdict"] == "DIVERGE"]
    if dv:
        return min(dv, key=lambda v: (v["at"], v["metric"] != "loss"))
    if any(v["verdict"] == "NOISE_TOO_HIGH" for v in vs):
        return next(v for v in vs if v["verdict"] == "NOISE_TOO_HIGH")
    if all(v["verdict"] == "SAME" for v in vs):
        return next(v for v in vs if v["metric"] == "loss") if "loss" in per_metric else vs[0]
    return min(vs, key=lambda v: ORDER[v["verdict"]])


def compare_arms(files_a, files_r, args, res_pats):
    ra = [load_run(f, res_pats) for f in files_a]
    rr = [load_run(f, res_pats) for f in files_r]
    metrics = args.metrics.split(",") if args.metrics else sorted(
        set.intersection(*[set(r) for r in ra + rr]) if ra + rr else set())
    per = {}
    for m in metrics:
        if all(m in r for r in ra + rr):
            me = args.min_effect
            if isinstance(me, dict):
                me = me.get(m)                      # a metric not named keeps its default
            per[m] = compare_metric([r[m] for r in ra], [r[m] for r in rr], m, args.window, args.paired,
                                    args.alpha, args.persist, me)
    return per


def fmt(v):
    s = "metric=%s" % v.get("metric", "-")
    if v["verdict"] == "DIVERGE":
        s += " at=%d direction=%s gap=%+.4g p=%.2g end_gap=%+.4g growing=%s sig_windows=%s" % (
            v["at"], v["direction"], _rel(v, "gap"), v["p"], _rel(v, "end_gap"), "yes" if v["growing"] else "no",
            v["sig_windows"])
    elif v["verdict"] in ("SAME", "NOISE_TOO_HIGH"):
        s += " end_gap=%+.4g end_bound=%.3g min_effect=%.3g" % (_rel(v, "end_gap"), v["end_bound"], v["min_effect"])
    elif v["verdict"] == "NEED_SEEDS":
        s += " first_gap=%s end_gap=%+.4g min_effect=%.3g" % (
            "-" if v["first_gap"] is None else v["first_gap"], _rel(v, "end_gap"), v["min_effect"])
    elif v["verdict"] == "NONFINITE":
        s += " arm=%s run=%d at=%d" % (v["arm"], v["run"], v["at"])
    if "steps" in v:
        s += " steps=%d" % v["steps"]
    if "window" in v:
        s += " window=%d runs=%d/%d%s" % (v["window"], v["runs_a"], v["runs_ref"], " paired" if v["paired"] else "")
    return s


def _rel(v, k):
    """A gap in log space as a relative difference (A 1% higher = +0.01)."""
    return math.expm1(v[k]) if v.get("log_scale") else v[k]


def same_seed(f1, f2, res=None):
    """Two runs of one arm with the same seed: (first step whose loss -- else the first metric -- differs, its rel) or
    None when every common step is bit-identical. A deterministic run repeats itself exactly; one that does not has
    nondeterminism (atomics, a race, contention): together with a REF that repeats exactly, the gap's suspect."""
    a, b = load_run(f1, res), load_run(f2, res)
    ms = [m for m in ("loss",) if m in a and m in b] or sorted(set(a) & set(b))
    if not ms:
        return "none", None
    m = ms[0]
    for t in sorted(set(a[m]) & set(b[m])):
        if a[m][t] != b[m][t]:
            return t, abs(a[m][t] - b[m][t]) / max(abs(b[m][t]), 1e-30)
    return None, None


def _min_effect(v):
    if "=" not in v:
        return float(v)
    return {k.strip(): float(x) for k, _, x in (p.partition("=") for p in v.split(",") if p.strip())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", nargs="+", required=True, help="the user's configuration: one file per run (seed)")
    p.add_argument("--ref", nargs="+", required=True, help="the reference configuration: one file per run")
    p.add_argument("--arm", action="append", default=[], metavar="NAME=F1,F2", help="A with one switch flipped")
    p.add_argument("--paired", action="store_true", help="run i of A and run i of ref share seed and data order")
    p.add_argument("--metrics", help="comma list (default: every metric all runs have)")
    p.add_argument("--re", action="append", default=[], metavar="NAME=REGEX",
                   help="log pattern: groups (step, value) or (value); replaces the built-in patterns")
    p.add_argument("--window", type=int, help="steps per window (default: steps / %d)" % N_WINDOWS)
    p.add_argument("--alpha", type=float, default=ALPHA)
    p.add_argument("--persist", type=int, default=PERSIST)
    p.add_argument("--min-effect", type=_min_effect, metavar="X|METRIC=X,...",
                   help="smallest gap that matters (log space for positive metrics): one value for every metric, or "
                        "per metric (gnorm=0.025: the user's gap is a 5%% grad norm; loss keeps its 1%%)")
    p.add_argument("--json", help="write the full result (per-window rows) here")
    p.add_argument("--same-seed", action="append", default=[], metavar="NAME=F1,F2",
                   help="two runs of one arm with the same seed: are they bit-identical?")
    args = p.parse_args(argv)
    res_pats = None
    if args.re:
        res_pats = []
        for s in args.re:
            n, _, rx = s.partition("=")
            if not re.fullmatch(r"\w+", n):            # a bare regex (2026-12-17: LOGRE without `loss=`): the loss
                n, rx = "loss", s
            res_pats.append((n, rx))

    a_differs = False
    for x in args.same_seed:
        name, _, fs = x.partition("=")
        f1, _, f2 = fs.partition(",")
        t, r = same_seed(f1, f2, res_pats)
        a_differs = a_differs or (name == "A" and t not in (None, "none"))
        print("CONVERGE_SAME_SEED arm=%s %s" % (name, "identical" if t is None else "no_curve" if t == "none"
                                                 else "differs step=%d rel=%.3g" % (t, r)))
    per = compare_arms(args.a, args.ref, args, res_pats)
    for m, v in sorted(per.items()):
        print("ND_CURVE verdict=%s %s" % (v["verdict"], fmt(v)))
    ov = overall(per)
    arms, vs_a = {}, {}
    for spec in args.arm:
        name, _, files = spec.partition("=")
        arms[name] = overall(compare_arms(files.split(","), args.ref, args, res_pats))
        if arms[name]["verdict"] == "NOISE_TOO_HIGH" and not args.paired and not a_differs \
                and len(files.split(",")) == len(args.ref) >= 3:
            # seed i of the arm ran seed i of REF's batches: a fix that prints REF's own curve was NOISE_TOO_HIGH on
            # the spread between seeds (2026-12-23, 3 runs). Only a paired SAME replaces the verdict.
            both = overall(compare_arms(files.split(","), args.ref, argparse.Namespace(**dict(vars(args), paired=True)),
                                        res_pats))
            if both["verdict"] == "SAME":
                arms[name] = both
        if ov["verdict"] == "DIVERGE":     # A against the arm: does flipping the switch move the curve REF's way?
            per_x = compare_arms(args.a, files.split(","), args, res_pats)
            vs_a[name] = per_x.get(ov["metric"], {"verdict": "NO_OVERLAP"})
        print("CONVERGE_ARM name=%s verdict=%s %s%s" % (
            name, arms[name]["verdict"], fmt(arms[name]),
            (" vs_a=%s%s" % (vs_a[name]["verdict"], vs_a[name].get("direction", ""))) if name in vs_a else ""))
    out = {"verdict": ov["verdict"], "overall": ov, "metrics": per, "arms": arms, "vs_a": vs_a}
    if ov["verdict"] == "DIVERGE" and arms:
        # the switch that removes the divergence: its arm does not diverge from REF, and A diverges from it the way
        # A diverges from REF (proving SAME is too strict here: the arm still differs from REF in every other
        # switch, harmlessly -- 2026-12-16, P1's blas arm: +0.3% from REF, bound 1.1%, NOISE_TOO_HIGH)
        fixers = [n for n, v in arms.items() if v["verdict"] != "DIVERGE" and vs_a[n]["verdict"] == "DIVERGE"
                  and vs_a[n].get("direction") == ov["direction"]]
        out["switch"] = fixers[0] if len(fixers) == 1 else (",".join(fixers) if fixers else "NONE_SINGLE")
        print("CONVERGE_SWITCH=%s" % out["switch"])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    print("CONVERGE_RESULT=%s %s" % (ov["verdict"], fmt(ov)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
