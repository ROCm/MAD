#!/usr/bin/env python3
"""Which tensor leaves the reference first, and in which phase of the step? (debug-numeric convergence mode)

    python3 scripts/telemetry_compare.py --a A/telemetry.jsonl --a2 A2/telemetry.jsonl --ref REF/telemetry.jsonl \
        [--json telemetry.json] [--top 10]
    python3 scripts/telemetry_compare.py --calibrate --a X/telemetry.jsonl --ref Y/telemetry.jsonl   # clean runs

Input: the diff tap's per-tensor telemetry (ND_DIFF_TELEMETRY, scripts/diff_tap/nd_train_tap.py) of runs with
the SAME seed and data: A (the user's configuration), A2 (A again: the run-to-run noise) and REF. Per tensor
and logged event -- act (a module's output, forward), grad (a parameter's gradient, backward), param (a parameter
after optimizer.step) -- the relative L2 difference of two runs is estimated from the random-sign projections:
rel = sqrt(mean_k (s_k(A) - s_k(B))^2) / ||x||.

A tensor is flagged at an event when rel(A, REF) exceeds
    max(FLOOR[kind], X x rel(A, A2), M x the median rel(A, REF) over that event's tensors of the kind,
        P x the median over its peers)
and rel(A2, REF) does too (REF is the odd one out), and at its next PERSIST - 1 events of that kind; and above
P x the median of its peers -- the same parameter in the other layers (layer index stripped), when there are
>= 4 (no peers -- embedding, lm_head, final norm -- the kind margin doubles). The median terms find a few
tensors that differ far more than the rest -- a fault in some layers; a fault everywhere
raises the median itself, which the kind-level test catches: median rel(A, REF) > max(FLOOR, X x median rel(A,
A2)) on two events in a row = GLOBAL.

The events are judged in the order they happen -- step t's act, grad, param, then step t+1 -- so the first
event that deviates names the phase: act -> fwd (the forward computes differently with the same weights), grad ->
bwd (same forward, different gradients), param -> optim (same gradients, different update) -- unless those
weights' gradients at that step are >= GRAD_X x the gradients' median (below the grad floor, but Adam scales an
error up): then bwd, `grad_ratio=` on the line. A tensor is also judged against its own past: above H x the
median of its earlier events (>= 3), so a tensor that is noisy by nature does not flag late. Last line:

  TELEMETRY_RESULT=FIRST step=<t> phase=<fwd|bwd|optim> kind=<k> tensors=<n> layers=<i,j|-> top=<name> score=<x>
  TELEMETRY_RESULT=CLASS step=<t> phase=<p> kind=<k> group=<model.layers.#.<sub>.<proj>.weight> tensors=<n> ...
      one tensor in EVERY layer (a peer group, layer index as #) moves far above the rest: the same op everywhere --
      a kernel wrong for one shape
  TELEMETRY_RESULT=GLOBAL step=<t> phase=<p> kind=<k> median=<rel> threshold=<thr> [first=<module>]
      everything of a kind moves at once (the median above GLOBAL_FLOOR); an act event names the first module, in
      the forward's call order, that is already off. Free-running, the phase of a slow fault is a hint: a drift in
      the weights moves the next steps' activations and gradients too -- lockstep (step4-lockstep.md) decides
  TELEMETRY_HPARAM step=<t> g<i>.<key>:A=..,REF=..   the optimizer's hyperparameters (lr after the scheduler, betas,
      eps, weight decay) differ between the arms from step t: a schedule or a config (implementation flags --
      foreach, fused -- are not compared)
  TELEMETRY_RESULT=INTERMITTENT run=<A|A2> step=<t> phase=<p> kind=<k> tensor=<name> rel=<..> agree=<..> x<jump>
      spikes=<n>: ONE of the two A runs jumps away from both others at a step while those two still agree -- a fault
      that fires in some runs and steps, not in all: a race, uninitialised memory, a contention-dependent kernel.
      The FIRST / CLASS rules need both A runs off REF alike and never see it; this one is judged first. The odd
      run is off everywhere after its jump (its weights moved), so only a jump from agreement counts
      (`step4-lockstep.md`, the contention path)
  TELEMETRY_RESULT=NONFINITE step=<t> phase=<p> kind=<k> tensor=<name> runs=<A|A2|A,A2|REF|..> tensors=<n> layers=<..>
      a tensor is NaN / Inf in <runs> and finite in the others: the first one, in the order the step computed them
      (activations and gradients are recorded as they are made), so the tensor nearest the producer; <n> = how many
      at that event. One of A's two runs alone: a fault that fires in some runs. Judged before the rules above unless
      they name an earlier event -- then that is the result, with `nonfinite_step=<t>`. A tensor non-finite in
      EVERY run at an event (a skipped fp16 step) is no difference: left out there, counted as `nonfinite_all=<n>`
  TELEMETRY_RESULT=NONE_ABOVE events=<n>     no tensor leaves the noise: the bug is below the floors, or later
  TELEMETRY_RESULT=NO_OVERLAP               the runs share no logged event

`TELEMETRY_TOP` lines list the flagged tensors at the first event, by score. `layers` = the `layers.<i>` /
`h.<i>` / `blocks.<i>` indices among them. --calibrate: per kind, the distribution of rel(X, Y) over tensors and
events (median, p90, max) -- set FLOOR above a clean pair's p90.

No torch: runs on the login node.
"""
import argparse
import json
import math
import os
import re
import sys

ORDER = {"act": 0, "grad": 1, "param": 2}
PHASE = {"act": "fwd", "grad": "bwd", "param": "optim"}
# rel(A, REF) two correct implementations may show on one tensor: the p99 of a clean pair (Qwen2.5-0.5B fine-tune,
# bf16 autocast, A = hipBLASLt / flash SDPA vs the catalogue's REF, 50 steps, MI350X, 2026-12-16). One model:
# re-calibrate on a clean pair of the user's (--calibrate) when the verdict is marginal.
FLOOR = {"act": 0.06, "grad": 0.37, "param": 1.5e-3}
# the same in lockstep (every step from the same state: one step's numerics, nothing accumulated) -- p99 of a clean
# lockstep pair, same model and arms, steps 1-3, 2026-12-16
LOCKSTEP_FLOOR = {"act": 0.03, "grad": 0.2, "param": 1.5e-4}
# the same for an event's MEDIAN (the GLOBAL test: every tensor of a kind moves): 1.5 x the largest event median of
# the clean pairs (4 free-running pairs over 50 steps; the lockstep pair, steps 1-3), 2026-12-16 -- a median is far
# steadier than one tensor, so the per-tensor p99 above hid a planted fault (median 1.1e-3 at step 40)
GLOBAL_FLOOR = {"act": 0.035, "grad": 0.23, "param": 5.7e-4}
LOCKSTEP_GLOBAL_FLOOR = {"act": 0.013, "grad": 0.075, "param": 4e-5}
# a one-run spike (INTERMITTENT): the odd run >= JUMP x the agreeing pair's rel, and at least SPIKE_MIN (2026-12-17,
# a fault firing in one run: a weight gradient 0.833 off vs A / REF agreeing at 0.0046 -- x183; A and A2 bit-identical
# before; a deterministic run's A vs A2 is 0, a nondeterministic one's moves all three pairs alike)
# the norm test: |l2_A - l2_REF| / max against the same of A vs A2. A racy fault scrambles a tensor's direction
# run to run (A vs A2's projections as far apart as A vs REF's) but not its size (2026-12-17, several ranks: one
# weight's gradient 2.5x REF's norm on every step, A vs A2 within 1.05x -- the projection test said NONE_ABOVE)
XN = 3.0
NORM_FLOOR = {"act": 0.1, "grad": 0.2, "param": 2e-3}
LOCKSTEP_NORM_FLOOR = {"act": 0.05, "grad": 0.1, "param": 5e-4}
JUMP = 20.0
SPIKE_MIN = {"act": 0.02, "grad": 0.05, "param": 1e-3}
IMPL_KEYS = ("foreach", "fused", "capturable", "differentiable")
# REF = A with other script arguments, the same kernels (REF_PLAIN=1): two correct runs then differ only by the
# run-to-run noise, which A vs A2 measures (X x it); these floors only keep exact-zero noise from flagging rounding
# of a reordered sum (2026-12-17, Megatron: the output layer's gradient rel 0.28 with A vs A2 exactly 0 was under
# the cross-kernel floor 0.37)
SAME_KERNEL_FLOOR = {"act": 1e-3, "grad": 1e-3, "param": 1e-5}   # how the optimizer runs, not what it computes
X = 5.0       # x the run-to-run noise (A vs A2)
M = 5.0       # x the event's median over the kind: an outlier tensor
P = 5.0       # x the median of its peers (the same parameter / module in the other layers, >= 4 of them)
PERSIST = 3   # consecutive events of its kind a tensor must stay flagged
H = 5.0       # x the median of the tensor's own earlier rel (>= 3 earlier events): a tensor noisy by nature
#               (2026-12-16 clean, seed 1: k_proj.bias -- its true gradient is 0, softmax ignores a per-row shift,
#               so A and REF differ by pure rounding: rel 1.28 at step 7, 3.45 x the threshold without this term)
GRAD_X = 1.5  # a weight first: its gradient at that step >= this x the gradients' median -> the cause is bwd
#               (an optimizer fault leaves the gradients at ~1 x; a planted GEMM bias in lockstep: 1.96 x)
# FLOOR / P / PERSIST chosen on that clean pair and a planted wgrad bias (three layers) of the same run: every
# floor in {grad .2, .37} x {act .05, .06} x {param 1e-3, 1.5e-3} with P = 5, PERSIST = 3 gives clean NONE_ABOVE
# and planted FIRST step 0 bwd on those layers; PERSIST = 2 or P = 3 flag the clean pair late (steps 2-22: two correct
# implementations drift apart step by step)
LAYER = re.compile(r"(?:^|\.)(?:layers|layer|h|blocks|block)\.(\d+)\.")


HP = {}       # id(events) -> {step: {"g<i>.<key>": value}}: the optimizer's hyperparameters per step (kind hparam)
DATA = {}     # id(events) -> {step: fingerprint of the step's batch} (kind data)
INIT = {}     # id(events) -> (step, {param: record}) before the first recorded update (kind init; several ranks)


def load(path):
    ev, hp, dt, init = {}, {}, {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["kind"] == "hparam":
                hp[r["step"]] = r["h"]
                continue
            if r["kind"] == "data":
                dt[r["step"]] = r["fp"]
                continue
            if r["kind"] == "init":
                init = (r["step"], r["v"])
                continue
            ev[(r["step"], r["kind"])] = r["v"]
    HP[id(ev)] = hp
    DATA[id(ev)] = dt
    if init:
        INIT[id(ev)] = init
    return ev


def finite(x):
    return all(math.isfinite(v) for v in x)


def differs(x, y, tol):
    """Two replicas' records of one tensor: apart by more than tol, or only one of them finite (NaN in both: alike)."""
    if finite(x) != finite(y):
        return True
    return finite(x) and (rel(x, y) or 0.0) > tol


def _topology(paths, ranks):
    """{rank: its data-parallel group} from Megatron's topology[.r<k>].json beside the telemetry; None without it."""
    d, out = os.path.dirname(paths[0]) or ".", {}
    for r in ranks:
        try:
            with open(os.path.join(d, "topology.json" if r == 0 else "topology.r%d.json" % r)) as f:
                out[r] = tuple(json.load(f)["dp_ranks"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return out


def replicas(paths, tol=1e-6):
    """One run's rank files. Which ranks are replicas of one model piece -- the data-parallel group of a pipeline
    stage / a tensor-parallel slice -- is read from what holds before training, never from a step's result: a rank
    already off after the first update would be a group of its own, compared with nobody, and the run AGREE. In
    this order: Megatron's topology files; equal weights before the first update (kind `init`); for recordings
    without them, equal weights (not `@shard`) after it. Ranks of different stages or slices, whose same-named tensors
    are other layers, are never compared (2026-12-17, Megatron PP2 x DP4: comparing every rank with rank 0 gave a
    false DIVERGE in every arm). A parallel layout gives every piece the same number of replicas, so of the groups
    that hold the same tensors a smaller one is the odd ranks of the piece it is closest to: joined to it and
    compared. Within a group: which ranks saw the same batch at every step (a data-parallel group must not --
    pipeline / tensor-parallel peers of different groups may), and the first step / weight where its members stop
    agreeing (a collective, an RNG, a data or an ordering fault on some replicas) -- `kind=init`: before training (a
    broadcast that did not reach them, a seed per rank). Only weights are compared: gradients before the reduce differ
    by design. Ranks with nothing replicated (FSDP2) form a group when they hold the same set of shards."""
    runs = {}
    for p in paths:
        m = re.search(r"\.r(\d+)\.jsonl$", p)
        runs[int(m.group(1)) if m else 0] = load(p)
    ranks = sorted(runs)
    out = []
    if not ranks:
        return out

    def first_param(r):
        ps = sorted(t for t, k in runs[r] if k == "param")
        return runs[r][(ps[0], "param")] if ps else {}
    init = {r: INIT.get(id(runs[r]), (0, {}))[1] for r in ranks}
    known = all(init.values())
    fp = init if known else {r: first_param(r) for r in ranks}

    def modules(r):
        acts = sorted(t for t, k in runs[r] if k == "act")
        return set(runs[r][(acts[0], "act")]) if acts else set()
    md = {r: modules(r) for r in ranks}

    def common(r1, r2):
        return [n for n in fp[r1] if not n.endswith("@shard") and n in fp[r2]]

    def same(r1, r2):
        c = common(r1, r2)
        if c:
            return not any(differs(fp[r1][n], fp[r2][n], tol) for n in c)
        # nothing replicated (FSDP2, Megatron's distributed optimizer: every weight a shard, and a distributed
        # optimizer's ranks even own different shards): the same modules run = the same model piece, one data-parallel
        # group; a pipeline stage runs other layers. Without activations: the same set of shards.
        if md[r1] or md[r2]:
            return md[r1] == md[r2]
        return bool(fp[r1]) and set(fp[r1]) == set(fp[r2])
    topo, groups = _topology(paths, ranks), []
    for r in ranks:
        for g in groups:
            if topo[g[0]] == topo[r] if topo else same(g[0], r):
                g.append(r)
                break
        else:
            groups.append([r])

    def alike(g, h):         # the same tensors: pieces of one model a layout replicates equally often
        return set(fp[g[0]]) == set(fp[h[0]]) and md[g[0]] == md[h[0]] and bool(common(g[0], h[0]))

    def distance(g, h):
        c = common(g[0], h[0])
        return sum(min(rel(fp[g[0]][n], fp[h[0]][n]) or 0.0, 2.0) for n in c) / len(c)
    while not topo:
        odd = [g for g in groups if any(len(h) > len(g) and alike(g, h) for h in groups)]
        if not odd:
            break
        g = min(odd, key=len)
        h = min((h for h in groups if h is not g and alike(g, h)), key=lambda h: (distance(g, h), -len(h)))
        groups.remove(g)
        big, small = (h, g) if len(h) >= len(g) else (g, h)
        groups[groups.index(h)] = big + small                 # the majority's first rank stays the base
    how = "Megatron's data-parallel groups" if topo else "equal weights before the first update" if known else \
        "equal weights after the first recorded update"
    out.append("TELEMETRY_GROUPS %s  (replicas: %s)" % (" | ".join(",".join(map(str, g)) for g in groups), how))
    shared_all, first = [], None
    for g in groups:
        if len(g) < 2:
            continue
        steps = sorted(set.intersection(*[set(DATA[id(runs[r])]) for r in g]))
        by = {}
        for r in g:
            by.setdefault(tuple(DATA[id(runs[r])][t] for t in steps), []).append(r)
        shared_all += [sorted(x) for x in by.values() if len(x) > 1 and steps]
        evs = [((INIT[id(runs[g[0]])][0], "init"), init)] if known else []
        evs += [(e, {r: runs[r][e] for r in g}) for e in events(*[runs[r] for r in g]) if e[1] == "param"]
        for e, v in evs:
            hit = next(((n, bad) for n in v[g[0]] if not n.endswith("@shard") and all(n in v[r] for r in g)
                        for bad in [[r for r in g[1:] if differs(v[r][n], v[g[0]][n], tol)]] if bad), None)
            if hit:
                pos = (e[0], e[1] != "init")
                if first is None or pos < first[0]:
                    first = (pos, e, hit[0], sorted(hit[1]), g[0])
                break
    out.append("TELEMETRY_DATA %s" % ("shared=" + ";".join(",".join(map(str, x)) for x in shared_all) +
                                      " (replicas of one group read the same batches)"
                                      if shared_all else "distinct within every replica group"))
    compared = sum(len(g) > 1 for g in groups)
    if first:
        _, (t, k), n, bad, base = first
        out.append("TELEMETRY_REPLICAS=DIVERGE step=%d kind=%s tensor=%s ranks=%s (vs rank %d%s)" % (
            t, k, n, ",".join(map(str, bad)), base, ", before the first update" if k == "init" else ""))
    elif compared:
        out.append("TELEMETRY_REPLICAS=AGREE groups=%d" % compared)
    else:
        out.append("TELEMETRY_REPLICAS=NONE groups=0  (no two ranks are replicas: nothing was compared -- tensor- / "
                   "pipeline-parallel pieces only, or weights never broadcast from one rank)")
    return out


def hparam_diff(a, a2, r):
    """The first step whose hyperparameters differ between A and REF while A and A2 agree: (step, {key: (A, REF)})."""
    ha, hr = HP.get(id(a), {}), HP.get(id(r), {})
    h2 = HP.get(id(a2), {}) if a2 is not None else None
    for t in sorted(set(ha) & set(hr)):
        d = {k: (ha[t].get(k), hr[t].get(k)) for k in set(ha[t]) | set(hr[t])
             if ha[t].get(k) != hr[t].get(k) and k.split(".", 1)[-1] not in IMPL_KEYS}
        if h2 is not None and t in h2:
            d = {k: v for k, v in d.items() if h2[t].get(k) == ha[t].get(k)}
        if d:
            return t, d
    return None


def rel(x, y):
    """Relative L2 difference of one tensor in two runs, from [l2, l2_sub, s1..sK]."""
    k = len(x) - 2
    if k <= 0 or len(y) != len(x):
        return None
    d = math.sqrt(sum((a - b) ** 2 for a, b in zip(x[2:], y[2:])) / k)
    den = max(abs(x[1]), abs(y[1]), 1e-30)
    if not all(math.isfinite(v) for v in x + y):
        return float("inf")
    # the full tensors' norms bound the difference from below (| |a| - |b| | <= |a - b|) and see every element: a
    # sparse gradient (an embedding's: only the batch's rows) can fall between the subsample's stride, so the
    # projections alone read a x8 gradient as 0.18 (2026-12-16, FSDP2 rank 0)
    nrel = abs(x[0] - y[0]) / max(abs(x[0]), abs(y[0]), 1e-30)
    return max(d / den, nrel)


def _median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else 0.0


def events(*runs):
    keys = set(runs[0])
    for r in runs[1:]:
        keys &= set(r)
    return sorted(keys, key=lambda e: (e[0], ORDER.get(e[1], 9)))


PEER = re.compile(r"((?:^|\.)(?:layers|layer|h|blocks|block)\.)\d+\.")


def peer(name):
    """The name with its layer index as # (model.layers.#.mlp.up_proj.weight): the same tensor in every layer."""
    return PEER.sub(r"\1#.", "." + name + ".")


def nrel(x, y):
    """Relative difference of the two full tensors' L2 norms (every element: no subsample)."""
    return abs(x[0] - y[0]) / max(abs(x[0]), abs(y[0]), 1e-30) if all(math.isfinite(v) for v in (x[0], y[0])) else float("inf")


def nonfinite(a, a2, r):
    """(the first event where a tensor is non-finite in some runs and finite in others -- (event, tensor, runs, how
    many tensors there) or None --, the number of records non-finite in every run)."""
    runs = [("A", a)] + ([("A2", a2)] if a2 is not None else []) + [("REF", r)]
    first, everywhere = None, 0
    for e in events(*[v for _, v in runs]):
        hits = []
        for n in a[e]:                                        # the order recorded
            if all(n in v[e] for _, v in runs):
                bad = [k for k, v in runs if not finite(v[e][n])]
                everywhere += len(bad) == len(runs)
                if bad and len(bad) < len(runs):
                    hits.append((n, bad))
        if hits and first is None:
            first = (e, hits[0][0], hits[0][1], [n for n, _ in hits])
    return first, everywhere


def compare(a, a2, r, floor=None, x=X, m=M, pm=P, persist=PERSIST, h=H, gfloor=None, nfloor=None):
    floor = dict(FLOOR, **(floor or {}))
    nfloor = dict(NORM_FLOOR, **(nfloor or {}))
    nhist = {}
    gfloor = dict(GLOBAL_FLOOR, **(gfloor or {}))
    hist = {}                                   # (kind, name) -> its earlier rel(A, REF)
    evs = events(a, r) if a2 is None else events(a, a2, r)
    rows = []                                   # per event: (event, {name: (score, rel_ar, thr)}, kind-level)
    for e in evs:
        kind = e[1]
        names = set(a[e]) & set(r[e]) & (set(a2[e]) if a2 is not None else set(a[e]))
        ar = {n: rel(a[e][n], r[e][n]) for n in names}
        # a non-finite tensor has no distance: nonfinite() judges it. Here it neither flags nor clears, and stays out of
        # the thresholds (A and A2 both NaN made the run-to-run noise inf, and nothing was ever above it)
        skip = {n for n in ar if not all(finite(v[e][n]) for v in (a, r) + ((a2,) if a2 is not None else ()))}
        ar = {n: v for n, v in ar.items() if v is not None and n not in skip}
        if skip and not ar:
            continue
        aa = {n: rel(a[e][n], a2[e][n]) for n in ar} if a2 is not None else {}
        a2r = {n: rel(a2[e][n], r[e][n]) for n in ar} if a2 is not None else {}
        med = _median([v for v in ar.values() if math.isfinite(v)])
        # a kind of < 4 tensors (a pipeline rank's last stage: one weight) has no median to stand out from -- its
        # own value is the median: that term would hide it
        small = len(ar) < 4
        nar = {n: nrel(a[e][n], r[e][n]) for n in ar}
        naa = {n: nrel(a[e][n], a2[e][n]) for n in ar} if a2 is not None else {}
        na2r = {n: nrel(a2[e][n], r[e][n]) for n in ar} if a2 is not None else {}
        nmed = _median([v for v in nar.values() if math.isfinite(v)])
        groups = {}
        for n, v in ar.items():
            groups.setdefault(peer(n), []).append(v)
        pmed = {g: (_median(v) if len(v) >= 4 else 0.0) for g, v in groups.items()}
        flagged = {}
        for n, v in ar.items():
            # a tensor with no peers (embedding, lm_head, the final norm) has no layer to stand out from: twice the
            # kind-median margin (2026-12-16 clean wave: lm_head's logits 1.15 x over the plain margin at step 17)
            mm = m if len(groups[peer(n)]) >= 4 else 2 * m
            past = hist.setdefault((kind, n), [])
            own = h * _median(past) if len(past) >= 3 else 0.0
            past.append(v)
            thr = max(floor.get(kind, 0.0), x * (aa.get(n) or 0.0), 0.0 if small else mm * med, pm * pmed[peer(n)], own)
            if v > thr and (a2 is None or (a2r.get(n) or 0.0) > thr):
                flagged[n] = (v / thr if thr > 0 else float("inf"), v, thr)
                continue
            npast = nhist.setdefault((kind, n), [])
            nown = h * _median(npast) if len(npast) >= 3 else 0.0
            nv = nar[n]
            npast.append(nv)
            # only where the run-to-run noise set the projection threshold (A vs A2 apart: a racy run) -- a
            # deterministic pair keeps the projection test alone (2026-12-17: the norm test everywhere flagged
            # norm-weight gradients in clean pairs and turned a data fault's GLOBAL into one module)
            if a2 is None or x * (aa.get(n) or 0.0) < max(floor.get(kind, 0.0), 0.0 if small else mm * med,
                                                         pm * pmed[peer(n)], own):
                continue
            npeer = _median([nar[q] for q in ar if peer(q) == peer(n)]) if len(groups[peer(n)]) >= 4 else 0.0
            nthr = max(nfloor.get(kind, 0.0), XN * (naa.get(n) or 0.0), 0.0 if small else mm * nmed, pm * npeer, nown)
            if nv > nthr and (na2r.get(n) or 0.0) > nthr:
                flagged[n] = (nv / nthr if nthr > 0 else float("inf"), nv, nthr)
        noise = _median([v for v in aa.values() if v is not None]) if aa else 0.0
        kthr = max(gfloor.get(kind, 0.0), x * noise)
        # a whole peer group far above the rest: the same op in every layer -- a kernel wrong for one shape, which
        # the peer term hides (every peer is off alike)
        classes = {}
        for g, vals in groups.items():
            if len(vals) < 4:
                continue
            rest = _median([v for n, v in ar.items() if peer(n) != g and math.isfinite(v)])   # the others
            # a median over >= 4 tensors is steadier than one tensor: a quarter of the floor (2026-12-16 lockstep, a
            # GEMM bias on one weight gradient in every layer: the group 6-7 x the rest, its median at 0.99 x the floor)
            cthr = max(0.25 * floor.get(kind, 0.0), m * rest)
            if pmed[g] > cthr and (a2 is None or _median([a2r.get(n) or 0.0 for n in ar if peer(n) == g]) > cthr):
                classes[g] = pmed[g]
        rows.append((e, flagged, {"median": med, "threshold": kthr, "global": med > kthr, "n": len(ar), "rel": ar,
                                  "classes": classes, "skip": skip}))
    # persistence: flagged at the tensor's next PERSIST - 1 events of the same kind too -- an event too close to
    # the end to show that is not judged (2026-12-16 clean, seed 2: a lone flag at the last step)
    nxt = {}
    for i, (e, fl, _) in enumerate(rows):
        nxt[i] = [j for j in range(i + 1, len(rows)) if rows[j][0][1] == e[1]][:persist - 1]
    for i, (e, fl, kl) in enumerate(rows):
        js = nxt[i]
        full = len(js) == persist - 1
        keep = {n: v for n, v in fl.items() if full and all(n in rows[k][1] or n in rows[k][2]["skip"] for k in js)}
        if keep:
            res = {"result": "FIRST", "step": e[0], "kind": e[1], "phase": PHASE[e[1]], "flagged": keep,
                   "median": kl["median"], "events": len(rows)}
            _phase_fix(res, rows, e, list(keep))
            return res
        cls = {g: v for g, v in kl["classes"].items() if full and all(g in rows[k][2]["classes"] for k in js)}
        if cls:
            g = max(cls, key=cls.get)
            members = [n for n in kl["rel"] if peer(n) == g]
            res = {"result": "CLASS", "step": e[0], "kind": e[1], "phase": PHASE[e[1]], "group": g.strip("."),
                   "group_median": cls[g], "median": kl["median"], "tensors": len(members), "events": len(rows)}
            _phase_fix(res, rows, e, members)
            return res
        if kl["global"] and kl["n"] < 4 and full and all(rows[k][2]["global"] for k in js):
            # one or a few tensors (a pipeline rank whose optimizer holds one weight): name them, not "everything"
            tens = sorted(kl["rel"], key=lambda n: -(kl["rel"][n] or 0.0))
            return {"result": "FIRST", "step": e[0], "kind": e[1], "phase": PHASE[e[1]],
                    "flagged": {n: ((kl["rel"][n] or 0.0) / kl["threshold"], kl["rel"][n], kl["threshold"]) for n in tens},
                    "median": kl["median"], "events": len(rows)}
        if kl["global"] and full and all(rows[k][2]["global"] for k in js):
            res = {"result": "GLOBAL", "step": e[0], "kind": e[1], "phase": PHASE[e[1]], "median": kl["median"],
                   "threshold": kl["threshold"], "events": len(rows)}
            if e[1] == "act":
                # the forward runs in order and the records keep it (first call first): the first module whose
                # output is off already is where the forward starts to differ (2026-12-16 P5, a wrong RMSNorm formula:
                # GLOBAL fwd -> model.layers.0.input_layernorm)
                first = next((n for n in a[e] if (kl["rel"].get(n) or 0.0) > kl["threshold"]), None)
                if first:
                    res["first_in_order"] = first
            return res
    return {"result": "NONE_ABOVE" if rows else "NO_OVERLAP", "events": len(rows)}


def intermittent(a, a2, r, jump=JUMP, smin=None):
    """One-run spikes: at an event, A (or A2) is far from both other runs while those two agree. A run's weights
    stay off after its first spike, so a spike counts once per step, and only when that run had no odd tensor at the
    step before (free-running: the first; lockstep, reloaded every step: each hit). REF odd is the ordinary
    difference between the configurations, not a spike. Returns [(event, run, name, rel, agree)] in step order."""
    smin = dict(SPIKE_MIN, **(smin or {}))
    odd = {}                                    # (run, step) -> the first odd (event, name, rel, agree)
    for e in events(a, a2, r):
        for n in sorted(set(a[e]) & set(a2[e]) & set(r[e])):
            aa, ar, a2r = rel(a[e][n], a2[e][n]), rel(a[e][n], r[e][n]), rel(a2[e][n], r[e][n])
            if None in (aa, ar, a2r) or not all(finite(v[e][n]) for v in (a, a2, r)):
                continue
            for run, v, agree in (("A", min(aa, ar), a2r), ("A2", min(aa, a2r), ar)):
                if v > max(smin.get(e[1], 0.0), jump * agree) and (run, e[0]) not in odd:
                    odd[(run, e[0])] = (e, n, v, agree)
    spikes = [(odd[k][0], k[0], odd[k][1], odd[k][2], odd[k][3]) for k in sorted(odd, key=lambda k: (k[1], k[0]))
              if (k[0], k[1] - 1) not in odd]
    return spikes


def _phase_fix(res, rows, e, names):
    """Adam normalises the gradient: a backward error under the grad floor can still move the weights past
    theirs. A weight first: the same tensors' gradients at this step, against all gradients -- elevated -> bwd."""
    if e[1] != "param":
        return
    g = next((rw for rw in rows if rw[0] == (e[0], "grad")), None)
    mine = _median([g[2]["rel"][n] for n in names if n in g[2]["rel"]]) if g is not None else 0.0
    if mine > 0:          # a zero background (deterministic, the same kernels): any gradient gap counts
        gr = mine / g[2]["median"] if g[2]["median"] > 0 else float("inf")
        res["grad_ratio"] = gr
        if gr >= GRAD_X:
            res["phase"] = "bwd"


def layers_of(names):
    out = sorted({int(mt.group(1)) for n in names for mt in [LAYER.search("." + n + ".")] if mt})
    return ",".join(map(str, out)) if out else "-"


def calibrate(a, r):
    per = {}
    for e in events(a, r):
        for n in set(a[e]) & set(r[e]):
            v = rel(a[e][n], r[e][n])
            if v is not None and math.isfinite(v):
                per.setdefault(e[1], []).append(v)
    for kind in sorted(per, key=lambda k: ORDER.get(k, 9)):
        v = sorted(per[kind])
        print("TELEMETRY_CALIBRATE kind=%s n=%d median=%.3g p90=%.3g p99=%.3g max=%.3g floor_now=%.3g" % (
            kind, len(v), v[len(v) // 2], v[int(len(v) * 0.9)], v[min(len(v) - 1, int(len(v) * 0.99))], v[-1],
            FLOOR.get(kind, 0.0)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--replicas", nargs="+", metavar="FILE", help="one run's rank files: data sharing, replica agreement")
    p.add_argument("--a")
    p.add_argument("--a2")
    p.add_argument("--ref")
    p.add_argument("--floor", action="append", default=[], metavar="KIND=VALUE", help="override FLOOR[kind]")
    p.add_argument("--x", type=float, default=X)
    p.add_argument("--m", type=float, default=M)
    p.add_argument("--p", type=float, default=P, help="x the peers' median")
    p.add_argument("--persist", type=int, default=PERSIST)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--json")
    p.add_argument("--calibrate", action="store_true", help="the rel(A, REF) distribution of a clean pair")
    p.add_argument("--steps", help="FROM-TO: judge only these steps (a lockstep window)")
    p.add_argument("--lockstep", action="store_true", help="a lockstep wave: LOCKSTEP_FLOOR (one step's numerics)")
    p.add_argument("--same-kernels", action="store_true",
                   help="REF differs from A in script arguments only (diff_wave REF_PLAIN=1): both run the same kernels, so "
                        "no implementation noise -- floors SAME_KERNEL_FLOOR, the A vs A2 noise decides")
    args = p.parse_args(argv)
    if args.replicas:
        for line in replicas(args.replicas):
            print(line)
        return 0
    if not (args.a and args.ref):
        p.error("--a and --ref (or --replicas)")
    a, r = load(args.a), load(args.ref)
    if args.steps:
        lo, _, hi = args.steps.partition("-")
        def keep(ev):
            new = {k: v for k, v in ev.items() if int(lo) <= k[0] <= int(hi or lo)}
            HP[id(new)] = {t: h for t, h in HP.get(id(ev), {}).items() if int(lo) <= t <= int(hi or lo)}
            return new
        a, r = keep(a), keep(r)
    if args.calibrate:
        calibrate(a, r)
        return 0
    a2 = load(args.a2) if args.a2 else None
    if a2 is not None and args.steps:
        a2 = keep(a2)
    fl = dict(LOCKSTEP_FLOOR) if args.lockstep else {}
    gfl = dict(LOCKSTEP_GLOBAL_FLOOR) if args.lockstep else {}
    if args.same_kernels:
        fl, gfl = dict(SAME_KERNEL_FLOOR), dict(SAME_KERNEL_FLOOR)
    fl.update({k: float(v) for k, _, v in (s.partition("=") for s in args.floor)})
    nfl = dict(LOCKSTEP_NORM_FLOOR) if args.lockstep else {}
    res = compare(a, a2, r, fl, args.x, args.m, args.p, args.persist, gfloor=gfl, nfloor=nfl)
    spikes = intermittent(a, a2, r) if a2 is not None else []
    nf, everywhere = nonfinite(a, a2, r)
    if nf and res["result"] == "NO_OVERLAP":                  # every shared tensor is non-finite somewhere
        res = {"result": "NONE_ABOVE", "events": 0}
    for (t, k), run, n, v, ag in spikes[:args.top]:
        print("TELEMETRY_SPIKE run=%s step=%d phase=%s kind=%s tensor=%s rel=%.3g agree=%.3g" % (run, t, PHASE[k], k, n, v, ag))
    if spikes and (res["result"] in ("NONE_ABOVE", "NO_OVERLAP") or spikes[0][0][0] <= res.get("step", 1 << 30)):
        (t, k), run, n, v, ag = spikes[0]
        res = {"result": "INTERMITTENT", "run": run, "step": t, "kind": k, "phase": PHASE[k], "tensor": n, "rel": v,
               "agree": ag, "spikes": len(spikes), "masked": res}
        line = "INTERMITTENT run=%s step=%d phase=%s kind=%s tensor=%s rel=%.3g agree=%.3g x%.0f spikes=%d" % (
            run, t, PHASE[k], k, n, v, ag, v / max(ag, 1e-30), len(spikes))
    elif res["result"] == "FIRST":
        top = sorted(res["flagged"].items(), key=lambda kv: -kv[1][0])
        for n, (sc, v, thr) in top[:args.top]:
            print("TELEMETRY_TOP name=%s score=%.3g rel=%.3g threshold=%.3g" % (n, sc, v, thr))
        line = "FIRST step=%d phase=%s kind=%s tensors=%d layers=%s top=%s score=%.3g" % (
            res["step"], res["phase"], res["kind"], len(top), layers_of(res["flagged"]), top[0][0], top[0][1][0])
        if "grad_ratio" in res:
            line += " grad_ratio=%.3g" % res["grad_ratio"]
        res["layers"] = layers_of(res["flagged"])
        res["flagged"] = {n: list(v) for n, v in res["flagged"].items()}
    elif res["result"] == "CLASS":
        line = "CLASS step=%d phase=%s kind=%s group=%s tensors=%d group_median=%.3g median=%.3g" % (
            res["step"], res["phase"], res["kind"], res["group"], res["tensors"], res["group_median"], res["median"])
        if "grad_ratio" in res:
            line += " grad_ratio=%.3g" % res["grad_ratio"]
    elif res["result"] == "GLOBAL":
        line = "GLOBAL step=%d phase=%s kind=%s median=%.3g threshold=%.3g" % (
            res["step"], res["phase"], res["kind"], res["median"], res["threshold"])
        if res.get("first_in_order"):
            line += " first=%s" % res["first_in_order"]
    else:
        line = "%s events=%d" % (res["result"], res["events"])
    if nf:
        (t, k), n, runs, names = nf
        info = {"step": t, "kind": k, "phase": PHASE[k], "tensor": n, "runs": runs, "tensors": len(names)}
        if res["result"] == "NONE_ABOVE" or (t, ORDER[k]) <= (res["step"], ORDER[res["kind"]]):
            res = dict(info, result="NONFINITE", masked=res)
            line = "NONFINITE step=%d phase=%s kind=%s tensor=%s runs=%s tensors=%d layers=%s" % (
                t, PHASE[k], k, n, ",".join(runs), len(names), layers_of(names))
        else:
            res["nonfinite"] = info
            line += " nonfinite_step=%d" % t
    if everywhere:
        line += " nonfinite_all=%d" % everywhere
    hd = hparam_diff(a, a2, r)
    if hd:
        t, d = hd
        res["hparam"] = {"step": t, "diff": {k: list(v) for k, v in d.items()}}
        print("TELEMETRY_HPARAM step=%d %s  (the optimizer's settings differ between the arms: a schedule or a config, "
              "not a kernel)" % (t, " ".join("%s:A=%s,REF=%s" % (k, v[0], v[1]) for k, v in sorted(d.items())[:6])))
        line += " hparam_step=%d" % t
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    print("TELEMETRY_RESULT=" + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
