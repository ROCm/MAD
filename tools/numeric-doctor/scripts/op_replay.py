#!/usr/bin/env python3
"""Replay an op capsule (scripts/diff_tap/nd_opcheck.py: one GEMM-family call the op check found wrong OUTSIDE every
module) without the model. Run through scripts/modcheck_replay.py, which dispatches here when the capsule is an op
capsule -- every consumer of a module capsule (the solution sweep, the patch sweep, the fix job, the package) takes
an op capsule unchanged:

    python3 scripts/modcheck_replay.py <opcheck_<op>_<i>.pt> [--iters 20] [--contend none|side-stream|process]
                                       [--floor F] [--no-poison]

The call is rebuilt as it ran: every tensor argument with its shape, strides and storage offset (a transposed
operand stays transposed: the GEMM key and the solution follow the layout), the out= tensor in its own layout, the
run's matmul precision settings (TF32, reduced-precision reductions). Each iteration runs the call once and judges
it the way the op check did in the run -- the output's rows (a sample of them for a huge output: first / last 8 and
64 spread rows, the wrong region's start refined to the exact row) recomputed in float64 (nd_opcheck._check):
an iteration is bad when rel is above the floor (bf16 0.02, fp16 0.005, fp32 1e-4, 0.005 with TF32) or NaN, or
more than 1e-4 of its elements are off. An out= tensor is filled with NaN before every call (--no-poison: not):
elements the kernel never writes are wrong in every iteration, whatever the buffer held.

Output, as modcheck_replay.py's (so the sweeps and the fix job read it unchanged):
  MODCHECK_REPLAY result=out rel=<median> min=<..> max=<..> bad=<k>/<N> identical=<n>/<N> capture=<rel in the run>
                  ... worst_idx=<first wrong row,col of the worst iteration>
  OP_REPLAY worst rows_off=<k>/<rows> frac_off=<..> first_bad=row<r>,col<c>@<B>B near=2^<k>|-
  MODCHECK_REPLAY_ITER i=<n> out=<rel>                (one per bad iteration)
  MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> bad=<k>/<N> worst=<rel> result=out floor=<..> module=op:<op> contend=<c> ...
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# switches with no meaning for one op call (the op is below autocast; no SDPA, no TransformerEngine in it)
OP_NOT_APPLICABLE = ("ND_DIFF_AUTOCAST", "ND_DIFF_SDPA", "ND_DIFF_TE_FP8")


def _opcheck():
    for d in (HERE, os.path.join(HERE, "diff_tap")):
        if os.path.isfile(os.path.join(d, "nd_opcheck.py")) and d not in sys.path:
            sys.path.insert(0, d)
    import nd_opcheck
    return nd_opcheck


def is_op_capsule(rec):
    return isinstance(rec, dict) and rec.get("kind") == "op"


def _tensor(torch, d, dev, data=True):
    """A tensor in the call's layout (shape, strides, storage offset) on dev; its values from the capsule."""
    dt = getattr(torch, d["dtype"])
    need = d["offset"] + 1 + sum((s - 1) * st for s, st in zip(d["shape"], d["stride"]) if s > 0)
    if any(s == 0 for s in d["shape"]):
        need = d["offset"] + 1
    buf = torch.empty(need, dtype=dt, device=dev)
    t = buf.as_strided(d["shape"], d["stride"], d["offset"])
    if data:
        t.copy_(d["data"].to(dev))
    return t


def _func(torch, op):
    """'aten.mm.out' -> torch.ops.aten.mm.out."""
    parts = op.split(".")
    f = getattr(torch.ops, parts[0])
    for p in parts[1:]:
        f = getattr(f, p)
    return f


def apply_matmul(torch, rec, tf32_off=False):
    m = rec.get("matmul") or {}
    mm = torch.backends.cuda.matmul
    if "allow_tf32" in m:
        mm.allow_tf32 = bool(m["allow_tf32"]) and not tf32_off
    if tf32_off:
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    elif m.get("fp32_precision"):
        torch.set_float32_matmul_precision(m["fp32_precision"])
    for k, attr in (("fp16_reduced", "allow_fp16_reduced_precision_reduction"),
                    ("bf16_reduced", "allow_bf16_reduced_precision_reduction")):
        if k in m and hasattr(mm, attr):
            try:
                setattr(mm, attr, bool(m[k]))
            except Exception:                                          # noqa: BLE001
                pass


def prepare(torch, rec, dev):
    """-> {func, args, kwargs, out, ref_args, orig}: the call on dev, once (not per iteration)."""
    func = _func(torch, rec["op"])
    dec = lambda x: _tensor(torch, x, dev) if isinstance(x, dict) and x.get("__tensor__") else x  # noqa: E731
    args = [dec(x) for x in rec["args"]]
    kwargs, out = {}, None
    for k, v in rec["kwargs"].items():
        if k == "out" and isinstance(v, dict) and v.get("__out__"):
            out = _tensor(torch, v, dev, data=False)
            kwargs[k] = out
        else:
            kwargs[k] = dec(v)
    ref_args, orig = list(args), None
    al = rec.get("out_alias")
    if out is not None and al is not None:
        # an in-place call (out aliases argument al): the reference reads the argument as it was before the call
        orig = args[al].clone()
        out.copy_(orig)
        args[al] = out
        ref_args[al] = orig
    return {"func": func, "args": args, "kwargs": kwargs, "out": out, "ref_args": ref_args, "orig": orig}


def run(torch, rec, dev, prep=None, poison=True):
    """One call -> {"out": its output} (the modcheck_replay.run interface)."""
    p = prep or prepare(torch, rec, dev)
    with torch.no_grad():
        if p["out"] is not None:
            if p["orig"] is not None:
                p["out"].copy_(p["orig"])
            elif poison and p["out"].is_floating_point():
                p["out"].fill_(float("nan"))
        r = p["func"](*p["args"], **p["kwargs"])
    o = p["out"] if p["out"] is not None else (r[0] if isinstance(r, (tuple, list)) else r)
    return {"out": o}


def checksum(torch, o):
    """Two integers over the output's bits (bit identity across iterations without keeping a copy)."""
    it = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[o.element_size()]
    flat = o.reshape(-1).view(it)
    s1 = s2 = 0
    step = 1 << 26
    for i in range(0, flat.numel(), step):
        c = flat[i:i + step].to(torch.int64)
        s1 += int(c.sum())
        s2 += int((c * c).sum())
    return s1, s2


def replay(torch, rec, a, dev, applied, na):
    """modcheck_replay.main's loop for an op capsule (a: its parsed arguments)."""
    import modcheck_replay as mr
    oc = _opcheck()
    name = rec["name"]
    na = list(na) + ["%s=%s" % (k, v) for k, v in sorted(applied.items()) if k in OP_NOT_APPLICABLE]
    applied = {k: v for k, v in applied.items() if k not in OP_NOT_APPLICABLE}
    for s in na:
        print("MODCHECK_REPLAY_SWITCH=NOT_APPLICABLE %s (no meaning for one op call: a CLEAN replay with it says "
              "nothing about the switch)" % s)
    apply_matmul(torch, rec, tf32_off="ND_DIFF_TF32" in applied)
    if "ND_DIFF_DETERMINISTIC" in applied:
        torch.use_deterministic_algorithms(True, warn_only=True)
    tf32 = bool((rec.get("matmul") or {}).get("allow_tf32")) and "ND_DIFF_TF32" not in applied
    floor = a.floor if a.floor is not None else oc.floor_of(rec["dtype"], tf32)
    poison = not getattr(a, "no_poison", False)
    prep = prepare(torch, rec, dev)
    print("MODCHECK_REPLAY module=%s iters=%d device=%s autocast=%s floor=%.4g contend=%s op_capsule=1 poison=%d%s" % (
        rec["module_name"], a.iters, dev, rec["dtype"].replace("torch.", ""), floor, a.contend,
        int(poison and prep["out"] is not None), " contend_with=%r" % a.contend_with if a.contend_with else ""))
    run(torch, rec, dev, prep, poison)          # warm-up: kernel selection, workspace -- not judged
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    rels, iters, sums = [], [], []
    with mr.Contention(torch, a.contend, dev, a.contend_with, a.contend_warmup) as c:
        t0 = time.time()
        for _ in range(a.iters):
            o = run(torch, rec, dev, prep, poison)["out"]
            r = oc._check(torch, name, prep["ref_args"], prep["kwargs"], o)
            rels.append(r["rel"])
            iters.append(r)
            sums.append(checksum(torch, o))
            del o
        dt = time.time() - t0
        label = c.label()
    if not iters:
        print("MODCHECK_REPLAY_RESULT=ERROR bad=0/0 worst=nan result=- (no iteration) module=%s" % rec["module_name"])
        return 1
    flags = [oc.wrong(dict(r, dtype=rec["dtype"]), floor) for r in iters]
    k_bad = sum(flags)
    srt = sorted(x for x in rels if x == x) or [float("nan")]
    hi = max(rels, key=lambda x: float("inf") if x != x else x)
    wi = max(range(len(iters)), key=lambda i: (flags[i], iters[i]["frac_off"],
                                               float("inf") if rels[i] != rels[i] else rels[i]))
    w = iters[wi]
    ident = sum(1 for s in sums if s == sums[0])
    cap = (rec.get("verdict") or {}).get("rel", float("nan"))
    print("MODCHECK_REPLAY result=out rel=%.4g min=%.4g max=%.4g bad=%d/%d identical=%d/%d capture=%.4g "
          "consistency=nan maxabs=%.4g bad_elems=%d worst_idx=%s" % (
              srt[len(srt) // 2], srt[0], hi, k_bad, len(iters), ident, len(iters), cap, w["max_abs"],
              int(round(w["frac_off"] * w["numel"])) if not w.get("sampled") else -1,
              "%d,%d" % tuple(w["first_bad"]) if w.get("first_bad") else "-"))
    print("OP_REPLAY worst rows_off=%d/%d%s frac_off=%.3g rel=%.4g%s" % (
        w["rows_off"], w["rows"], " (sampled of %d)" % w["rows_total"] if w.get("sampled") else "", w["frac_off"],
        w["rel"], " first_bad=row%d,col%d@%dB near=%s" % (
            w["first_bad"][0], w["first_bad"][1], w["first_bad_bytes"],
            "2^%d" % w["first_bad_near_pow2"] if w.get("first_bad_near_pow2") else "-") if w.get("first_bad") else ""))
    for i, f in enumerate(flags):
        if f:
            print("MODCHECK_REPLAY_ITER i=%d out=%.4g" % (i, rels[i]))
    verdict = "WRONG" if k_bad else "CLEAN"
    if not k_bad and label.endswith("-failed"):
        verdict = "ERROR"
        print("MODCHECK_REPLAY the requested contention never loaded the device: a CLEAN here is a solo replay")
    sw = ",".join("%s=%s" % kv for kv in sorted(applied.items()))
    print("MODCHECK_REPLAY_RESULT=%s bad=%d/%d worst=%.4g result=out floor=%.4g ref_rel=- module=%s contend=%s "
          "switch=%s time=%.1fs" % (verdict, k_bad, len(iters), hi, floor, rec["module_name"], label,
                                    "not-applicable" if na and not applied else (sw or "-"), dt))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    import modcheck_replay
    sys.exit(modcheck_replay.main())
