#!/usr/bin/env python3
"""debug-numeric step 8: an Inductor override (inductor_override/sitecustomize.py) checked on the reproducer --
the capsule's recorded Inductor kernel recompiled with the override applied to its source, against the stock
kernel, on the recorded operands.

    python3 inductor_fix_values.py <capsule.pt> [--override '<method>:<old>=<new>' ...] [--iters 100]

The override spec is NAN_FIX_INDUCTOR_OVERRIDES's (default: that variable), so the value the model A/B uses is
the value checked here.  inductor_override rewrites what one TritonOverrides method emits at codegen time; a
capsule holds the kernel's generated source, so here every <old> in the source becomes <new> (the method name
only labels the arm).  An override whose <old> is not in the source stops the check (FAIL, not a clean pass):
the arm would run the stock kernel.  2026-12-06: with no tool for this, a blind run wrote its own values.py.

Arms, in one process (each source compiles to its own kernel): stock, one per override, all overrides
together (when more than one), stock_again.  Each launches --iters times on the recorded operands, its written
buffers reset to their recorded values before every launch, and is compared with the kernel's fp64 twin
(inductor_ref.py) on the same operands:

    INDUCTOR_FIX_ARM arm=<name> replaced=<n> nonfinite_runs=<k>/<iters> nonfinite_elems=<n> \
        max_abs_err_vs_fp64=<e> us_per_launch=<t>
    INDUCTOR_FIX_RESULT=OK|FAIL|NO_REPRO  (OK: stock and stock_again non-finite, every fix arm 0/<iters>)

Only an `inductor.<kernel>.s<hash>` op capsule (a 5N kernel capsule: replay_inductor_kernel.py --override).
Run it in the model's image: `nd run --gpus 0 -- 'python3 $ND_REPO/scripts/inductor_fix_values.py <pt>'`.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402


def parse(spec):
    """'<method>:<old>=<new>,...' -> [(method, old, new)] -- inductor_override's format.  An item starts at a
    comma followed by `<method>:`; a comma inside a replacement stays (`tl.where(x, y` crashed it, 2026-12-07-3)."""
    import re
    out = []
    for item in filter(None, (x.strip() for x in re.split(r",(?=\s*[A-Za-z_]\w*:)", spec))):
        name, sub = item.split(":", 1)
        old, new = sub.split("=", 1)
        out.append((name, old, new))
    return out


def build(desc, src):
    from torch._inductor.async_compile import AsyncCompile
    k = AsyncCompile().triton(desc["kernel"], src, device_str="cuda")
    return k.result() if hasattr(k, "result") else k


def arm(name, k, args, desc, ref, iters, replaced):
    from torch._C import _cuda_getCurrentRawStream
    stream = _cuda_getCurrentRawStream(torch.cuda.current_device())
    run = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
    written = desc["written"]
    k.run(*run, stream=stream)                          # warm-up, untimed: the first launch loads the kernel
    hits = 0
    dt = 0.0
    for _ in range(iters):
        for i in written:
            run[i].copy_(args[i])
        torch.cuda.synchronize()
        t = time.time()
        k.run(*run, stream=stream)
        torch.cuda.synchronize()
        dt += time.time() - t
        hits += any(not bool(torch.isfinite(run[i]).all()) for i in written)
    bad, err = 0, 0.0
    for i, r in zip(written, ref):
        o = run[i].double().cpu()
        fin = torch.isfinite(o)
        bad += int((~fin).sum())
        if r is not None and fin.any():
            err = max(err, (o[fin] - r[fin]).abs().max().item())
    print("INDUCTOR_FIX_ARM arm=%s replaced=%s nonfinite_runs=%d/%d nonfinite_elems=%d max_abs_err_vs_fp64=%.3g "
          "us_per_launch=%.1f" % (name, replaced, hits, iters, bad, err if ref[0] is not None else float("nan"),
                                  dt / iters * 1e6), flush=True)
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("capsule")
    ap.add_argument("--override", action="append",
                    help="'<method>:<old>=<new>' (repeatable; default $NAN_FIX_INDUCTOR_OVERRIDES)")
    ap.add_argument("--iters", type=int, default=100)
    a = ap.parse_args()
    ovs = parse(",".join(a.override)) if a.override else parse(os.environ.get("NAN_FIX_INDUCTOR_OVERRIDES", ""))
    if not ovs:
        sys.exit("no override: --override '<method>:<old>=<new>' or NAN_FIX_INDUCTOR_OVERRIDES")

    from capsule_operands import load
    import op_nan_capture as onc
    c = load(a.capsule, device="cuda")
    if not c.op.startswith("inductor."):
        sys.exit("not an inductor.* op capsule: %s (a kernel capsule: replay_inductor_kernel.py --override)" % c.op)
    desc = onc._TRITON_DESCS[c.op]
    args = list(c.args)
    try:
        import inductor_ref
        ref = list(inductor_ref.reference(desc, [x.clone() if isinstance(x, torch.Tensor) else x for x in args]))
    except Exception as e:                              # noqa: BLE001 - the counts stand without it
        print("fp64 reference unavailable: %s" % e, flush=True)
        ref = [None] * len(desc["written"])

    arms = [("stock", desc["src"], 0)]
    for name, old, new in ovs:
        n = desc["src"].count(old)
        if n == 0:
            print("INDUCTOR_FIX_ARM arm=%s replaced=0 -- %r not in the kernel source" % (name, old), flush=True)
            print("INDUCTOR_FIX_RESULT=FAIL")
            return 1
        arms.append((name, desc["src"].replace(old, new), n))
    if len(ovs) > 1:
        src, n = desc["src"], 0
        for _, old, new in ovs:
            n += src.count(old)
            src = src.replace(old, new)
        arms.append(("all", src, n))
    arms.append(("stock_again", desc["src"], 0))

    hits = {name: arm(name, build(desc, src), args, desc, ref, a.iters, n) for name, src, n in arms}
    if not (hits["stock"] and hits["stock_again"]):
        verdict = "NO_REPRO"
    else:
        verdict = "OK" if all(h == 0 for n, h in hits.items() if n not in ("stock", "stock_again")) else "FAIL"
    print("INDUCTOR_FIX_RESULT=%s" % verdict)
    return 0 if verdict == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
