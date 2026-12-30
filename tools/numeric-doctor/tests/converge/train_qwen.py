"""Test only (tests/converge F / P1): fine-tune a REAL Qwen2.5-0.5B on fixed text, one GPU, with a seed -- the
training run of the convergence tests. Random weights would hide a mild bug (flat outputs, 2026-11-24).

    python3 tests/converge/train_qwen.py --model <checkpoint dir> --seed <i> [--steps 300] [--batch 8] [--seq 512]

Data: the Python standard library's source files in the container (real text, no download), cut into --seq token
chunks; the seed sets the chunk order (and nothing else: the weights start from the checkpoint). AdamW, bf16
autocast over fp32 weights, clip_grad_norm_ 1.0. Prints a torchtitan-style line per step
(`step: N  loss: x  grad_norm: y`), so diff_wave reads it from the tap or the log (CURVES=log).

P3 / P4 / P5 (non-kernel causes): ND_PLANT=foreach_adam, --lr-sched fast, --norm-impl fast (docstrings of
plant_foreach_adam / the --lr-sched help / norm_fast); the reference is the same command with the flag at simple.

The plant (P1, a convergence bug with no NaN): ND_PLANT=wgrad_bias adds a fixed-sign bias of ND_PLANT_DELTA x
mean|g| to the weight gradients of every Linear in decoder layers ND_PLANT_LAYER (comma list, default 12) -- a kernel that is a little wrong
the same way on every call, which Adam turns into a steady drift of those weights. It stands for a hipBLASLt
bug: active only while hipBLASLt is the BLAS (`TORCH_BLAS_PREFER_HIPBLASLT` not 0), so the diff wave's `blas`
switch (and the reference) removes it. Prints `[plant] ...` once.

ND_PLANT=mm_bias (P2, a GEMM wrong for one shape): every aten mm / addmm whose output is ND_PLANT_SHAPE (default
896x4864: down_proj's weight gradient -- in every layer) returns out + ND_PLANT_DELTA (0.1) x rms(out) x a fixed
sign pattern: a kernel off by a few % of its output's scale, the same way on every call, below the capture's
per-call floor (bf16 3e-2 of max|ref|). Not in float64 (another kernel: the module check's recompute). A
TorchDispatchMode over the whole run; hipBLASLt only, as above.
"""
import argparse
import glob
import os
import random
import sys
import sysconfig
import time


def corpus(tok, seq, limit_chunks=20000):
    files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "**", "*.py"), recursive=True))
    ids = []
    for f in files:
        try:
            with open(f, errors="replace") as fh:
                ids.extend(tok(fh.read(), add_special_tokens=False)["input_ids"])
        except Exception:                                     # noqa: BLE001
            continue
        if len(ids) >= seq * limit_chunks:
            break
    return [ids[i:i + seq] for i in range(0, len(ids) - seq, seq)]


def plant_mm(torch):
    from torch.utils._python_dispatch import TorchDispatchMode
    shape = tuple(int(x) for x in os.environ.get("ND_PLANT_SHAPE", "896x4864").split("x"))
    delta = float(os.environ.get("ND_PLANT_DELTA", "0.1"))
    ops = {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}
    sign = {}
    hits = [0]

    class Bias(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func in ops and tuple(out.shape) == shape and out.dtype != torch.float64:   # a low-precision kernel
                s = sign.get(out.device)
                if s is None:
                    g = torch.Generator().manual_seed(4321)
                    s = sign[out.device] = (torch.randint(0, 2, shape, generator=g) * 2 - 1).to(out.device)
                with torch.no_grad():
                    out = out + (delta * out.float().pow(2).mean().sqrt() * s).to(out.dtype)
                hits[0] += 1
                if hits[0] == 1:
                    print("[plant] mm_bias hit %s %s" % (func, shape), flush=True)
            return out
    m = Bias()
    m.__enter__()
    print("[plant] mm_bias on: GEMM outputs %s, delta %g x rms" % ("x".join(map(str, shape)), delta), flush=True)
    return hits


def plant_foreach_adam(torch, scale=1.3):
    """P3, an optimizer kernel: torch's foreach Adam(W) path applies `scale` x the update (the for-loop path, and so
    the diff wave's `optimizer` switch, is untouched)."""
    import torch.optim.adam as adam
    orig = adam._multi_tensor_adam

    hit = [0]

    def faulty(params, *a, **kw):
        hit[0] += 1
        if hit[0] == 1:
            print("[plant] foreach_adam: hit (%d tensors)" % len(params), flush=True)
        before = [p.detach().clone() for p in params]
        orig(params, *a, **kw)
        with torch.no_grad():
            for p, b in zip(params, before):
                p.add_((scale - 1.0) * (p - b))
    adam._multi_tensor_adam = faulty
    print("[plant] foreach_adam: the foreach AdamW update x%g" % scale, flush=True)


def norm_fast(model, torch):
    """--norm-impl fast (P5, a model formula bug): RMSNorm as x * rsqrt(mean x^2 + eps) * (1 + w) -- the Gemma
    convention on a model trained with w (wrong in float64 too: no kernel is at fault)."""
    n = 0
    for mod in model.modules():
        if type(mod).__name__.endswith("RMSNorm"):
            def fwd(x, _m=mod):
                v = x.float().pow(2).mean(-1, keepdim=True)
                y = x.float() * torch.rsqrt(v + _m.variance_epsilon)
                return ((1.0 + _m.weight.float()) * y).to(x.dtype)
            mod.forward = fwd
            n += 1
    print("norm-impl fast: %d RMSNorm modules" % n, flush=True)


def plant(model, torch):
    if os.environ.get("ND_PLANT") == "foreach_adam":
        plant_foreach_adam(torch)
        return
    if os.environ.get("ND_PLANT") == "mm_bias":
        if os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") == "0":
            print("[plant] mm_bias off: hipBLASLt not the BLAS", flush=True)
        else:
            plant_mm(torch)
        return
    if os.environ.get("ND_PLANT") != "wgrad_bias":
        return
    if os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") == "0":
        print("[plant] wgrad_bias off: hipBLASLt not the BLAS", flush=True)
        return
    layers = [int(x) for x in os.environ.get("ND_PLANT_LAYER", "12").split(",")]
    delta = float(os.environ.get("ND_PLANT_DELTA", "0.5"))
    gen = torch.Generator().manual_seed(1234)            # the same signs in every run: a systematic error
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and any((".layers.%d." % k) in name for k in layers):
            sign = (torch.randint(0, 2, mod.weight.shape, generator=gen) * 2 - 1).to(mod.weight.device,
                                                                                     mod.weight.dtype)
            mod.weight.register_hook(lambda g, s=sign: g + delta * g.abs().mean() * s)
            n += 1
    print("[plant] wgrad_bias on %d Linear weights of layers %s, delta %g x mean|g|" % (n, layers, delta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--lr-sched", choices=("simple", "fast"), default="simple",
                   help="fast (P4, a schedule bug): the warmup factor is never capped at 1")
    p.add_argument("--norm-impl", choices=("simple", "fast"), default="simple")
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)                                  # same everywhere; the seed only orders the data
    tok = AutoTokenizer.from_pretrained(a.model)  # nosec B615 # the test's --model: a local copy or a name
    model = AutoModelForCausalLM.from_pretrained(  # nosec B615 # as the tokenizer
        a.model, torch_dtype=torch.float32).cuda().train()
    plant(model, torch)
    if a.norm_impl == "fast":
        norm_fast(model, torch)
    chunks = corpus(tok, a.seq)
    order = list(range(len(chunks)))
    random.Random(a.seed).shuffle(order)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    if a.lr_sched == "fast":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / a.warmup)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    print("train: %d chunks of %d tokens, seed %d, %d steps" % (len(chunks), a.seq, a.seed, a.steps), flush=True)
    t0 = time.time()
    for step in range(a.steps):
        idx = [order[(step * a.batch + j) % len(order)] for j in range(a.batch)]
        x = torch.tensor([chunks[i] for i in idx], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        print("step: %d  loss: %.5f  grad_norm: %.5f" % (step, loss.item(), gn.item()), flush=True)
    print("RESULT steps=%d seconds=%.0f" % (a.steps, time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
