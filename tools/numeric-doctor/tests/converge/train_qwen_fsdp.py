"""Test only (tests/converge W2): fine-tune the real Qwen2.5-0.5B with FSDP2 on several ranks -- the distributed
training run of the convergence tests.

    torchrun --nproc_per_node=8 tests/converge/train_qwen_fsdp.py --model <dir> --seed <i> [--steps 200] [--batch 4]

fully_shard on every decoder layer and the root; fp32 weights, bf16 autocast; AdamW; clip_grad_norm_ 1.0; each rank
its own slice of the data (the Python standard library's source, as in train_qwen.py). Rank 0 prints
`step: N  loss: x  grad_norm: y` (the loss averaged over ranks).

Planted faults (each off in the reference: the flag at its simple value, or NCCL_PROTO=Simple):
  --data-shard bug          (D1) every rank reads rank 0's slice -- duplicated data across data-parallel ranks
  ND_PLANT=rs_bias          (D2) on rank ND_PLANT_RANK (3) the gradient reduce-scatter's output gets +ND_PLANT_DELTA
                            (0.05) x its rms on a fixed sign pattern -- a transport fault below torch.distributed's
                            Python API (ProcessGroup.reduce_scatter_single, else _reduce_scatter_base); off when
                            NCCL_PROTO=Simple
  --grad-sync fast          (D3) the tied embedding / output weight's gradient x world size on every rank -- one
                            identical wrong gradient on all replicas (a sum where a mean is due, as an overlapped
                            reduce drained in the wrong order)
"""
import argparse
import glob
import os
import random
import sys
import sysconfig
import time

import torch
import torch.distributed as dist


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


def plant_rs_bias(rank):
    if os.environ.get("ND_PLANT") != "rs_bias" or os.environ.get("NCCL_PROTO", "") == "Simple":
        return
    bad = int(os.environ.get("ND_PLANT_RANK", "3"))
    delta = float(os.environ.get("ND_PLANT_DELTA", "0.05"))
    PG = dist.ProcessGroup
    meth = "reduce_scatter_single" if hasattr(PG, "reduce_scatter_single") else "_reduce_scatter_base"
    orig = getattr(PG, meth)
    sign = {}

    def faulty(self, output, input, opts=None):
        w = orig(self, output, input, opts) if opts is not None else orig(self, output, input)
        if rank == bad:
            if w is not None:
                w.wait()
            else:
                torch.cuda.synchronize()       # the backend returned no work: it synchronised itself
            s = sign.get(output.numel())
            if s is None:
                g = torch.Generator().manual_seed(77 + output.numel())
                s = sign[output.numel()] = (torch.randint(0, 2, output.shape, generator=g) * 2 - 1).to(output.device, output.dtype)
            with torch.no_grad():
                output.add_(delta * output.float().pow(2).mean().sqrt().to(output.dtype) * s)
        return w
    setattr(PG, meth, faulty)
    if rank == 0:
        print("[plant] rs_bias on rank %d, delta %g x rms" % (bad, delta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--data-shard", choices=("simple", "bug"), default="simple")
    p.add_argument("--grad-sync", choices=("simple", "fast"), default="simple")
    a = p.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from torch.distributed.fsdp import fully_shard
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model)  # nosec B615 # the test's --model: a local copy or a name
    model = AutoModelForCausalLM.from_pretrained(  # nosec B615 # as the tokenizer
        a.model, torch_dtype=torch.float32).cuda().train()
    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)
    plant_rs_bias(rank)
    if a.grad_sync == "fast":
        w = model.get_input_embeddings().weight
        w.register_post_accumulate_grad_hook(lambda par: par.grad.mul_(world))
        if rank == 0:
            print("grad-sync fast: the embedding / output weight's gradient x%d" % world, flush=True)
    chunks = corpus(tok, a.seq)
    order = list(range(len(chunks)))
    random.Random(a.seed).shuffle(order)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    src = 0 if a.data_shard == "bug" else rank
    if rank == 0:
        print("train: %d ranks, %d chunks, seed %d, %d steps, data-shard %s" % (world, len(chunks), a.seed, a.steps,
                                                                               a.data_shard), flush=True)
    t0 = time.time()
    for step in range(a.steps):
        base = (step * world + src) * a.batch
        x = torch.tensor([chunks[order[(base + j) % len(order)]] for j in range(a.batch)], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        lv = loss.detach().clone()
        dist.all_reduce(lv, op=dist.ReduceOp.AVG)
        gv = gn.full_tensor() if hasattr(gn, "full_tensor") else gn
        if rank == 0:
            print("step: %d  loss: %.5f  grad_norm: %.5f" % (step, lv.item(), gv.item()), flush=True)
    if rank == 0:
        print("RESULT steps=%d seconds=%.0f" % (a.steps, time.time() - t0), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
