"""The collective check's DDP comm hook on a subgroup (CPU, gloo, 4 ranks; torch needed, no GPU).

    python3 tests/converge/test_collcheck_ddp.py

DDP(model, process_group=<ranks {0,1} or {2,3}>) as a TP/PP run builds it: with ND_DIFF_COLLCHECK=1 each rank's
gradient is still the mean over its own group (not over WORLD), the record names that group, and a run's own
register_comm_hook still registers and runs (DDP takes one hook). Last line: COLLCHECK_DDP_UNIT=PASS|FAIL|SKIP.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "diff_tap"))
try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
except ImportError:
    print("COLLCHECK_DDP_UNIT=SKIP (no torch)")
    sys.exit(0)

W = 4


def grads(model, rank):
    torch.manual_seed(100 + rank)                 # a different batch per rank
    model(torch.randn(8, 6)).pow(2).sum().backward()
    return model.module.weight.grad.clone()


def local_grad(rank):
    torch.manual_seed(0)
    m = torch.nn.Linear(6, 3, bias=False)
    torch.manual_seed(100 + rank)
    m(torch.randn(8, 6)).pow(2).sum().backward()
    return m.weight.grad


def worker(rank, out, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), ND_DIFF_OUT=out,
                      ND_DIFF_COLLCHECK="1", ND_DIFF_LOCKSTEP_FROM="1", ND_DIFF_LOCKSTEP_STEPS="1")
    import nd_collcheck
    import nd_lockstep
    nd_collcheck.install(torch)
    dist.init_process_group("gloo", rank=rank, world_size=W)
    groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    pg = groups[rank // 2]
    from torch.nn.parallel import DistributedDataParallel as DDP
    res = {}
    torch.manual_seed(0)
    nd_lockstep.set_step(1)
    g = grads(DDP(torch.nn.Linear(6, 3, bias=False), process_group=pg), rank)
    want = (local_grad(rank - rank % 2) + local_grad(rank - rank % 2 + 1)) / 2
    res["group_mean"] = bool(torch.allclose(g, want, atol=1e-5))
    nd_lockstep.set_step(5)                        # outside the window

    called = []

    def own(state, bucket):
        called.append(1)
        t = bucket.buffer().div_(dist.get_world_size(state))
        return dist.all_reduce(t, group=state, async_op=True).get_future().then(lambda f: f.value()[0])
    torch.manual_seed(0)
    m = DDP(torch.nn.Linear(6, 3, bias=False), process_group=pg)
    try:
        m.register_comm_hook(pg, own)
        g = grads(m, rank)
        res["own_hook"] = bool(called) and bool(torch.allclose(g, want, atol=1e-5))
    except Exception as e:                        # noqa: BLE001
        res["own_hook"] = repr(e)
    torch.manual_seed(0)
    m = DDP(torch.nn.Linear(6, 3, bias=False), process_group=pg)
    m._register_builtin_comm_hook(dist.BuiltinCommHookType.ALLREDUCE)
    res["builtin_hook"] = bool(torch.allclose(grads(m, rank), want, atol=1e-5))
    dist.barrier()
    dist.destroy_process_group()
    with open(os.path.join(out, "res.%d.json" % rank), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    out = tempfile.mkdtemp(prefix="collcheck-ddp-")
    port = 29500 + os.getpid() % 2000
    mp.spawn(worker, args=(out, port), nprocs=W, join=True)
    fails = []
    for r in range(W):
        res = json.load(open(os.path.join(out, "res.%d.json" % r)))
        for k, v in res.items():
            if v is not True:
                fails.append("rank%d %s: %s" % (r, k, v))
        f = os.path.join(out, "collcheck.jsonl" if r == 0 else "collcheck.r%d.jsonl" % r)
        recs = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
        ddp = [x for x in recs if x.get("via") == "ddp"]
        if not ddp or any(x["group"] != [r - r % 2, r - r % 2 + 1] or x["step"] != 1 for x in ddp):
            fails.append("rank%d records: %s" % (r, ddp))
    for f in fails:
        print("FAIL", f)
    print("COLLCHECK_DDP_UNIT=%s" % ("FAIL %d" % len(fails) if fails else "PASS"))
    sys.exit(1 if fails else 0)
