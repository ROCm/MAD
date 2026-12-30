"""The diff tap's training telemetry and lockstep on a Megatron-LM-shaped training step, without Megatron: a stand-in
`megatron.core.optimizer.optimizer` (written to a temp dir) with the parts the tap relies on -- a ChainedOptimizer of
two DistributedOptimizer-like optimizers whose inner torch optimizers step fp32 main-parameter shards no module owns,
grads accumulated over micro-batches into `param.main_grad` by a DDP-like wrapper (param.grad left None), the main
grads clipped before the inner step, the main params copied back into the model's parameters after it. Plus a plain
model with a dead weakref.proxy in the gc heap (nd_train_tap's module discovery must not die on it).

    nd run -- 'python3 $ND_REPO/tests/converge/test_megatron_tap.py'     (any image with torch; CPU is enough)

Last line: MEGATRON_TAP_TEST=PASS|FAIL <n checks> <n failed>.
"""
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "..", "scripts")

FAKE = r'''
import torch


class MegatronOptimizer:
    def __init__(self, optimizer, model_chunks):
        self.optimizer, self.model_chunks = optimizer, model_chunks

    def prepare_grads(self):
        raise NotImplementedError


class MixedPrecisionOptimizer(MegatronOptimizer):
    @torch.no_grad()
    def prepare_grads(self):
        self._copy_model_grads_to_main_grads()
        return False

    @torch.no_grad()
    def step_with_ready_grads(self):
        self.optimizer.step()
        self._copy_main_params_to_model_params()
        return True


class DistributedOptimizer(MixedPrecisionOptimizer):
    def __init__(self, params, model_chunks, lr):
        self.model_float16_groups = [list(params)]
        self.shard_fp32_from_float16_groups = [[torch.nn.Parameter(p.detach().float().reshape(-1).clone())
                                                for p in params]]
        self.model_fp32_groups, self.shard_fp32_groups = [], []
        super().__init__(torch.optim.AdamW(self.shard_fp32_from_float16_groups[0], lr=lr), model_chunks)

    def _pairs(self):
        return zip(self.model_float16_groups[0], self.shard_fp32_from_float16_groups[0])

    def _copy_model_grads_to_main_grads(self):
        for mp, sp in self._pairs():
            sp.grad = mp.main_grad.reshape(-1).float().clone()

    def _copy_main_params_to_model_params(self):
        for mp, sp in self._pairs():
            mp.data.copy_(sp.detach().reshape(mp.shape).to(mp.dtype))

    def zero_grad(self):
        for _, sp in self._pairs():
            sp.grad = None


class ChainedOptimizer(MegatronOptimizer):
    def __init__(self, opts):
        self.chained_optimizers = opts

    def prepare_grads(self):
        return any([o.prepare_grads() for o in self.chained_optimizers])

    @torch.no_grad()
    def step(self):
        self.prepare_grads()
        for o in self.chained_optimizers:          # "clipping": every main grad halved, before the inner steps
            for _, sp in o._pairs():
                sp.grad.mul_(0.5)
        for o in self.chained_optimizers:
            o.step_with_ready_grads()

    def zero_grad(self):
        for o in self.chained_optimizers:
            o.zero_grad()
'''


class _Dead:
    pass


def child(case):
    import weakref
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    o = _Dead()
    keep = [weakref.proxy(o)]          # a dead weak proxy the gc scan meets (Megatron keeps such objects)
    del o
    torch.manual_seed(0)
    net = torch.nn.Sequential()
    net.add_module("embed", torch.nn.Linear(16, 32))
    net.add_module("layers", torch.nn.ModuleList())
    for _ in range(3):
        net.layers.append(torch.nn.ModuleDict({"fc": torch.nn.Linear(32, 32)}))
    net.add_module("head", torch.nn.Linear(32, 1))
    net = net.to(dev)
    step = [0]
    fault = os.environ.get("ND_TEST_FAULT")
    if fault in ("bwd", "bwd0"):        # a biased wgrad in layer 1 (bwd0: at step 0 only)
        net.layers[1]["fc"].weight.register_hook(
            lambda g: g + g.abs().mean() if fault == "bwd" or step[0] == 0 else g)

    def fwd(m, x):
        h = m.embed(x)
        for blk in m.layers:
            h = torch.relu(blk["fc"](h))
        return m.head(h)
    gen = torch.Generator().manual_seed(1)
    facts = []
    if case == "plain":
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        for _ in range(3):
            fwd(net, torch.randn(64, 16, generator=gen).to(dev)).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
            step[0] += 1
        print("CHILD_DONE", len(keep))
        return
    import megatron.core.optimizer.optimizer as mo

    class Float16Module(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, x):
            return fwd(self.module, x)

    class DDP(torch.nn.Module):          # Megatron's DDP: grads accumulate into main_grad, param.grad is not the gradient
        def __init__(self, module):
            super().__init__()
            self.module = module
            for p in module.parameters():
                p.main_grad = torch.zeros_like(p, dtype=torch.float32)
                p.register_post_accumulate_grad_hook(DDP._hook)

        @staticmethod
        def _hook(p):
            p.main_grad.add_(p.grad)
            p.grad = None

        def forward(self, x):
            return self.module(x)

        def zero_grad_buffer(self):
            for p in self.module.parameters():
                p.main_grad.zero_()
    model = DDP(Float16Module(net))
    emb = list(net.embed.parameters())
    rest = [p for n, p in net.named_parameters() if not n.startswith("embed.")]
    opt = mo.ChainedOptimizer([mo.DistributedOptimizer(emb, [model], 1e-3), mo.DistributedOptimizer(rest, [model], 1e-3)])
    w = net.layers[1]["fc"].weight
    for _ in range(4):
        model.zero_grad_buffer()
        opt.zero_grad()
        for _mb in range(4):            # micro-batches: main_grad accumulates
            model(torch.randn(16, 16, generator=gen).to(dev)).pow(2).mean().backward()
        facts.append(w.main_grad.norm().item())          # the reduced, pre-clip gradient the step uses
        opt.step()
        step[0] += 1
    print("FACTS " + json.dumps({"main_grad_l2": facts}))
    print("CHILD_DONE", len(keep))


def spawn(case, out, fake, **env):
    e = dict(os.environ, PYTHONPATH=":".join([os.path.join(SCRIPTS, "diff_tap"), SCRIPTS, HERE, fake]),
             ND_DIFF_OUT=out, ND_DIFF_TELEMETRY="1", **env)
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", case], env=e, capture_output=True,
                       text=True, timeout=600)
    return r.stdout + r.stderr


def recs(path):
    return [json.loads(x) for x in open(path)] if os.path.isfile(path) else []


def ev(path, step, kind):
    return next((r["v"] for r in recs(path) if r["step"] == step and r["kind"] == kind), {})


def rel(a, b):
    """telemetry_compare's estimate of ||a - b|| / ||b|| from the random-sign projections."""
    d = math.sqrt(sum((x - y) ** 2 for x, y in zip(a[2:], b[2:])) / max(len(a) - 2, 1))
    return d / b[1] if b[1] else (0.0 if d == 0 else float("inf"))


def main():
    fails, n = [], [0]

    def check(name, cond, detail=""):
        n[0] += 1
        print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)[-800:]) if detail else ""))
        if not cond:
            fails.append(name)

    tmp = tempfile.mkdtemp(prefix="megatron-tap-")
    fake = os.path.join(tmp, "fake")
    d = os.path.join(fake, "megatron", "core", "optimizer")
    os.makedirs(d)
    for p in (os.path.join(fake, "megatron"), os.path.join(fake, "megatron", "core")):
        open(os.path.join(p, "__init__.py"), "w").close()
    open(os.path.join(d, "__init__.py"), "w").write("from .optimizer import *  # noqa\n")
    open(os.path.join(d, "optimizer.py"), "w").write(FAKE)

    o = spawn("plain", os.path.join(tmp, "P"), fake)
    t = os.path.join(tmp, "P", "telemetry.jsonl")
    check("plain model, a dead weakref.proxy in the heap: trains, names the parameters",
          "CHILD_DONE" in o and "layers.1.fc.weight" in ev(t, 0, "grad"), o)

    o = spawn("megatron", os.path.join(tmp, "M"), fake)
    t = os.path.join(tmp, "M", "telemetry.jsonl")
    check("megatron: trains with telemetry on", "CHILD_DONE" in o and os.path.isfile(t), o)
    rs = [r for r in recs(t) if r["kind"] in ("act", "grad", "param")]
    check("megatron: one act / grad / param record per step over both chained optimizers",
          [(r["step"], r["kind"]) for r in rs] == [(s, k) for s in range(4) for k in ("act", "grad", "param")],
          [(r["step"], r["kind"]) for r in rs][:8])
    check("megatron: one hparam record per step, both optimizers' groups (g0, g1)",
          sum(r["kind"] == "hparam" for r in recs(t)) == 4 and
          {"g0.lr", "g1.lr"} <= set(next(r["h"] for r in recs(t) if r["kind"] == "hparam")), recs(t)[:1])
    g0 = ev(t, 0, "grad")
    want = {"embed.weight@shard", "layers.1.fc.weight@shard"}   # head (32 elements) is under _MIN
    check("megatron: main-parameter shards named after the model parameters (<name>@shard, module. stripped)",
          want <= set(g0) and not any("param" in k or k.startswith("module.") for k in g0), sorted(g0))
    check("megatron: the model chunk's modules give activation records",
          {"embed", "layers.1.fc"} <= set(ev(t, 0, "act")), sorted(ev(t, 0, "act")))
    check("megatron: param records name the shards", "layers.1.fc.weight@shard" in ev(t, 0, "param"))
    facts = json.loads(([x[6:] for x in o.splitlines() if x.startswith("FACTS ")] or ["{}"])[0])
    got = [ev(t, s, "grad").get("layers.1.fc.weight@shard", [0])[0] for s in range(4)]
    exp = facts.get("main_grad_l2", [])
    check("megatron: the gradient record = main_grad summed over the 4 micro-batches, before clipping",
          len(exp) == 4 and all(abs(a - b) <= 1e-5 * max(b, 1e-12) for a, b in zip(got, exp)), (got, exp))
    check("megatron: Megatron's main_grad parameters get no post-accumulate hook",
          "with a Megatron main_grad" in o, [x for x in o.splitlines() if "hooked" in x])

    # ---- lockstep: REF saves, a run with a step-0-only fault loads; each chained optimizer its own file -----
    ls = os.path.join(tmp, "lockstep")
    lk = dict(ND_DIFF_LOCKSTEP_DIR=ls, ND_DIFF_LOCKSTEP_FROM="1", ND_DIFF_LOCKSTEP_STEPS="2")
    o = spawn("megatron", os.path.join(tmp, "LREF"), fake, ND_DIFF_LOCKSTEP="save", **lk)
    check("lockstep: the reference saves steps 1-2 per chained optimizer (state_<t>.pt, state_<t>.o1.pt)",
          all(os.path.isfile(os.path.join(ls, f)) for f in ("state_1.pt", "state_1.o1.pt", "state_2.o1.pt")),
          sorted(os.listdir(ls)) if os.path.isdir(ls) else o)
    o = spawn("megatron", os.path.join(tmp, "L0"), fake, ND_DIFF_LOCKSTEP="load", ND_TEST_FAULT="bwd0", **lk)
    check("lockstep: the loader runs", "loaded the state of step 2" in o and "CHILD_DONE" in o, o)
    spawn("megatron", os.path.join(tmp, "F0"), fake, ND_TEST_FAULT="bwd0")
    r1 = ev(os.path.join(tmp, "LREF", "telemetry.jsonl"), 1, "grad")
    l1 = ev(os.path.join(tmp, "L0", "telemetry.jsonl"), 1, "grad")
    f1 = ev(os.path.join(tmp, "F0", "telemetry.jsonl"), 1, "grad")
    off = max((rel(l1[k], r1[k]) for k in r1 if k in l1), default=float("inf"))
    free = max((rel(f1[k], r1[k]) for k in r1 if k in f1), default=0.0)
    check("lockstep: a step-0 fault is gone at step 1 -- the loaded main params reached the model's parameters",
          off < 1e-6 and free > 1e-4, (off, free))
    a1 = ev(os.path.join(tmp, "L0", "telemetry.jsonl"), 1, "act")
    ra = ev(os.path.join(tmp, "LREF", "telemetry.jsonl"), 1, "act")
    check("lockstep: the window's forward equals REF's (activations)",
          a1 and max(rel(a1[k], ra[k]) for k in ra if k in a1) < 1e-6)

    print("MEGATRON_TAP_TEST=%s %d %d" % ("FAIL" if fails else "PASS", n[0], len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        sys.exit(main())
