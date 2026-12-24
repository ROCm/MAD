# debug-numeric convergence mode: the training switches and the training telemetry of the diff tap -- imported
# by sitecustomize.py when torch (or TransformerEngine) is imported; no model edit (`step2-converge.md`).
#
# SWITCHES (configs.py, extras):
#   ND_DIFF_AUTOCAST=0       every torch.autocast region runs with enabled=False (the weights' dtype: a model whose
#                            weights are themselves bf16 stays bf16 -- the switch only removes autocast)
#   ND_DIFF_OPTIM=forloop    torch.optim optimizers built with foreach=False, fused=False
#   ND_DIFF_DETERMINISTIC=1  torch.use_deterministic_algorithms(True, warn_only=True), cudnn deterministic
#   ND_DIFF_TE_FP8=0         TransformerEngine fp8_autocast / autocast entered with enabled=False
#
# TELEMETRY (ND_DIFF_TELEMETRY=<every N optimizer steps>, with ND_DIFF_OUT): <dir>/telemetry.jsonl, per logged
# step three records, in the order they happen:
#   {"step": t, "kind": "act",   "v": {module: [l2, l2_sub, s1..sK]}}  output of every module that owns
#                                                            parameters, summed over the step's calls (micro-batches)
#   {"step": t, "kind": "grad",  "v": {param: [...]}}         each parameter's gradient as backward wrote it (a
#                                                            post-accumulate-grad hook: before any clipping)
#   {"step": t, "kind": "param", "v": {param: [...]}}         each parameter, after optimizer.step
#   {"step": t, "kind": "hparam", "h": {"g<i>.<key>": value}}   each param group's hyperparameters for the step
#   {"step": t, "kind": "init", "v": {param: [...]}}          once, several ranks only: each parameter before the first
#                                                            recorded update -- which ranks are replicas is read from
#                                                            it (telemetry_compare.py --replicas), not from step 0's result
# s_k = <x_sub, r_k>: x_sub = x at a fixed stride (<= 1M elements; l2_sub its norm), r_k K = ND_DIFF_TELEMETRY_K
# (4) fixed random-sign vectors seeded from the tensor's name and shape -- the same in every run, so
# sqrt(mean_k (s_k(A) - s_k(B))^2) / l2_sub estimates ||x_A - x_B|| / ||x|| between two runs without keeping a
# copy of x (telemetry_compare.py). Names: the module tree found from the optimizer's parameters (a gc scan at
# the first step); activations come from a global forward hook, keyed by module until then (step 0 included),
# their signs seeded by class and shape. One host read per record. Every rank writes its own file
# (telemetry.r<rank>.jsonl; rank 0 telemetry.jsonl); a DTensor (FSDP2 / TP) is summarised as this rank's local shard,
# its name suffixed `@shard` (comparable across arms rank by rank, not across ranks).
# ND_DIFF_TELEMETRY_ACT=0 drops the activation records (cost: K random-sign passes over every output).
# LOCKSTEP (ND_DIFF_LOCKSTEP) and the MODULE CHECK (ND_DIFF_MODCHECK) ride on these hooks: nd_lockstep.py.
#
# MEGATRON-LM (megatron.core.optimizer imported; validated on Megatron d3528a21 in rocm/primus:v26.8, PP2 x DP4,
# distributed optimizer, 2026-12-17): the torch optimizer that steps is the Megatron optimizer's inner one, over
# fp32 main parameters (with --use-distributed-optimizer: this rank's SHARDS of them) that no module owns. The tap
# wraps each Megatron optimizer's prepare_grads: right after it (the grad sync done, the reduced main_grad copied
# into the main parameters' .grad, unscaled -- before clipping) the gradient records are read from the main
# parameters, named after the model parameter each one copies (`<name>@shard` for a distributed-optimizer shard;
# the `module.` wrappers stripped); the model chunks' modules give the activation records. Every inner optimizer
# of a ChainedOptimizer is observed (one record set per training step). Megatron's param.grad is a placeholder
# (gradient-accumulation fusion / deferred wgrad write main_grad): no post-accumulate hook on a parameter that has a
# main_grad. Each rank also writes <dir>/topology[.r<rank>].json (pp / dp / tp ranks, its data-parallel group):
# replicas are the ranks of one pipeline stage, not the whole world.
import json
import os
import re
import sys
import zlib

import nd_lockstep

_K = int(os.environ.get("ND_DIFF_TELEMETRY_K", "4"))
_CAP = 1 << 20                       # elements projected per tensor (a fixed-stride subsample above it)
_MIN = int(os.environ.get("ND_DIFF_TELEMETRY_MIN", "256"))   # smaller tensors (local shards) are not recorded
_T = {"step": 0, "names": None, "mods": None, "acc": {}, "hooks": False, "opts": [], "file": None, "gacc": {},
      "early": False, "init": False, "hooked": set(), "announced": False, "stepped": 0, "pv": {}, "mopt": {}, "mseen": set(), "mpatched": False}


def _say(msg):
    print("[diff-tap] " + msg, flush=True)


# ---- switches ----------------------------------------------------------------------------------------------


def patch_switches(torch):
    if os.environ.get("ND_DIFF_AUTOCAST") == "0":
        ac = torch.amp.autocast_mode.autocast
        oinit = ac.__init__

        def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
            return oinit(self, device_type, dtype=dtype, enabled=False, cache_enabled=cache_enabled)
        ac.__init__ = __init__
        _say("switch autocast off (torch.autocast enabled=False)")
    if os.environ.get("ND_DIFF_OPTIM") == "forloop":
        import functools
        import inspect
        n = 0
        for name in dir(torch.optim):
            cls = getattr(torch.optim, name)
            if not (isinstance(cls, type) and issubclass(cls, torch.optim.Optimizer)) or cls is torch.optim.Optimizer:
                continue
            params = inspect.signature(cls.__init__).parameters
            keys = [k for k in ("foreach", "fused") if k in params]
            if not keys:
                continue

            def wrap(oinit, keys=keys):
                @functools.wraps(oinit)
                def __init__(self, *a, **kw):
                    for k in keys:
                        kw[k] = False
                    return oinit(self, *a, **kw)
                return __init__
            cls.__init__ = wrap(cls.__init__)
            n += 1
        _say("switch optimizers -> for-loop (foreach=False, fused=False on %d classes)" % n)
    if os.environ.get("ND_DIFF_DETERMINISTIC") == "1":
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        _say("switch deterministic algorithms on (warn_only)")


def patch_te(mod):
    """ND_DIFF_TE_FP8=0: TransformerEngine's fp8 autocast context managers, entered disabled."""
    for attr in ("fp8_autocast", "autocast"):
        f = getattr(mod, attr, None)
        if f is None or getattr(f, "_nd_wrapped", False):
            continue

        def wrapped(*a, _f=f, **kw):
            kw["enabled"] = False
            return _f(*a[1:], **kw) if a else _f(**kw)   # the first positional parameter is `enabled`
        wrapped._nd_wrapped = True
        setattr(mod, attr, wrapped)
        _say("switch TransformerEngine %s.%s -> enabled=False" % (mod.__name__, attr))


# ---- telemetry ---------------------------------------------------------------------------------------------


def _pname(p):
    n = _T["names"].get(id(p), "?")
    pl = getattr(p, "placements", None)
    return n + "@shard" if pl and any(type(x).__name__ == "Shard" for x in pl) else n


def _tfile():
    """telemetry.jsonl on rank 0 (and a single process), telemetry.r<rank>.jsonl on the others."""
    r = int(os.environ.get("RANK", "0") or 0)
    return "telemetry.jsonl" if r == 0 else "telemetry.r%d.jsonl" % r


def _summ(torch, name, x):
    """[l2, l2_sub, s1..sK] as a float64 tensor on x's device (no host read). The projections run over a fixed
    stride subsample of <= _CAP (1M) elements (the stride depends on the size only: every run samples the same
    elements) -- K random-sign vectors over a 136M-element embedding or a 1.2G-element logits tensor would cost
    GBs; l2 is over the whole tensor."""
    if hasattr(x, "to_local"):              # a DTensor (FSDP2 / TP): this rank's shard
        x = x.to_local()
    if x.numel() < _MIN:
        return None                         # a few elements: projections estimate nothing (a 16-element bias shard)
    v = x.detach().reshape(-1)
    stride = max(1, -(-v.numel() // _CAP))
    vs = v[::stride].float()
    seed = zlib.crc32(("%s|%s" % (name, tuple(x.shape))).encode()) & 0x7fffffff
    g = torch.Generator(device=v.device)
    g.manual_seed(seed)
    r = torch.randint(0, 2, (_K, vs.numel()), generator=g, device=v.device, dtype=torch.int8).float().mul_(2).sub_(1)
    full = torch.linalg.vector_norm(v, dtype=torch.float32).reshape(1)
    # elementwise, never a GEMM: the telemetry must not run on the BLAS a switch changes (a [K, n] x [n] product
    # went to rocBLAS in the reference arm and cost ~30 s a step, 2026-12-16)
    return torch.cat([full, vs.norm().reshape(1), r.mul_(vs).sum(dim=1)]).double()


def _write(torch, kind, items):
    if not items:
        return
    items = {k: v for k, v in items.items() if v is not None}
    if not items:
        return
    names = list(items)
    vals = torch.stack([items[n].to("cpu") if items[n].device.type != "cpu" else items[n] for n in names]).tolist()
    if _T["file"] is None:
        os.makedirs(os.environ["ND_DIFF_OUT"], exist_ok=True)
        _T["file"] = open(os.path.join(os.environ["ND_DIFF_OUT"], _tfile()), "a")
    _T["file"].write(json.dumps({"step": _T["step"], "kind": kind, "v": dict(zip(names, vals))}) + "\n")
    _T["file"].flush()


def _modules(torch):
    """Every live nn.Module. gc.get_objects() also returns dead weak proxies, on which isinstance() raises
    ReferenceError (Megatron keeps weakref.proxy objects: ranks died in the optimizer pre-hook, 2026-12-16)."""
    import gc
    out = []
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.nn.Module):
                out.append(o)
        except ReferenceError:
            continue
    return out


def _discover(torch, opt):
    """Parameter and module names from the module tree(s) that own the optimizer's parameters. Never raises: a
    failure leaves the parameters as param<i> and no module records."""
    names, mods = _T["names"] or {}, _T["mods"] or {}
    try:
        pids = {id(p) for g in opt.param_groups for p in g["params"]}
        allm = _modules(torch)
        kids = {id(c) for m in allm for c in m.children()}
        # the root of each tree that holds the optimizer's parameters: a module that is nobody's child
        tops = [m for m in allm if id(m) not in kids and any(id(p) in pids for p in m.parameters())]
        for k, top in enumerate(tops):
            pre = "" if len(tops) == 1 else "m%d." % k
            for n, p in top.named_parameters():
                names.setdefault(id(p), pre + n)
            for n, m in top.named_modules():
                _T.setdefault("all_mods", {}).setdefault(id(m), ((pre + n) or type(m).__name__, m))
                if id(m) not in mods and any(True for _ in m.parameters(recurse=False)):
                    mods[id(m)] = ((pre + n) or type(m).__name__, m)
        if not tops:                                          # a Megatron optimizer the prepare_grads patch missed
            import gc
            for o in gc.get_objects():
                try:
                    if getattr(o, "optimizer", None) is opt and hasattr(o, "model_chunks") and hasattr(o, "prepare_grads"):
                        _mdiscover(torch, o)
                except ReferenceError:
                    continue
                except Exception:                             # noqa: BLE001
                    continue
            names, mods = _T["names"] or names, _T["mods"] or mods
    except Exception as e:                                    # noqa: BLE001
        _say("telemetry: module discovery failed: %r -- parameters named param<i>" % (e,))
    for g in opt.param_groups:                                # parameters outside any module
        for i, p in enumerate(g["params"]):
            names.setdefault(id(p), "param%d" % i)
    _T["names"], _T["mods"] = names, mods


def _announce(torch):
    """Once, at the first step's first optimizer: the module check's hooks and the discovery's line."""
    _T["announced"] = True
    # the module check may name any module -- a container without parameters of its own too (an attention block
    # whose weights sit in child Linears, 2026-12-17: unprobeable before); telemetry keeps the parameter holders
    nd_lockstep.install_modcheck(torch, _T.get("all_mods") or _T["mods"] or {})
    _say("telemetry: %d parameters, %d modules with parameters%s%s" % (
        sum(len(g["params"]) for o in _T["opts"] for g in o.param_groups), len(_T["mods"] or {}),
        " (%d Megatron optimizer(s), %d inner)" % (len(_T["mseen"]), len(_T["mopt"])) if _T["mseen"] else "",
        "" if os.environ.get("ND_DIFF_TELEMETRY_ACT", "1") != "0" else " (no activations)"))


# ---- Megatron-LM -------------------------------------------------------------------------------------------


def _strip(n):
    return re.sub(r"^(module\.)+", "", n)


def _mdiscover(torch, mo):
    """Names for a Megatron optimizer's main parameters (inner torch optimizer's) from the model parameters they
    copy; the model chunks' modules for the activation records; its inner optimizer observed."""
    if id(mo) in _T["mseen"] or getattr(mo, "is_stub_optimizer", False):
        return
    inner = getattr(mo, "optimizer", None)
    if inner is None or not hasattr(inner, "param_groups"):
        return
    _T["mseen"].add(id(mo))
    names = _T["names"] if _T["names"] is not None else {}
    mods = _T["mods"] if _T["mods"] is not None else {}
    chunks = list(getattr(mo, "model_chunks", None) or [])
    pname = {}
    for k, ch in enumerate(chunks):
        pre = "" if len(chunks) == 1 else "c%d." % k
        for n, p in ch.named_parameters():
            pname.setdefault(id(p), pre + _strip(n))
        for n, m in ch.named_modules():
            _T.setdefault("all_mods", {}).setdefault(id(m), ((pre + _strip(n)) or type(m).__name__, m))
            if id(m) not in mods and any(True for _ in m.parameters(recurse=False)):
                mods[id(m)] = ((pre + _strip(n)) or type(m).__name__, m)
    shard = hasattr(mo, "shard_fp32_from_float16_groups")      # DistributedOptimizer: main params are shards
    pairs = ((("model_float16_groups", "shard_fp32_from_float16_groups"), ("model_fp32_groups", "shard_fp32_groups"),
              ("model_float16_groups", "shard_float16_groups"))
             if shard else
             (("float16_groups", "fp32_from_float16_groups"), ("fp32_from_fp32_groups", "fp32_from_fp32_groups")))
    for mattr, sattr in pairs:
        for mg, sg in zip(getattr(mo, mattr, None) or [], getattr(mo, sattr, None) or []):
            for mp, sp in zip(mg, sg):
                if id(mp) in pname and id(sp) not in names:
                    names[id(sp)] = pname[id(mp)] + ("@shard" if shard else "")
    k0 = len([1 for o in _T["opts"] if id(o) in _T["mopt"]])
    n = un = 0
    for gi, g in enumerate(inner.param_groups):
        for i, p in enumerate(g["params"]):
            n += 1
            if id(p) not in names:
                names[id(p)] = pname.get(id(p)) or "o%d.g%d.param%d" % (k0, gi, i)
                un += id(p) not in pname
    _T["names"], _T["mods"] = names, mods
    _T["mopt"][id(inner)] = mo
    if not any(o is inner for o in _T["opts"]):
        _T["opts"].append(inner)
    if len(_T["mseen"]) == 1:
        _topology()
    _say("telemetry: Megatron %s: %d main parameters (%s), %d named from the model, %d modules" % (
        type(mo).__name__, n, "shards" if shard else "full copies", n - un, len(mods)))


def _topology():
    """<dir>/topology[.r<rank>].json: this rank's place in Megatron's parallel groups."""
    try:
        from megatron.core import parallel_state as ps
        import torch.distributed as dist
        t = {"rank": int(os.environ.get("RANK", "0") or 0), "pp": ps.get_pipeline_model_parallel_rank(),
             "pp_size": ps.get_pipeline_model_parallel_world_size(), "tp": ps.get_tensor_model_parallel_rank(),
             "dp": ps.get_data_parallel_rank()}
        for key, fn in (("dp_ranks", "get_data_parallel_group"), ("pp_ranks", "get_pipeline_model_parallel_group"),
                        ("tp_ranks", "get_tensor_model_parallel_group")):
            try:
                t[key] = dist.get_process_group_ranks(getattr(ps, fn)())
            except Exception:                                 # noqa: BLE001
                pass
        r = t["rank"]
        os.makedirs(os.environ["ND_DIFF_OUT"], exist_ok=True)
        with open(os.path.join(os.environ["ND_DIFF_OUT"], "topology.json" if r == 0 else "topology.r%d.json" % r),
                  "w") as f:
            json.dump(t, f)
    except Exception as e:                                    # noqa: BLE001
        _say("telemetry: no Megatron topology: %r" % (e,))


def _mgrads(torch, mo):
    """After a Megatron optimizer's prepare_grads: its main parameters' gradients (the reduced main_grad, before
    clipping) -> this step's gradient records."""
    _mdiscover(torch, mo)
    inner = getattr(mo, "optimizer", None)
    if inner is None or nd_lockstep.BUSY[0] or not _on() or id(inner) not in _T["mopt"]:
        return
    with torch.no_grad():
        for g in inner.param_groups:
            for p in g["params"]:
                gr = p.grad if p.grad is not None else getattr(p, "decoupled_grad", None)
                if gr is not None:
                    n = _pname(p)
                    _T["gacc"][n] = _summ(torch, n, gr)


def _patch_megatron(torch):
    """Wrap prepare_grads of every Megatron optimizer class that defines one (not ChainedOptimizer's: it calls
    the inner ones'). Tried at each forward until megatron.core.optimizer is imported."""
    mod = sys.modules.get("megatron.core.optimizer.optimizer")
    if mod is None or _T["mpatched"]:
        return
    _T["mpatched"] = True
    base = getattr(mod, "MegatronOptimizer", None)
    if base is None:
        return
    seen, todo, n = set(), [base], 0
    while todo:
        c = todo.pop()
        if c in seen:
            continue
        seen.add(c)
        todo.extend(c.__subclasses__())
        f = c.__dict__.get("prepare_grads")
        if f is None or c.__name__ == "ChainedOptimizer" or getattr(f, "_nd_wrapped", False):
            continue

        def wrapped(self, *a, _f=f, **kw):
            r = _f(self, *a, **kw)
            _guard(_mgrads, torch, self)
            return r
        wrapped._nd_wrapped = True
        setattr(c, "prepare_grads", wrapped)
        n += 1
    _say("telemetry: Megatron optimizers -- gradients read after prepare_grads (%d classes)" % n)


def _act(mod, inp, out):
    """Global forward hook: the output of every module that owns parameters, from the first step on (keyed by the
    module until the first optimizer step names it; then only the modules of the optimizer's tree)."""
    import torch
    if nd_lockstep.BUSY[0] or not _on() or next(mod.parameters(recurse=False), None) is None:
        return
    if _T["mods"] is not None:
        e = _T["mods"].get(id(mod))
        if e is None:
            return
        name = e[0]
    else:
        name = id(mod)
    x = out[0] if isinstance(out, (tuple, list)) else out
    if not torch.is_tensor(x) or not x.is_floating_point():
        return
    with torch.no_grad():
        s = _summ(torch, type(mod).__name__, x)           # seeded by class and shape: the same before naming
        if s is None:
            return
        a = _T["acc"].get(name)
        _T["acc"][name] = s if a is None else torch.cat([(a[:2] ** 2 + s[:2] ** 2).sqrt(), a[2:] + s[2:]])


def _guard(fn, *a):
    """The module / optimizer check never stops the run it watches: a failure is a line, not an exception in the
    user's step."""
    try:
        fn(*a)
    except Exception as e:                                    # noqa: BLE001
        _say("%s failed at step %d: %r -- training continues" % (getattr(fn, "__name__", "check"), _T["step"], e))


def _on():
    every = int(os.environ.get("ND_DIFF_TELEMETRY", "1") or 1)
    return _T["step"] % max(every, 1) == 0


def _observed(opt):
    return any(o is opt for o in _T["opts"])


def _all_params():
    return [p for o in _T["opts"] for grp in o.param_groups for p in grp["params"]]


def _pre(opt, args, kwargs):
    import torch
    if not _T["opts"]:
        _T["opts"].append(opt)                                # plain PyTorch: one optimizer, the first that steps
    if not _observed(opt):
        return
    first = _T["stepped"] == 0                                # the step's first observed optimizer
    if first and _T["names"] is None:
        _discover(torch, opt)
    if first and not _T["announced"]:
        _guard(_announce, torch)
        _guard(_grad_hooks, torch, [(_pname(p), p) for p in _all_params()])
    _guard(nd_lockstep.opt_pre, torch, opt, _T["step"], _T["names"])
    if not first:
        return
    _guard(_hparams)
    if not _on():
        _T["acc"] = {}
        _T["gacc"] = {}
        _guard(nd_lockstep.check, torch, _T["step"], os.environ["ND_DIFF_OUT"])
        return
    with torch.no_grad():
        acc = {(_T["mods"][k][0] if k in _T["mods"] else None) if not isinstance(k, str) else k: v
               for k, v in _T["acc"].items()}
        acc.pop(None, None)
        _write(torch, "act", acc)
        _T["acc"] = {}
        g = dict(_T["gacc"])          # the hooked, pre-clip gradients (Megatron: after prepare_grads); others as the
        _T["gacc"] = {}               # optimizer sees them
        for p in _all_params():
            if p.grad is not None:
                n = _pname(p)
                if n not in g:
                    g[n] = _summ(torch, n, p.grad)
        _write(torch, "grad", g)
        if not _T["init"]:
            _T["init"] = True
            if int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
                _write(torch, "init", {_pname(p): _summ(torch, _pname(p), p) for p in _all_params()})
    _guard(nd_lockstep.check, torch, _T["step"], os.environ["ND_DIFF_OUT"])


def _grad_hooks(torch, params):
    """Every trainable parameter of (name, parameter) pairs not hooked yet gets a post-accumulate-grad hook, so the
    telemetry reads each gradient as backward wrote it -- BEFORE the script's clip_grad_norm_ (read in the
    optimizer's pre-hook, a x8 gradient on one weight inflated the global norm, clipping shrank every gradient and
    the record said GLOBAL instead of naming the weight, 2026-12-16). FSDP2 runs these hooks on the sharded
    gradient, after the reduce-scatter. Called at each forward until one hooks a parameter (a frozen teacher or a
    loss module may run first), then once with the optimizer's parameters at its first step (an EMA model or a
    submodule called first hooked only part of the model: the rest is read before clipping from step 1 on)."""
    n = nm_ = 0
    for name, p in params:
        if not p.requires_grad or id(p) in _T["hooked"]:
            continue
        _T["hooked"].add(id(p))
        if hasattr(p, "main_grad"):           # Megatron DDP: .grad is a placeholder; read after prepare_grads
            nm_ += 1
            continue
        pl = getattr(p, "placements", None)
        nm = name + ("@shard" if pl and any(type(x).__name__ == "Shard" for x in pl) else "")

        def hook(par, _n=nm):
            if _on() and par.grad is not None and not nd_lockstep.BUSY[0]:
                n = _pname(par) if _T["names"] and id(par) in _T["names"] else _n
                with torch.no_grad():
                    _T["gacc"][n] = _summ(torch, n, par.grad)
        p.register_post_accumulate_grad_hook(hook)
        n += 1
    if n or nm_:
        _T["early"] = True
        _say("telemetry: gradients read before clipping (%d parameters hooked%s)" % (
            n, "; %d with a Megatron main_grad: read from the main parameters after the grad sync" % nm_ if nm_ else ""))


def _data(mod, args):
    """The batch each step starts from, hashed (nd_collcheck.data_fingerprint): one record per step and rank."""
    import torch
    import nd_collcheck
    if nd_lockstep.BUSY[0]:
        return
    if not _T["mpatched"]:
        _guard(_patch_megatron, torch)
    if not _T.get("early"):
        _guard(_grad_hooks, torch, mod.named_parameters())
    rec = nd_collcheck.data_fingerprint(torch, args, _T["step"])
    if rec is not None:
        if _T["file"] is None:
            os.makedirs(os.environ["ND_DIFF_OUT"], exist_ok=True)
            _T["file"] = open(os.path.join(os.environ["ND_DIFF_OUT"], _tfile()), "a")
        _T["file"].write(json.dumps(rec) + "\n")
        _T["file"].flush()


def _hparams():
    """The hyperparameters this step uses, per param group (lr after the scheduler, betas, eps, weight decay, ...):
    a schedule or a config that differs between two runs shows here before any tensor does. Several observed
    optimizers (Megatron's chained ones): their groups numbered on, g<i> over all of them."""
    h = {}
    for gi, grp in enumerate([g for o in _T["opts"] for g in o.param_groups]):
        for k, v in grp.items():
            if k == "params":
                continue
            if hasattr(v, "item") and getattr(v, "numel", lambda: 2)() == 1:
                v = v.item()
            if isinstance(v, (tuple, list)) and all(isinstance(x, (int, float)) for x in v):
                v = list(v)
            if isinstance(v, (int, float, bool, list)) or v is None:
                h["g%d.%s" % (gi, k)] = v
    if _T["file"] is None:
        os.makedirs(os.environ["ND_DIFF_OUT"], exist_ok=True)
        _T["file"] = open(os.path.join(os.environ["ND_DIFF_OUT"], _tfile()), "a")
    _T["file"].write(json.dumps({"step": _T["step"], "kind": "hparam", "h": h}) + "\n")
    _T["file"].flush()


def _post(opt, args, kwargs):
    import torch
    if not _observed(opt):
        return
    _guard(nd_lockstep.opt_post, torch, opt, os.environ["ND_DIFF_OUT"])
    if _on():
        with torch.no_grad():
            for grp in opt.param_groups:
                for p in grp["params"]:
                    n = _pname(p)
                    _T["pv"][n] = _summ(torch, n, p)
    _T["stepped"] += 1
    # lockstep: each optimizer loads its own state right after its step -- for Megatron before the optimizer copies
    # the main parameters into the model's (bf16) parameters and all-gathers them
    idx = next(i for i, o in enumerate(_T["opts"]) if o is opt)
    nd_lockstep.sync(torch, opt, _T["step"] + 1, [p for grp in opt.param_groups for p in grp["params"]], idx=idx,
                     megatron=_T["mopt"].get(id(opt)))
    if _T["stepped"] < len(_T["opts"]):
        return
    _T["stepped"] = 0
    pv, _T["pv"] = _T["pv"], {}
    if pv:
        _write(torch, "param", pv)
    _T["step"] += 1
    nd_lockstep.set_step(_T["step"])


def install_telemetry(torch):
    if not os.environ.get("ND_DIFF_OUT") or not os.environ.get("ND_DIFF_TELEMETRY"):
        return
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook
    if os.environ.get("ND_DIFF_TELEMETRY_ACT", "1") != "0":
        torch.nn.modules.module.register_module_forward_hook(_act)
    torch.nn.modules.module.register_module_forward_pre_hook(_data)
    register_optimizer_step_pre_hook(_pre)
    register_optimizer_step_post_hook(_post)
    nd_lockstep.set_step(0)
    _say("telemetry on: every %s optimizer step(s), K=%d" % (os.environ["ND_DIFF_TELEMETRY"], _K))
