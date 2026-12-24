# debug-numeric convergence mode: LOCKSTEP and the MODULE CHECK of the diff tap -- called from nd_train_tap.py's
# optimizer-step hooks; no model edit (`step4-lockstep.md`).
#
# LOCKSTEP (ND_DIFF_LOCKSTEP=save|load, ND_DIFF_LOCKSTEP_DIR=<dir> shared by the arms, ND_DIFF_LOCKSTEP_FROM=<S>
# (1), ND_DIFF_LOCKSTEP_STEPS=<R> (3)): two configurations drift apart step by step, so their tensors are never
# compared from the same state after the first step. In lockstep the reference arm (save) writes, after each
# optimizer step t-1, the state the next step starts from -- every parameter, the optimizer's state (moments, step
# counts; each arm keeps its own hyperparameters and implementation flags), the CPU and GPU random-number state -- to <dir>/state_<t>.pt for t in [S, S + R); the other arms (load) wait for that file
# and load it at the same point. Every step of the window is then ONE step of each configuration from the same
# weights, moments and random numbers, on the same batch (the arms share the seed): its telemetry differences are
# one step's numerics, nothing accumulated. ~3 x the parameters' bytes per step on disk (fp32 Adam).
#
# MODULE CHECK (ND_DIFF_MODCHECK=<regex on module names>, ND_DIFF_MODCHECK_MAX=<n> (2), in the lockstep window):
# for each matching module (the first n), its first call of the step is recorded -- inputs, output, autocast
# state; its full backward hook gives grad_output and grad_input; its parameters' gradients come from
# post-accumulate-grad hooks. The same call is recomputed in float64 (a deep copy of the module, autocast and
# TransformerEngine's fp8 / fp4 autocast off; float32 for a module that refuses float64 -- TE's: `ref` on each
# record; a recompute that fails writes an `error` record), and each
# result -- out, grad_in<i>, grad.<param> (read by a post-accumulate-grad hook, before any clip_grad_norm_ the
# script applies: in the optimizer's pre-hook the gradients are already clipped) -- is compared: rel = ||actual - ref|| / ||ref||
# (a result that is not finite also carries `nonfinite`: _origin below), and the error vector
# (a fixed-stride subsample) is kept across the window: `consistency` = the mean pairwise cosine of a result's
# errors over the window's steps. Rounding of a correct kernel is uncorrelated from step to step (~0); a kernel
# that is wrong the same way every call repeats its error (-> 1). <out>/modcheck.jsonl, one record per step and
# result, and a summary per result at the window's end; <out>/modcheck_<module>.pt at the window's first step:
# the module, its inputs, grad_output, autocast state and the float64 results -- the standalone reproducer
# (scripts/modcheck_replay.py). Megatron / TransformerEngine modules (validated 2026-12-17, PP2 x DP4): the copy
# shares what cannot be copied (configs, process groups, autograd nodes), its parameters get a fresh zero main_grad
# (TE's fused wgrad writes it), their gradients are not compared (main_grad sums the micro-batches); the reproducer
# drops process groups, local functions and bound methods (a config's grad_sync_func would pickle the whole model)
# and needs the image's Megatron on PYTHONPATH to load.
#
# OPTIMIZER CHECK (ND_DIFF_OPTCHECK=1, in the lockstep window; ND_DIFF_OPTCHECK_MAX=<elements> (64M)): before
# optimizer.step the parameters, their gradients and the optimizer's state are copied; after it, the same update is
# recomputed in float64 by the same optimizer class run as a plain for-loop (foreach=False, fused=False) from
# those copies, and each parameter's update is compared: records `module` = `optim:<param>`, `result` = `update`
# in modcheck.jsonl (rel and, over the window, consistency) -- modcheck_compare.py reads them like a module's. A
# fused / foreach optimizer kernel that computes the update wrong shows here; a wrong hyperparameter does not
# (both sides use the run's): that is run_diff.py's. A module called more than once per step (micro-batches, reuse): its parameter
# gradients sum over the calls and are not compared (`multi_call`).
import copy
import json
import os
import re
import sys
import time

BUSY = [False]                      # True while the float64 recompute runs: the telemetry ignores those calls
_CAP = 1 << 20
_L = {"mods": {}, "rec": {}, "errs": {}, "file": None, "saved": set()}


def _say(msg):
    print("[diff-tap] " + msg, flush=True)


def window():
    s = int(os.environ.get("ND_DIFF_LOCKSTEP_FROM", "1"))
    return s, s + int(os.environ.get("ND_DIFF_LOCKSTEP_STEPS", "3"))


def in_window(t):
    s, e = window()
    return s <= t < e


# ---- lockstep ----------------------------------------------------------------------------------------------


def _local(x):
    """A DTensor's local shard (FSDP2 / TP), else the tensor itself."""
    return x.to_local() if hasattr(x, "to_local") else x


def _rank():
    return int(os.environ.get("RANK", "0") or 0)


def _mstate(torch, mo):
    """A Megatron optimizer's state outside the torch optimizer: the RNG tracker's named CUDA states (dropout in
    tensor-parallel regions) and the fp16 loss scale."""
    st = {}
    try:
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        st["rng_tracker"] = get_cuda_rng_tracker().get_states()
    except Exception:                                         # noqa: BLE001
        pass
    gs = getattr(mo, "grad_scaler", None)
    if gs is not None and torch.is_tensor(getattr(gs, "_scale", None)):
        st["loss_scale"] = gs._scale.detach().clone()
    return st


def _mload(torch, mo, st):
    if "rng_tracker" in st:
        try:
            from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
            get_cuda_rng_tracker().set_states(st["rng_tracker"])
        except Exception as e:                                # noqa: BLE001
            _say("lockstep: Megatron RNG tracker state not restored: %r" % (e,))
    gs = getattr(mo, "grad_scaler", None)
    if "loss_scale" in st and gs is not None and torch.is_tensor(getattr(gs, "_scale", None)):
        gs._scale.copy_(st["loss_scale"])


def _unsupported(mo):
    """Why lockstep cannot restore this Megatron optimizer's state, or None."""
    if mo is None:
        return None
    ddp = getattr(mo, "ddp_config", None)
    if getattr(ddp, "use_megatron_fsdp", False):
        return "Megatron-FSDP (the main weights live in its own buffers)"
    cfg = getattr(mo, "config", None)
    if getattr(cfg, "reuse_grad_buf_for_mxfp8_param_ag", False):
        return "Megatron reuse_grad_buf_for_mxfp8_param_ag (the parameters live in the gradient buffer)"
    return None


def sync(torch, opt, t, params, idx=0, megatron=None):
    """At the start of step t (after optimizer step t-1): save (reference) or load (the others) its state -- every
    rank its own file (state_<t>.r<rank>.pt; rank 0 keeps state_<t>.pt; an optimizer after the first of a step,
    Megatron's chained ones, `.o<idx>` before .pt), local shards of DTensor parameters, the optimizer's
    per-parameter state tensors (moments, step counts) copied one by one. Not load_state_dict: it also
    replaces each group's hyperparameters and implementation flags with the saver's -- a for-loop reference made a
    foreach arm for-loop and its learning rate the reference's, hiding exactly the optimizer and schedule faults
    (2026-12-16) -- and it does not take local shards.
    Megatron (megatron = the Megatron optimizer around `opt`): `params` are its fp32 main parameters (shards under
    the distributed optimizer); this runs inside its step_with_ready_grads, after the inner step and BEFORE it copies
    the main parameters into the model's bf16 parameters and all-gathers them -- so the loaded state reaches the
    model weights on every rank; the grad buffers are zeroed by Megatron's train_step before the next forward. Also
    saved: Megatron's RNG tracker states and the fp16 loss scale."""
    mode = os.environ.get("ND_DIFF_LOCKSTEP")
    if mode not in ("save", "load") or not in_window(t) or t == 0:
        return
    if _L.get("unsupported"):
        return
    why = _unsupported(megatron)
    if why:
        if not _L.get("unsupported"):
            _L["unsupported"] = True
            _say("lockstep: unsupported for %s -- the window runs free" % why)
        return
    r = _rank()
    path = os.path.join(os.environ["ND_DIFF_LOCKSTEP_DIR"], "state_%d%s%s.pt" % (
        t, "" if r == 0 else ".r%d" % r, "" if not idx else ".o%d" % idx))
    if mode == "save":
        st = {"params": [_local(p).detach().clone() for p in params],
              "state": [{k: (_local(v).detach().clone() if torch.is_tensor(v) else v)
                         for k, v in opt.state.get(p, {}).items()} for p in params],
              "rng_cpu": torch.get_rng_state(),
              "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        if megatron is not None:
            st["megatron"] = _mstate(torch, megatron)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(st, path + ".tmp")
        os.replace(path + ".tmp", path)          # atomic: a loader never reads half a file
        _say("lockstep: saved the state of step %d -> %s" % (t, path))
        return
    deadline = time.time() + float(os.environ.get("ND_DIFF_LOCKSTEP_WAIT", "3600"))
    while not os.path.exists(path):
        if time.time() > deadline:
            raise RuntimeError("lockstep: %s did not appear (is the reference arm running with "
                               "ND_DIFF_LOCKSTEP=save?)" % path)
        time.sleep(2)
    # to the CPU: the random-number states must stay CPU ByteTensors; copy_ moves the rest to each tensor's device
    st = torch.load(path, map_location="cpu", weights_only=False)
    if len(st["params"]) != len(params) or any(tuple(_local(p).shape) != tuple(q.shape)
                                               for p, q in zip(params, st["params"])):
        _L["unsupported"] = True
        _say("lockstep: unsupported for a different parameter layout (%s holds %d tensors, this optimizer %d, or "
             "other shapes: the arms shard / bucket the parameters differently) -- the window runs free" % (
                 path, len(st["params"]), len(params)))
        return
    with torch.no_grad():
        for p, q, sq in zip(params, st["params"], st["state"]):
            _local(p).copy_(q)
            mine = opt.state.setdefault(p, {})
            for k, v in sq.items():
                if torch.is_tensor(v):
                    cur = mine.get(k)
                    if torch.is_tensor(cur) and tuple(_local(cur).shape) == tuple(v.shape):
                        _local(cur).copy_(v)
                    else:
                        mine[k] = v.to(_local(p).device) if v.dim() > 0 else v.clone()
                else:
                    mine[k] = v
    torch.set_rng_state(st["rng_cpu"])
    if st["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["rng_cuda"])
    if megatron is not None and st.get("megatron"):
        _mload(torch, megatron, st["megatron"])
    _say("lockstep: loaded the state of step %d <- %s" % (t, path))


# ---- module check ------------------------------------------------------------------------------------------


def install_modcheck(torch, mods):
    """mods: {id: (name, module)} from nd_train_tap's discovery."""
    rx = os.environ.get("ND_DIFF_MODCHECK")
    if not rx:
        return
    cap = int(os.environ.get("ND_DIFF_MODCHECK_MAX", "2"))
    pat = re.compile(rx)
    # a module whose parameters are huge (a 5M-row embedding: 10 GB capsule, a replay silent 17+ min, 2026-12-17) is
    # not captured unless ND_DIFF_MODCHECK_MAXBYTES allows it (0: no limit) -- the op check covers its GEMMs cheaply
    maxb = int(float(os.environ.get("ND_DIFF_MODCHECK_MAXBYTES", str(512 << 20))))
    big = []

    def small(m):
        b = sum(p.numel() * p.element_size() for p in m.parameters())
        return maxb <= 0 or b <= maxb
    picked = []
    for n, m in sorted(mods.values(), key=lambda nm: nm[0]):
        if pat.search(n):
            (picked if small(m) else big).append((n, m))
    picked = picked[:cap]
    if big:
        _say("module check: skipped %s (parameters over %d MB: ND_DIFF_MODCHECK_MAXBYTES=0 to capture)"
             % ([n for n, _ in big], maxb >> 20))
    for name, m in picked:
        _L["mods"][name] = m
        m.register_forward_hook(lambda mod, inp, out, _n=name: _fwd(torch, _n, mod, inp, out))
        m.register_full_backward_hook(lambda mod, gi, go, _n=name: _bwd(_n, gi, go))
        for pn, p in m.named_parameters():   # the gradient as backward wrote it -- before the script clips it
            if hasattr(p, "to_local") or hasattr(p, "main_grad"):
                # a sharded parameter's gradient is reduced over ranks: not one call's; Megatron's param.grad is a
                # placeholder (main_grad accumulates the micro-batches) -- out / grad_in only
                continue
            p.register_post_accumulate_grad_hook(lambda par, _n=name, _pn=pn: _pgrad(_n, _pn, par))
    _say("module check on %s (window steps %d-%d)" % ([n for n, _ in picked] or "nothing: no module matches '%s'" % rx,
                                                       window()[0], window()[1] - 1))


def _finite(torch, xs):
    return all(bool(torch.isfinite(_local(x)).all()) for x in xs if torch.is_tensor(x) and x.is_floating_point())


def _origin(torch, v, ref, inputs):
    """Where a non-finite result comes from; None when the result and its reference are finite. "here": the float64
    recompute of the same call is finite -- this call made it; "math": the recompute is non-finite too, from finite
    inputs (0/0, an overflow of the formula itself); "input": it came in with the call's inputs; "ref": only the
    recompute is non-finite. `inputs` is called only when needed."""
    fv, fr = _finite(torch, [v]), _finite(torch, [ref])
    if fv:
        return None if fr else "ref"
    if fr:
        return "here"
    return "math" if _finite(torch, inputs()) else "input"


def _det(x):
    return x.detach().clone() if hasattr(x, "detach") else x


def _fwd(torch, name, mod, inp, out):
    if BUSY[0] or not in_window(_L.get("step", -1)):
        return
    r = _L["rec"].get(name)
    if r is not None:
        r["calls"] += 1
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _L["rec"][name] = {"calls": 1, "inputs": [_det(x) for x in inp],
                       "out": _det(out[0] if isinstance(out, (tuple, list)) else out),
                       "autocast": (torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev), dev),
                       "te_recipe": _te_recipe()}


def _te_recipe():
    """TransformerEngine's fp8 / fp4 autocast recipe in force at this call, or None."""
    if "transformer_engine.pytorch" not in sys.modules:
        return None
    try:
        try:
            from transformer_engine.pytorch.quantization import FP8GlobalStateManager as G
        except ImportError:
            from transformer_engine.pytorch.fp8 import FP8GlobalStateManager as G
        return G.get_fp8_recipe() if G.is_fp8_enabled() else None
    except Exception:                                         # noqa: BLE001
        return None


def _bwd(name, gi, go):
    r = _L["rec"].get(name)
    if BUSY[0] or r is None or "grad_out" in r:
        return
    r["grad_out"] = [_det(g) for g in go]
    r["grad_in"] = [_det(g) for g in gi]


def _pgrad(name, pn, par):
    r = _L["rec"].get(name)
    if BUSY[0] or r is None or par.grad is None:
        return
    r.setdefault("pgrad", {})["grad." + pn] = par.grad.detach().clone()


_O = {"snap": None}


def opt_pre(torch, opt, t, names):
    """Before optimizer step t: copy what the update is computed from (ND_DIFF_OPTCHECK)."""
    _O["snap"] = None
    if os.environ.get("ND_DIFF_OPTCHECK") != "1" or not in_window(t):
        return
    cap = int(float(os.environ.get("ND_DIFF_OPTCHECK_MAX", str(64 << 20))))
    picked, total = [], 0
    for gi, grp in enumerate(opt.param_groups):
        for p in grp["params"]:
            if p.grad is None or total + p.numel() > cap:
                continue
            picked.append((gi, p))
            total += p.numel()
    st = {}
    for gi, p in picked:
        s0 = opt.state.get(p, {})
        st[id(p)] = {k: (_local(v).detach().clone() if torch.is_tensor(v) else v) for k, v in s0.items()}
    # local shards (FSDP2 / TP DTensors): an elementwise optimizer's update of a shard is the shard of the update
    _O["snap"] = {"t": t, "params": [(gi, p, _local(p).detach().clone(), _local(p.grad).detach().clone(), st[id(p)])
                                     for gi, p in picked], "names": names}


def opt_post(torch, opt, out_dir):
    """After the step: the float64 for-loop reference of the same update, per parameter."""
    snap, _O["snap"] = _O["snap"], None
    if not snap:
        return
    BUSY[0] = True
    try:
        recs = []
        for gi, p, p0, g0, s0 in snap["params"]:
            import inspect
            accepted = inspect.signature(type(opt).__init__).parameters
            # only what the constructor takes: a group also holds internal keys (AdamW: decoupled_weight_decay)
            hp = {k: v for k, v in opt.param_groups[gi].items() if k != "params" and k in accepted}
            for k in ("foreach", "fused", "capturable", "differentiable"):
                if k in hp:
                    hp[k] = False
            q = torch.nn.Parameter(p0.double())
            ref = type(opt)([q], **hp)
            if s0:
                ref.state[q] = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else
                                    (v.clone() if torch.is_tensor(v) else v)) for k, v in s0.items()}
            q.grad = g0.double()
            ref.step()
            d_ref = (q.detach() - p0.double()).reshape(-1)
            d_act = (_local(p).detach().double() - p0.double()).reshape(-1)
            e = d_act - d_ref
            den = d_ref.norm().item()
            rel = e.norm().item() / den if den > 0 else (0.0 if e.norm().item() == 0 else float("inf"))
            name = "optim:" + snap["names"].get(id(p), "?")
            stride = max(1, -(-e.numel() // _CAP))
            nf = _origin(torch, d_act, d_ref, lambda: [p0, g0] + list(s0.values()))
            if nf is None:
                _L["errs"].setdefault((name, "update"), []).append(e[::stride].float().cpu())
            recs.append(dict({"step": snap["t"], "module": name, "result": "update", "rel": rel, "calls": 1,
                              "ref": "fp64-forloop"}, **({"nonfinite": nf} if nf else {})))
        _append(out_dir, recs)
    finally:
        BUSY[0] = False
    if snap["t"] == window()[1] - 1:
        _summary(out_dir, optim=True)


def set_step(t):
    _L["step"] = t
    _L["rec"] = {}


def check(torch, t, out_dir):
    """Before optimizer step t: recompute each recorded module call in float64 and compare."""
    if not in_window(t):
        return
    for name, r in _L["rec"].items():
        if "grad_out" not in r:
            continue
        m = _L["mods"][name]
        actual = {"out": r["out"]}
        for i, g in enumerate(r["grad_in"]):
            if g is not None:
                actual["grad_in%d" % i] = g
        if r["calls"] == 1:
            actual.update(r.get("pgrad", {}))
        try:
            ref, ref_dtype = _ref64(torch, m, r)
        except Exception as e:                                # noqa: BLE001
            _append(out_dir, [{"step": t, "module": name, "error": repr(e)[:300]}])
            _say("module check: the high-precision recompute of %s failed: %r" % (name, e))
            continue
        recs = []
        for k, v in actual.items():
            if k not in ref or v is None or ref[k] is None:
                continue
            e = (v.double() - ref[k]).reshape(-1)
            den, en = ref[k].norm().item(), e.norm().item()
            rel = en / den if den > 0 else (0.0 if en == 0 else float("inf"))
            stride = max(1, -(-e.numel() // _CAP))
            nf = _origin(torch, v, ref[k], lambda: list(r["inputs"]) + list(m.parameters())
                         + ([] if k == "out" else list(r["grad_out"])))
            if nf is None:                                    # a NaN has no direction: not in the consistency
                _L["errs"].setdefault((name, k), []).append(e[::stride].float().cpu())
            recs.append(dict({"step": t, "module": name, "result": k, "rel": rel, "calls": r["calls"], "ref": ref_dtype},
                             **({"nonfinite": nf} if nf else {})))
        _append(out_dir, recs)
        if name not in _L["saved"]:
            _L["saved"].add(name)
            try:
                _save_repro(torch, out_dir, name, m, r, ref, actual)
            except Exception as e:                            # noqa: BLE001
                part = _repro_path(out_dir, name)
                if os.path.exists(part):
                    os.remove(part)                          # a half-written file is not a reproducer
                _append(out_dir, [{"step": t, "module": name, "error": "reproducer not saved: %r" % e}])
                _say("module check: could not save the reproducer of %s: %r" % (name, e))
    if t == window()[1] - 1:
        _summary(out_dir)


def _opaque(v):
    """Objects a module may hold that cannot be copied or pickled -- a process group (Megatron / TransformerEngine
    modules keep their tensor-parallel group), a CUDA stream or event: shared by the copy, dropped from the reproducer."""
    t, mod = type(v).__name__, type(v).__module__ or ""
    return (t.endswith("ProcessGroup") or t in ("Stream", "Event", "Work", "AccumulateGrad")
            or mod.startswith("torch._C._distributed") or mod == "torch._C._functions"
            or (mod.startswith("torch") and t.endswith("Backward0")))            # autograd nodes


def _opaque_types():
    try:
        import torch._C._distributed_c10d as c10d
    except Exception:                                         # noqa: BLE001
        return []
    return [v for v in vars(c10d).values() if isinstance(v, type)
            and (v.__name__.endswith("ProcessGroup") or v.__name__.startswith("ProcessGroup") or v.__name__ == "Work")]


_ATOM = (str, bytes, int, float, bool, complex, type(None))


def _memo(m):
    """A deepcopy memo under which the copy owns its submodules and tensors (parameters, buffers, a parameter's
    tensor attributes such as Megatron's main_grad -- a fused wgrad of the recompute must not land in the run's
    buffer) and SHARES every other object the modules or their parameters hold: configs, process groups, autograd
    nodes, helper objects -- which a framework module (Megatron / TransformerEngine) keeps and which cannot be
    copied (2026-12-17: ProcessGroup, AccumulateGrad)."""
    import torch
    memo = {}

    def share(v, depth):
        if isinstance(v, _ATOM) or torch.is_tensor(v) or isinstance(v, torch.nn.Module):
            return
        if isinstance(v, (dict, list, tuple, set, frozenset)):
            if depth < 4:
                for x in list(v.values() if isinstance(v, dict) else v):
                    share(x, depth + 1)
            return
        memo[id(v)] = v
    for sub in m.modules():
        for k, v in vars(sub).items():
            if k not in ("_parameters", "_buffers", "_modules"):
                share(v, 0)
        for t in list(sub._parameters.values()) + list(sub._buffers.values()):
            for v in (vars(t).values() if t is not None and hasattr(t, "__dict__") else ()):
                share(v, 0)
    return memo


def _bare(m):
    """A deep copy of the module without hooks (ours are lambdas: they would fire again, and cannot be pickled)."""
    disp = copy._deepcopy_dispatch                            # process groups: shared by the copy, not copied
    added = [t for t in _opaque_types() if t not in disp]
    for t in added:
        disp[t] = lambda x, memo: x
    try:
        c = copy.deepcopy(m, _memo(m))
    finally:
        for t in added:
            disp.pop(t, None)
    for sub in c.modules():
        for d in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks",
                  "_forward_hooks_with_kwargs", "_forward_pre_hooks_with_kwargs", "_forward_hooks_always_called"):
            if isinstance(getattr(sub, d, None), dict):
                getattr(sub, d).clear()
    return c


def _ref64(torch, m, r):
    """The call again in float64 (autocast and TE's fp8 / fp4 autocast off) -> (results, "fp64"); a module that
    refuses float64 (TransformerEngine's) in float32 -> (results, "fp32")."""
    last = None
    orig = dict(m.named_parameters())
    for dt, tag in ((torch.float64, "fp64"), (torch.float32, "fp32")):
        BUSY[0] = True
        try:
            mh = _bare(m).to(dt)
            # a Parameter's copy / dtype conversion drops its Python attributes -- Megatron's main_grad, which TE's
            # fused wgrad accumulation writes: the original's, tensors as fresh zeros (never the run's grad buffer)
            for pn, p in mh.named_parameters():
                for k, v in vars(orig[pn]).items() if pn in orig and hasattr(orig[pn], "__dict__") else ():
                    if not hasattr(p, k):
                        setattr(p, k, torch.zeros(v.shape, dtype=v.dtype, device=p.device) if torch.is_tensor(v) else v)
            ins = [x.detach().to(dt).requires_grad_(True) if torch.is_tensor(x) and x.is_floating_point() else x
                   for x in r["inputs"]]
            dev = r["autocast"][2]
            with torch.enable_grad(), torch.autocast(dev, enabled=False):
                out = mh(*ins)
                o = out[0] if isinstance(out, (tuple, list)) else out
                torch.autograd.backward(o, r["grad_out"][0].to(dt))
            ref = {"out": o.detach().double()}
            for i, x in enumerate(ins):
                if torch.is_tensor(x) and x.requires_grad and x.grad is not None:
                    ref["grad_in%d" % i] = x.grad.detach().double()
            for pn, p in mh.named_parameters():
                if p.grad is not None:
                    ref["grad." + pn] = p.grad.detach().double()
            return ref, tag
        except Exception as e:                                # noqa: BLE001
            last = e
        finally:
            BUSY[0] = False
    raise last


def _append(out_dir, recs):
    if _L["file"] is None:
        os.makedirs(out_dir, exist_ok=True)
        r = _rank()               # every rank its own file (rank 0: modcheck.jsonl), as the telemetry
        _L["file"] = open(os.path.join(out_dir, "modcheck.jsonl" if r == 0 else "modcheck.r%d.jsonl" % r), "a")
    for rc in recs:
        _L["file"].write(json.dumps(rc) + "\n")
    _L["file"].flush()


def _summary(out_dir, optim=False):
    """Per result, the window's error consistency; the module check's results, or (optim=True) the optimizer's."""
    recs = []
    for (name, k), es in _L["errs"].items():
        if name.startswith("optim:") != optim:
            continue
        cos = []
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                a, b = es[i], es[j]
                if a.numel() == b.numel():
                    na, nb = a.norm().item(), b.norm().item()
                    if na > 0 and nb > 0:
                        cos.append(float((a @ b).item() / (na * nb)))
        recs.append({"summary": True, "module": name, "result": k, "steps": len(es),
                     "consistency": sum(cos) / len(cos) if cos else None})
    _append(out_dir, recs)


def _picklable(m):
    """Local functions a module keeps cannot be pickled -- TransformerEngine's init_method closure, used only at
    construction, sits on the module and on its weight Parameters' Python attributes: set to None on this copy
    (in attributes of the modules, their tensors and the objects they hold, and inside dicts / lists) so the module
    can be saved as the reproducer."""
    import functools
    import types
    seen = set()

    def local(v):
        f = v.func if isinstance(v, functools.partial) else v
        return isinstance(f, types.FunctionType) and "<locals>" in getattr(f, "__qualname__", "")

    def scrub(v, depth):
        if local(v) or _opaque(v):
            return None
        if depth > 5 or id(v) in seen or isinstance(v, (str, bytes, int, float, bool, type, types.ModuleType)):
            return v
        seen.add(id(v))
        if isinstance(v, dict):
            for k in list(v):
                v[k] = scrub(v[k], depth + 1)
        elif isinstance(v, list):
            v[:] = [scrub(x, depth + 1) for x in v]
        else:
            d = getattr(v, "__dict__", None)              # modules, Parameters' Python attributes, helper objects
            if isinstance(d, dict):
                for k in list(d):
                    nv = scrub(d[k], depth + 1)
                    if nv is not d[k]:
                        try:
                            setattr(v, k, nv)
                        except Exception:                    # noqa: BLE001
                            d[k] = nv
        return v

    scrub(m, 0)
    return m


def _repro_path(out_dir, name):
    safe = re.sub(r"[^\w.-]", "_", name)
    return os.path.join(out_dir, "modcheck_%s%s.pt" % (safe, "" if _rank() == 0 else ".r%d" % _rank()))


def _save_repro(torch, out_dir, name, m, r, ref, actual):
    path = _repro_path(out_dir, name)
    import inspect
    try:
        mfile = inspect.getsourcefile(type(m))
    except (TypeError, OSError):
        mfile = None
    import functools
    import pickle
    import types

    class _Pickler(pickle.Pickler):                           # a process group deep in the module -> None
        def reducer_override(self, obj):                      # ... and a local function / lambda (a hook's)
            local = isinstance(obj, types.FunctionType) and "<locals>" in getattr(obj, "__qualname__", "")
            # a method bound to an object (Megatron's config.grad_sync_func = the DDP model's, grad_scale_func = the
            # optimizer's): it would pickle the whole model, optimizer and buffers into the reproducer (218 MB for a
            # 512 x 512 linear, 2026-12-17)
            f = obj.func if isinstance(obj, functools.partial) else obj
            bound = isinstance(f, types.MethodType) and not isinstance(f.__self__, type)
            return (type(None), ()) if local or bound or _opaque(obj) else NotImplemented
    pm = types.SimpleNamespace(Pickler=_Pickler, Unpickler=pickle.Unpickler, dump=pickle.dump, load=pickle.load,
                               __name__="pickle")
    torch.save({"module_name": name, "module": _picklable(_bare(m).cpu()),
                "module_class": "%s.%s" % (type(m).__module__, type(m).__qualname__), "module_file": mfile, "inputs": [x.cpu() if torch.is_tensor(x) else x
                                                                                   for x in r["inputs"]],
                "grad_out": r["grad_out"][0].cpu(), "autocast": (r["autocast"][0], r["autocast"][1]),
                "te_recipe": r.get("te_recipe"),
                "device": r["autocast"][2], "ref64": {k: v.cpu() for k, v in ref.items()},
                "actual": {k: v.cpu() for k, v in actual.items()}, "calls": r["calls"]}, path, pickle_module=pm)
    try:   # the run's command line: a replay re-runs the script's set-up (globals its forward reads) under it
        import json as _json
        import sys as _sys
        with open(path + ".argv", "w") as f:
            _json.dump(list(_sys.argv), f)
    except Exception:                                         # noqa: BLE001
        pass
    _say("module check: reproducer %s" % path)
