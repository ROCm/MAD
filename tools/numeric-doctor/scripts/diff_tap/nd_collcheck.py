# debug-numeric convergence mode: the COLLECTIVE CHECK and the DATA FINGERPRINT of the diff tap (several ranks) --
# installed by nd_train_tap.py when torch is imported; no model edit (`step4-lockstep.md`, `step4-distributed.md`).
#
# COLLECTIVE CHECK (ND_DIFF_COLLCHECK=1, in the lockstep window -- ND_DIFF_LOCKSTEP_FROM / _STEPS, also without
# lockstep): every torch.distributed all_reduce, reduce_scatter_tensor / _single and all_gather_into_tensor / _single
# call (FSDP2's gradient reduce-scatter and parameter all-gather, a hand-written all-reduce), and DDP's bucket all-reduce (a comm
# hook, registered when DistributedDataParallel is built), records on each rank K random-sign projections of its
# input and of its output: <out>/collcheck.jsonl (rank 0) / collcheck.r<rank>.jsonl. The signs are seeded by the
# call's sequence number and length -- the same on every rank, every arm -- and a projection is linear, so a
# correct SUM all-reduce has out = sum of the ranks' in (per projection), a reduce-scatter's rank-r output the sum
# of the ranks' chunk r, an all-gather's chunk c rank c's input: scripts/collcheck_compare.py checks that offline,
# without copying a tensor between ranks. Calls over ND_DIFF_COLLCHECK_MAX elements (64M) are recorded as skipped.
# Async calls are waited for in the window (the timing changes there; the values do not).
#
# DATA FINGERPRINT (with ND_DIFF_TELEMETRY): the first integer tensor a step's first module call receives (the batch
# of token ids), hashed -- {"step", "kind": "data", "fp"} in the telemetry file: ranks of one data-parallel group
# must see different batches (telemetry_compare.py --replicas).
import hashlib
import json
import os

import nd_lockstep

_C = {"seq": {}, "file": None, "data_step": -1}
_K = 4
_MAX = int(float(os.environ.get("ND_DIFF_COLLCHECK_MAX", str(64 << 20))))


def _say(msg):
    print("[diff-tap] " + msg, flush=True)


def _rank():
    return int(os.environ.get("RANK", "0") or 0)


def _active():
    return nd_lockstep.in_window(nd_lockstep._L.get("step", -1)) and not nd_lockstep.BUSY[0]


def _next_seq(dist, group):
    """The call's number within its process group: every member counts the same calls (a per-rank counter paired
    one pipeline stage's all-reduce with another stage's, 2026-12-17)."""
    key = tuple(_ranks(dist, group))
    _C["seq"][key] = _C["seq"].get(key, 0) + 1
    return _C["seq"][key]


def _coalescing(dist, group):
    """Inside torch.distributed's coalescing manager a call is only queued (an IllegalWork comes back, nothing has run
    yet): it cannot be waited for or read -- recorded as skipped (Megatron's grad sync, 2026-12-17)."""
    try:
        from torch.distributed.distributed_c10d import _world, _get_default_group
        return (group if group is not None else _get_default_group()) in _world.pg_coalesce_state
    except Exception:                                         # noqa: BLE001
        return False


def _signs(torch, seq, n, device):
    g = torch.Generator(device=device)
    g.manual_seed((seq * 1000003 + n) & 0x7fffffffffff)
    return torch.randint(0, 2, (_K, n), generator=g, device=device, dtype=torch.int8).float().mul_(2).sub_(1)


def _proj(torch, r, x):
    return (r * x.detach().reshape(-1).float()).sum(dim=1).double().tolist()


def _write(rec):
    if _C["file"] is None:
        d = os.environ.get("ND_DIFF_OUT", ".")
        os.makedirs(d, exist_ok=True)
        r = _rank()
        _C["file"] = open(os.path.join(d, "collcheck.jsonl" if r == 0 else "collcheck.r%d.jsonl" % r), "a")
    _C["file"].write(json.dumps(rec) + "\n")
    _C["file"].flush()


def _ranks(dist, group):
    try:
        return list(dist.get_process_group_ranks(group if group is not None else dist.group.WORLD))
    except Exception:                                         # noqa: BLE001
        return list(range(dist.get_world_size()))


def _base(op, seq, group_ranks, x, red=None):
    return {"step": nd_lockstep._L.get("step", -1), "seq": seq, "op": op, "red": red, "group": group_ranks,
            "rank": _rank(), "dtype": str(x.dtype).replace("torch.", ""), "n": x.numel()}


def install(torch):
    if os.environ.get("ND_DIFF_COLLCHECK") != "1":
        return
    import torch.distributed as dist
    o_ar = dist.all_reduce

    def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        if not _active():
            return o_ar(tensor, op=op, group=group, async_op=async_op)
        seq, n = _next_seq(dist, group), tensor.numel()
        if n > _MAX or _coalescing(dist, group):
            _write(dict(_base("all_reduce", seq, _ranks(dist, group), tensor, str(op)), skipped=True))
            return o_ar(tensor, op=op, group=group, async_op=async_op)
        r = _signs(torch, seq, n, tensor.device)
        before = _proj(torch, r, tensor)
        w = o_ar(tensor, op=op, group=group, async_op=async_op)
        if async_op and w is not None:
            w.wait()
        _write(dict(_base("all_reduce", seq, _ranks(dist, group), tensor, str(op)), inp=before, out=_proj(torch, r, tensor)))
        return w

    def make_rs(orig):
        def reduce_scatter(output, input, op=dist.ReduceOp.SUM, group=None, async_op=False):
            if not _active():
                return orig(output, input, op=op, group=group, async_op=async_op)
            seq, n = _next_seq(dist, group), output.numel()
            if input.numel() > _MAX or _coalescing(dist, group):
                _write(dict(_base("reduce_scatter", seq, _ranks(dist, group), input, str(op)), skipped=True))
                return orig(output, input, op=op, group=group, async_op=async_op)
            r = _signs(torch, seq, n, input.device)
            flat = input.detach().reshape(-1)
            chunks = [_proj(torch, r, flat[c * n:(c + 1) * n]) for c in range(flat.numel() // n)]
            w = orig(output, input, op=op, group=group, async_op=async_op)
            if async_op and w is not None:
                w.wait()
            _write(dict(_base("reduce_scatter", seq, _ranks(dist, group), input, str(op)), inp_chunks=chunks,
                        out=_proj(torch, r, output)))
            return w
        return reduce_scatter

    def make_ag(orig):
        def all_gather(output_tensor, input_tensor, group=None, async_op=False):
            if not _active():
                return orig(output_tensor, input_tensor, group=group, async_op=async_op)
            seq, n = _next_seq(dist, group), input_tensor.numel()
            if output_tensor.numel() > _MAX or _coalescing(dist, group):
                _write(dict(_base("all_gather", seq, _ranks(dist, group), input_tensor), skipped=True))
                return orig(output_tensor, input_tensor, group=group, async_op=async_op)
            r = _signs(torch, seq, n, input_tensor.device)
            inp = _proj(torch, r, input_tensor)
            w = orig(output_tensor, input_tensor, group=group, async_op=async_op)
            if async_op and w is not None:
                w.wait()
            flat = output_tensor.detach().reshape(-1)
            _write(dict(_base("all_gather", seq, _ranks(dist, group), input_tensor), inp=inp,
                        out_chunks=[_proj(torch, r, flat[c * n:(c + 1) * n]) for c in range(flat.numel() // n)]))
            return w
        return all_gather

    dist.all_reduce = all_reduce
    # FSDP2 (torch >= 2.13) calls the *_single forms; FSDP2 before it and hand-written code the *_tensor ones
    for name, make in (("reduce_scatter_tensor", make_rs), ("reduce_scatter_single", make_rs),
                       ("all_gather_into_tensor", make_ag), ("all_gather_single", make_ag)):
        if hasattr(dist, name):
            setattr(dist, name, make(getattr(dist, name)))

    # DDP all-reduces its gradient buckets from C++: a comm hook (the default one's arithmetic: divide by the world
    # size, all-reduce SUM) that also records
    try:
        from torch.nn.parallel import DistributedDataParallel as DDP
        oinit = DDP.__init__

        def __init__(self, *a, **kw):
            oinit(self, *a, **kw)

            def hook(state, bucket):
                t = bucket.buffer()
                t.div_(dist.get_world_size())
                rec = None
                if _active():
                    seq, n = _next_seq(dist, None), t.numel()
                    if n <= _MAX:
                        r = _signs(torch, seq, n, t.device)
                        rec = (dict(_base("all_reduce", seq, _ranks(dist, None), t, "ReduceOp.SUM"), inp=_proj(torch, r, t),
                                    via="ddp"), r)
                fut = o_ar(t, async_op=True).get_future()

                def done(f):
                    out = f.value()[0]
                    if rec is not None:
                        d, r = rec
                        d["out"] = _proj(torch, r, out)
                        _write(d)
                    return out
                return fut.then(done)
            self.register_comm_hook(None, hook)
        DDP.__init__ = __init__
    except Exception as e:                                    # noqa: BLE001
        _say("collective check: no DDP hook (%r)" % e)
    _say("collective check on: all_reduce, reduce_scatter, all_gather (tensor / single), DDP buckets (window %d-%d)"
         % (nd_lockstep.window()[0], nd_lockstep.window()[1] - 1))


def data_fingerprint(torch, args, step):
    """The step's first module call: hash its first integer tensor (the batch's ids) once per step."""
    if _C["data_step"] == step:
        return None
    for x in args:
        if torch.is_tensor(x) and not x.is_floating_point() and x.numel() > 0:
            _C["data_step"] = step
            h = hashlib.sha1(x.detach().reshape(-1)[:65536].cpu().numpy().tobytes()).hexdigest()[:16]
            return {"step": step, "kind": "data", "fp": h}
    return None
