#!/usr/bin/env python3
"""Replay a module-check reproducer without the model (debug-numeric convergence mode, `step4-lockstep.md`).

    python3 scripts/modcheck_replay.py <modcheck_<module>.pt> [--iters 20] [--device cuda]
                                       [--contend none|side-stream|process] [--contend-with CMD]

The file (written by scripts/diff_tap/nd_lockstep.py at the lockstep window's first step) holds one call of one
module: the module itself (its class must be importable here: the model's own image), its inputs, the gradient
its output received, the autocast state of the run (torch's and TransformerEngine's fp8 / fp4 recipe), and the
float64 (TE modules: float32) results of the same call. The replay runs the call -- forward under the run's
autocast, backward with that gradient -- `--iters` times on the device and judges EACH iteration's results (out,
grad_in<i>, grad.<param>) against the float64 ones: an intermittent fault (a race that fires in 1 call of 8) is
one bad iteration, which a median over iterations hides.

CONTENTION (--contend): a fault that needs other GPU work beside it (a kernel racing work on another
stream: 2026-12-16, 0/100 alone, 13/100 beside a data loader's stream) never shows in a solo
replay however many iterations run. side-stream: a thread of this process loops a memory-bound elementwise load
(64M floats, mul/exp/log -- the shape of a data loader rendering batches on its own CUDA stream) on its own
stream for the whole replay; process: a second process on the same device loops the same load (a co-tenant job;
started first, the replay waits until the device shows its memory); --contend-with CMD: that shell command as the
co-tenant instead (the model itself, a hogger). Run the same --contend in the good configuration: CLEAN there.

SWITCHES: a configuration switch given in the environment applies to the replay as it applied to the model run:
ND_DIFF_AUTOCAST=0 (the call without autocast: the module's own dtype), ND_DIFF_TF32=0, ND_DIFF_DETERMINISTIC=1,
ND_DIFF_SDPA=math, ND_DIFF_TE_FP8=0; library variables (TORCH_BLAS_PREFER_HIPBLASLT, HIPBLASLT_*, TENSILE_*, ...)
reach the libraries as they are. A switch that has no meaning for one module call (ND_DIFF_OPTIM, ND_VLLM_*, ...)
prints `MODCHECK_REPLAY_SWITCH=NOT_APPLICABLE <VAR>=<v>` and the result line carries switch=not-applicable: a
CLEAN switched replay then proves nothing.

Per result (out, grad_in<i>, grad.<param>):
  MODCHECK_REPLAY result=<r> rel=<median> min=<..> max=<..> bad=<k>/<N> identical=<n>/<N> capture=<rel in the model
                  run> consistency=<mean cosine of each iteration's error with the first's> maxabs=<worst |err|>
                  worst_idx=<flat indices of the worst elements of the worst iteration>
and per bad iteration `MODCHECK_REPLAY_ITER i=<n> <result>=<rel> ...`. --results R[,R]: the verdict counts only
those results (a module with several kernels, swept one kernel at a time: score the result it produces). Last line:
  MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> bad=<k>/<N> worst=<rel> result=<r> floor=<..> module=<m> contend=<c> ...

An iteration is bad when one of its results is off the float64 reference by more than the result's floor:
--floor (default by the run's autocast dtype: bf16 0.02, fp16 / fp32 0.005; with --ref-rel: --ratio x that rel, a
number from a replay in the good configuration) -- or by more than --ratio x the result's best iteration and
--floor / 10 (a race's small hit: 0.0076 where the call's rounding is 0.0019). WRONG when any iteration is bad.
OP CAPSULES (opcheck_<op>_<i>.pt, scripts/diff_tap/nd_opcheck.py: one GEMM-family call outside every module) are
replayed by scripts/op_replay.py (same arguments, same output lines; judged on the op check's float64 rows, an out=
tensor NaN-filled before each call unless --no-poison).

Memory: per iteration only scalars are kept (rel, max |err|, count of elements off by more than floor x max|ref|,
the worst few elements of the worst iteration), plus the first iteration's results (bitwise identity, consistency).
"""
import argparse
import os
import sys
import threading
import time

# switches this replay applies itself (nd_train_tap.py / sitecustomize.py read them in a model run)
APPLIED = {"ND_DIFF_AUTOCAST": "0", "ND_DIFF_TF32": "0", "ND_DIFF_DETERMINISTIC": "1", "ND_DIFF_SDPA": "math",
           "ND_DIFF_TE_FP8": "0"}
# switch variables with no meaning for one module call
NOT_APPLICABLE = ("ND_DIFF_OPTIM", "ND_VLLM_", "ND_SGLANG_")
FLOORS = {"bfloat16": 0.02, "float16": 0.005}
LOAD_ELEMS = 64 << 20


# calls that set a process up, run whatever object they are called on (`torch.manual_seed(...)`)
SETUP_CALLS = ("manual_seed", "seed", "set_default_dtype", "set_default_device", "set_float32_matmul_precision",
               "use_deterministic_algorithms", "filterwarnings", "simplefilter")


def _setup_nodes(tree):
    """The top-level statements a forward may need: imports and definitions, the assignments whose names a
    definition reads (args, a compiled function, a config dict) and what those read in turn, a method call on such
    an object (`p.add_argument(...)`), an assignment into a module's settings (`torch.backends....allow_tf32 = x`) and
    the SETUP_CALLS. Never a loop, a __main__ block, a call of a plain name (`main()`), nor an assignment or a call
    nothing reads: a script without a main guard would train (`trainer.train()`), start its loader thread
    (`data = Loader(...)`, 2026-12-19) or join a process group inside the replay."""
    import ast

    def loads(node):
        return {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}

    def root(e):
        while isinstance(e, (ast.Attribute, ast.Subscript, ast.Call, ast.Starred)):
            e = e.func if isinstance(e, ast.Call) else e.value
        return e.id if isinstance(e, ast.Name) else None

    def bound(t):              # (names an assignment binds, roots of the objects it assigns into)
        if isinstance(t, ast.Name):
            return {t.id}, set()
        if isinstance(t, (ast.Tuple, ast.List)):
            out = [bound(x) for x in t.elts]
            return set().union(*(a for a, _ in out)), set().union(*(b for _, b in out))
        return set(), {root(t)} - {None}

    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def free(d):               # the globals a definition reads: not its parameters, not its locals
        if isinstance(d, ast.ClassDef):
            out = set().union(*(loads(x) for x in d.bases + d.keywords + d.decorator_list))
            for b in d.body:
                out |= free(b) if isinstance(b, defs) else loads(b)
            return out
        a = d.args
        local = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x}
        local |= {x.id for x in ast.walk(d) if isinstance(x, ast.Name) and not isinstance(x.ctx, ast.Load)}
        local -= {g for x in ast.walk(d) if isinstance(x, (ast.Global, ast.Nonlocal)) for g in x.names}
        head = set().union(*(loads(x) for x in a.defaults + [k for k in a.kw_defaults if k] + d.decorator_list))
        return (set().union(*(loads(x) for x in d.body)) - local) | head
    imports = {(a.asname or a.name).split(".")[0] for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
               for a in n.names}
    need = set().union(*(free(n) for n in tree.body if isinstance(n, defs)))
    kept = {id(n) for n in tree.body if isinstance(n, defs + (ast.Import, ast.ImportFrom))}
    grew = True
    while grew:
        grew = False
        for n in tree.body:
            if id(n) in kept:
                continue
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                names, into = set(), set()
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    a, b = bound(t)
                    names, into = names | a, into | b
                keep = (names & need) or (into & (need | imports))
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute):
                r = root(n.value.func)
                keep = n.value.func.attr in SETUP_CALLS or (r in need and r not in imports)
            else:
                keep = False
            if keep:
                kept.add(id(n))
                need |= loads(n)
                grew = True
    return [n for n in tree.body if id(n) in kept]


def _model_src(capsule):
    """A module class defined in the training script pickles as __main__.<Class>: its file is model_src/<file>.py
    beside capsule/ (a package) or beside the capsule's dir (a probe). Its set-up statements run one by one under
    the run's own command line (<capsule>.argv), each failure skipped, and __main__ gets its names -- so the capsule
    unpickles and the forward finds the globals it reads (2026-12-17: `args.attn`, a compiled `flex`)."""
    import ast
    import glob
    import json
    import types
    import __main__
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(capsule))), "model_src")
    try:
        argv = json.load(open(capsule + ".argv"))
    except (OSError, ValueError):
        argv = None
    for f in sorted(glob.glob(os.path.join(d, "*.py"))):
        try:
            tree = ast.parse(open(f).read(), f)
        except SyntaxError:
            continue
        mod = types.ModuleType("nd_model_src_" + os.path.basename(f)[:-3])
        mod.__file__ = f
        sys.modules[mod.__name__] = mod       # torch.compile re-imports a function's module by name
        saved = sys.argv
        sys.argv = [f] + (list(argv[1:]) if argv else [])
        sys.path.insert(0, d)
        try:
            for node in _setup_nodes(tree):
                try:
                    exec(compile(ast.Module(body=[node], type_ignores=[]), f, "exec"), mod.__dict__)  # nosec B102
                except (Exception, SystemExit):           # noqa: BLE001 -- a step that needs the data / the loop
                    pass
        finally:
            sys.argv = saved
            sys.path.remove(d)
        for k, v in vars(mod).items():
            if not k.startswith("__") and not hasattr(__main__, k):
                setattr(__main__, k, v)


def _topk(torch, a, k, chunk=1 << 30):
    """topk of a 1-d tensor of any size: torch's topk refuses more than 2^31 elements (2026-12-17: a 12.9e9-element
    activation crashed the replay) -- the top k of each chunk, then of those."""
    if a.numel() <= chunk:
        return a.topk(k)
    vals, idx = [], []
    for s0 in range(0, a.numel(), chunk):
        v, i = a[s0:s0 + chunk].topk(min(k, a[s0:s0 + chunk].numel()))
        vals.append(v)
        idx.append(i + s0)
    v, j = torch.cat(vals).topk(k)
    return v, torch.cat(idx)[j]


def _te_autocast(recipe):
    """TransformerEngine's fp8 / fp4 autocast with the run's recipe (None: no-op)."""
    import contextlib
    if recipe is None:
        return contextlib.nullcontext()
    import transformer_engine.pytorch as te
    if hasattr(te, "fp8_autocast"):
        return te.fp8_autocast(enabled=True, fp8_recipe=recipe)
    return te.autocast(enabled=True, recipe=recipe)


def switches(environ=None):
    """-> (applied {var: value}, not_applicable [var=value]) from the environment."""
    env = os.environ if environ is None else environ
    applied = {k: env[k] for k, v in APPLIED.items() if env.get(k) == v}
    na = ["%s=%s" % (k, v) for k, v in sorted(env.items()) if k.startswith(NOT_APPLICABLE) and v]
    return applied, na


def apply_switches(torch, rec, applied):
    """The torch-level switches, as the tap applies them in a model run; changes rec's autocast / TE recipe."""
    if "ND_DIFF_AUTOCAST" in applied:
        rec["autocast"] = (False, rec["autocast"][1])
        print("MODCHECK_REPLAY switch autocast off (ND_DIFF_AUTOCAST=0): the call in the module's own dtype")
    if "ND_DIFF_TE_FP8" in applied and rec.get("te_recipe") is not None:
        rec["te_recipe"] = None
        print("MODCHECK_REPLAY switch TransformerEngine fp8 / fp4 autocast off (ND_DIFF_TE_FP8=0)")
    if "ND_DIFF_TF32" in applied:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        print("MODCHECK_REPLAY switch TF32 off (ND_DIFF_TF32=0)")
    if "ND_DIFF_DETERMINISTIC" in applied:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("MODCHECK_REPLAY switch deterministic algorithms on (ND_DIFF_DETERMINISTIC=1)")
    if "ND_DIFF_SDPA" in applied:
        for f in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
            if hasattr(torch.backends.cuda, f):
                getattr(torch.backends.cuda, f)(False)
        print("MODCHECK_REPLAY switch SDPA -> math only (ND_DIFF_SDPA=math)")


def _op():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import op_replay
    return op_replay


def is_op(rec):
    return isinstance(rec, dict) and rec.get("kind") == "op"


def prepare(torch, rec, dev):
    """The call's module, inputs and grad_output on the device, once (not per iteration)."""
    if is_op(rec):
        return _op().prepare(torch, rec, dev)
    m = rec["module"].to(dev)
    def _dev(x):
        if torch.is_tensor(x):
            return x.to(dev)
        if hasattr(x, "to") and callable(x.to) and not isinstance(x, type):
            try:                     # an object holding tensors -- a BlockMask (flex attention), a packed batch
                return x.to(dev)
            except Exception:        # noqa: BLE001
                return x
        return x
    ins = [_dev(x) for x in rec["inputs"]]
    if not rec["autocast"][0]:
        # autocast off (ND_DIFF_AUTOCAST=0): floating inputs in the module's dtype, as the model run would feed them
        pdt = next((p.dtype for p in m.parameters() if p.is_floating_point()), None)
        if pdt is not None:
            ins = [x.to(pdt) if torch.is_tensor(x) and x.is_floating_point() else x for x in ins]
    return m, ins, rec["grad_out"].to(dev)


def run(torch, rec, dev, prep=None):
    if is_op(rec):
        return _op().run(torch, rec, dev, prep)
    m, ins0, gout = prep or prepare(torch, rec, dev)
    m.zero_grad(set_to_none=True)          # every iteration starts clean: parameter gradients accumulate
    ins = [x.detach().requires_grad_(True) if torch.is_tensor(x) and x.is_floating_point() else x for x in ins0]
    enabled, dtype = rec["autocast"][:2]
    with torch.autocast(dev, dtype=dtype, enabled=enabled), _te_autocast(rec.get("te_recipe")):
        out = m(*ins)
    o = out[0] if isinstance(out, (tuple, list)) else out
    torch.autograd.backward(o, gout.to(o.dtype) if gout.dtype != o.dtype else gout)
    res = {"out": o.detach()}
    for i, x in enumerate(ins):
        if torch.is_tensor(x) and x.requires_grad and x.grad is not None:
            res["grad_in%d" % i] = x.grad.detach()
    for pn, p in m.named_parameters():
        if p.grad is not None:
            res["grad." + pn] = p.grad.detach()
    return res


# ---- contention -------------------------------------------------------------------------------------------

def _load_loop(torch, x, stop, started=None):
    """Memory-bound elementwise sweeps over x, one at a time (a loader rendering batches)."""
    while not stop.is_set():
        x.mul_(1.0001).exp_().log_()
        torch.cuda.current_stream().synchronize()
        if started is not None:
            started.set()


class Contention:
    """--contend side-stream | process, --contend-with CMD: GPU work beside the replay, started before it."""

    def __init__(self, torch, kind, dev, cmd=None, warmup=120.0):
        self.torch, self.kind, self.dev, self.cmd, self.warmup = torch, kind, dev, cmd, warmup
        self.stop, self.thread, self.proc, self.ok = threading.Event(), None, None, True

    def __enter__(self):
        torch = self.torch
        if self.kind == "none" and not self.cmd:
            return self
        if not str(self.dev).startswith("cuda"):
            print("MODCHECK_REPLAY contend=%s: no GPU (device %s) -- replaying alone" % (self.kind, self.dev))
            self.ok = False
            return self
        if self.kind == "side-stream":
            s = torch.cuda.Stream(device=self.dev)
            with torch.cuda.stream(s):
                x = torch.ones(LOAD_ELEMS, device=self.dev)
            torch.cuda.synchronize()
            started = threading.Event()

            def body():
                with torch.cuda.stream(s):
                    _load_loop(torch, x, self.stop, started)
            self.thread = threading.Thread(target=body, daemon=True)
            self.thread.start()
            self.ok = started.wait(self.warmup)
            print("MODCHECK_REPLAY contend=side-stream: a thread loops an elementwise load (%dM floats) on its own "
                  "stream%s" % (LOAD_ELEMS >> 20, "" if self.ok else " -- NEVER STARTED"))
            return self
        import atexit
        import subprocess
        before = torch.cuda.mem_get_info()[0]
        if self.cmd:
            argv, shell, what = self.cmd, True, "the command %r" % self.cmd
        else:
            argv, shell, what = [sys.executable, os.path.abspath(__file__), "--load-process", "--device",
                                 str(self.dev)], False, \
                "a process looping an elementwise load (%dM floats)" % (LOAD_ELEMS >> 20)
        self.proc = subprocess.Popen(argv, shell=shell, start_new_session=True,  # nosec B602 # the user's --contend-with
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(self._kill)
        deadline, self.ok = time.time() + self.warmup, False
        while time.time() < deadline and self.proc.poll() is None:
            if before - torch.cuda.mem_get_info()[0] > (256 << 20):       # someone else is really on the device
                self.ok = True
                break
            time.sleep(0.5)
        print("MODCHECK_REPLAY contend=%s: co-tenant %s%s" % (
            "process" if not self.cmd else "command", what,
            "" if self.ok else " -- NEVER LOADED THE DEVICE (exited or > %.0f s)" % self.warmup))
        if self.ok:
            time.sleep(2.0)                                            # past its allocation: into the load loop
        return self

    def _kill(self):
        import signal
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except Exception:                                          # noqa: BLE001
                self.proc.kill()
            self.proc.wait()

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=60)
        self._kill()
        return False

    def label(self):
        if self.cmd:
            return "command" if self.ok else "command-failed"
        return self.kind if self.ok or self.kind == "none" else self.kind + "-failed"


def module_src(path):
    """--module-src: `MODSRC <module_file> <module_class>` from a capsule whose module class does not import here
    (a class defined in the training script: the very case model_src/ exists for) -- missing classes load as
    stubs, so the capsule's own fields can be read."""
    import pickle
    import types
    import torch

    class Unpickler(pickle.Unpickler):
        def find_class(self, mod, name):
            try:
                return super().find_class(mod, name)
            except Exception:                                          # noqa: BLE001
                return type(name, (), {"__setstate__": lambda self, st: None, "__module__": mod})
    pm = types.SimpleNamespace(Unpickler=Unpickler, load=pickle.load, __name__="pickle")
    r = torch.load(path, map_location="cpu", weights_only=False, pickle_module=pm)  # nosec B614 # our own capsule
    print("MODSRC %s %s" % (r.get("module_file") or "-", r.get("module_class") or "-"))


def load_process(dev):
    """--load-process: the co-tenant of --contend process (until killed)."""
    import torch
    x = torch.ones(LOAD_ELEMS, device=dev or "cuda")
    _load_loop(torch, x, threading.Event())


# ---- judging ------------------------------------------------------------------------------------------------

class Stat:
    """One result's per-iteration scalars, judged against its float64 reference, on the device."""

    def __init__(self, torch, ref, dev, cap, topk=4):
        self.torch, self.topk = torch, topk
        try:
            self.ref = ref.to(dev, torch.float64)
        except RuntimeError:                                           # no room on the device: judge on the host
            self.ref = ref.to(torch.float64)
        self.den = self.ref.norm().item() or 1e-30
        self.amax = self.ref.abs().max().item() if self.ref.numel() else 0.0
        self.caprel = float("nan") if cap is None else \
            (cap.to(self.ref.device, torch.float64) - self.ref).norm().item() / self.den
        self.first, self.e0n = None, None
        self.rels, self.maxabs, self.nbad, self.ident, self.cos = [], [], [], [], []
        self.worst_idx = []

    def add(self, v, elem_tol):
        torch = self.torch
        v = v.to(self.ref.device)
        e = v.double() - self.ref
        e = e.reshape(-1)
        a = e.abs()
        n = e.norm()
        k = min(self.topk, a.numel())
        tv, ti = _topk(torch, a, k) if k else (a, a.long())
        sc = torch.stack([n, a.max() if a.numel() else n, (a > elem_tol).sum().double()])
        if self.first is None:
            self.first = v.clone()
            self.e0n = n
            cos = torch.ones((), dtype=torch.float64, device=e.device)
            same = True
        else:
            e0 = (self.first.double() - self.ref).reshape(-1)
            cos = (e0 @ e) / (self.e0n * n).clamp_min(1e-300)
            same = None
        vals = torch.cat([sc, cos.reshape(1)]).tolist()               # one host read per result and iteration
        if same is None:
            same = bool(torch.equal(v, self.first))
        rel = vals[0] / self.den
        if not self.rels or rel > max(self.rels):
            self.worst_idx = list(zip(ti.tolist(), tv.tolist()))
        self.rels.append(rel)
        self.maxabs.append(vals[1])
        self.nbad.append(int(vals[2]))
        self.cos.append(vals[3])
        self.ident.append(same)
        return rel


def floor_of(dtype_name, enabled):
    return FLOORS.get(dtype_name, 0.005) if enabled else 0.005


def judge(rels, floor, ratio, use_min=True):
    """-> per-iteration bad flags for one result: off by more than floor, or (a small hit) by more than ratio x
    the best iteration and floor / 10."""
    lo = min(rels) if rels else 0.0
    return [r > floor or (use_min and r > ratio * lo and r > floor / 10) or r != r for r in rels]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("capsule", nargs="?")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--device")
    p.add_argument("--ratio", type=float, default=3.0)
    p.add_argument("--floor", type=float, help="rel above which an iteration's result is wrong (default: by the "
                   "run's autocast dtype: bf16 0.02, else 0.005)")
    p.add_argument("--ref-rel", type=float, help="the worst result's rel in a replay in the good configuration: "
                   "the floor becomes --ratio x this")
    p.add_argument("--dynamic", action="store_true",
                   help="torch.compile with dynamic shapes from the first call (a training run recompiles dynamic once "
                        "its shapes change -- a sequence-length warm-up -- and the replay's static kernel is another "
                        "kernel)")
    p.add_argument("--contend", choices=("none", "side-stream", "process"),
                   default=os.environ.get("ND_MODCHECK_CONTEND") or "none")
    p.add_argument("--contend-with", metavar="CMD", help="a co-tenant shell command instead of the built-in load")
    p.add_argument("--results", metavar="R[,R]", help="judge only these results (out, grad_in0, grad.weight, ...) for "
                   "the verdict -- the one a kernel under a mutation sweep produces; all are still printed")
    p.add_argument("--contend-warmup", type=float, default=120.0)
    p.add_argument("--load-process", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--module-src", action="store_true", help="print the capsule's module file and class, and exit")
    p.add_argument("--no-poison", action="store_true", help="op capsule: do not NaN-fill the out= tensor before each "
                   "call")
    a = p.parse_args(argv)
    if a.load_process:
        load_process(a.device)
        return 0
    if not a.capsule:
        p.error("the capsule is required")
    if a.module_src:
        module_src(a.capsule)
        return 0
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.dynamic:
        try:
            import torch._dynamo
            torch._dynamo.config.assume_static_by_default = False
            torch._dynamo.config.automatic_dynamic_shapes = True
        except Exception as e:                    # noqa: BLE001
            print("modcheck_replay: --dynamic not applied: %r" % (e,))
    if not os.path.basename(a.capsule).startswith("opcheck_"):     # an op capsule holds no model class
        _model_src(a.capsule)
    rec = torch.load(a.capsule, map_location="cpu", weights_only=False)  # nosec B614 # our capsule: a module
    applied, na = switches()
    if is_op(rec):
        return _op().replay(torch, rec, a, dev, applied, na)
    for s in na:
        print("MODCHECK_REPLAY_SWITCH=NOT_APPLICABLE %s (no meaning for one module call: a CLEAN replay with it "
              "says nothing about the switch)" % s)
    apply_switches(torch, rec, applied)
    enabled, adt = rec["autocast"][:2]
    dtn = str(adt).replace("torch.", "")
    floor = a.floor if a.floor is not None else floor_of(dtn, enabled)
    if a.ref_rel is not None:
        floor = a.ratio * a.ref_rel
    capture_ok = not applied        # the capture's rel is comparable only when the call runs as in the model run
    prep = prepare(torch, rec, dev)
    stats = {}
    for k, ref in rec["ref64"].items():
        stats[k] = Stat(torch, ref, dev, rec["actual"].get(k) if capture_ok else None)
    print("MODCHECK_REPLAY module=%s iters=%d device=%s autocast=%s floor=%.4g contend=%s%s" % (
        rec["module_name"], a.iters, dev, dtn if enabled else "off", floor, a.contend,
        " contend_with=%r" % a.contend_with if a.contend_with else ""))
    run(torch, rec, dev, prep)      # warm-up: kernel selection, workspace allocation -- not judged
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    with Contention(torch, a.contend, dev, a.contend_with, a.contend_warmup) as c:
        t0 = time.time()
        for _ in range(a.iters):
            res = run(torch, rec, dev, prep)
            for k, st in stats.items():
                if k in res:
                    st.add(res[k], floor * st.amax)
            del res
        dt = time.time() - t0
        label = c.label()
    rows, bad_any = {}, [False] * a.iters
    scored = set(r.strip() for r in (a.results or "").split(",") if r.strip())
    if scored - set(stats):
        print("MODCHECK_REPLAY --results: no result %s (have: %s)" % (
            ",".join(sorted(scored - set(stats))), ",".join(stats)))
        print("MODCHECK_REPLAY_RESULT=ERROR bad=0/0 worst=nan result=- (unknown --results) module=%s"
              % rec["module_name"])
        return 1
    if scored:
        print("MODCHECK_REPLAY judged on %s only (--results)" % ",".join(sorted(scored)))
    for k, st in stats.items():
        if not st.rels:
            continue
        flags = judge(st.rels, floor, a.ratio, use_min=a.ref_rel is None)
        for i, f in enumerate(flags):
            if f and i < len(bad_any) and (not scored or k in scored):
                bad_any[i] = True
        rs = sorted(st.rels)
        cos = st.cos[1:]
        rows[k] = dict(rel=rs[len(rs) // 2], lo=rs[0], hi=rs[-1], bad=sum(flags), ident=sum(st.ident),
                       cap=st.caprel, cons=sum(cos) / len(cos) if cos else float("nan"), maxabs=max(st.maxabs),
                       nbad=max(st.nbad), flags=flags)
        print("MODCHECK_REPLAY result=%s rel=%.4g min=%.4g max=%.4g bad=%d/%d identical=%d/%d capture=%.4g "
              "consistency=%.3f maxabs=%.4g bad_elems=%d worst_idx=%s" % (
                  k, rows[k]["rel"], rs[0], rs[-1], rows[k]["bad"], len(rs), rows[k]["ident"], len(rs), st.caprel,
                  rows[k]["cons"], rows[k]["maxabs"], rows[k]["nbad"],
                  ",".join("%d:%.3g" % iv for iv in st.worst_idx) or "-"))
    for i, b in enumerate(bad_any):
        if b:
            print("MODCHECK_REPLAY_ITER i=%d %s" % (i, " ".join(
                "%s=%.4g" % (k, stats[k].rels[i]) for k in rows if rows[k]["flags"][i])))
    if not rows:
        print("MODCHECK_REPLAY_RESULT=ERROR bad=0/0 worst=nan result=- (no result to compare) module=%s"
              % rec["module_name"])
        return 1
    worst = max([k for k in rows if not scored or k in scored] or rows, key=lambda k: rows[k]["hi"])
    k_bad = sum(bad_any)
    verdict = "WRONG" if k_bad else "CLEAN"
    if not k_bad and label.endswith("-failed"):
        verdict = "ERROR"           # the contention never ran: this CLEAN is a solo replay's
        print("MODCHECK_REPLAY the requested contention never loaded the device: a CLEAN here is a solo replay")
    try:
        import resource
        print("MODCHECK_REPLAY peak_host_rss=%.2fGB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20))
    except Exception:                                                  # noqa: BLE001
        pass
    sw = ",".join("%s=%s" % kv for kv in sorted(applied.items()))
    print("MODCHECK_REPLAY_RESULT=%s bad=%d/%d worst=%.4g result=%s floor=%.4g ref_rel=%s module=%s contend=%s "
          "switch=%s time=%.1fs" % (
              verdict, k_bad, a.iters, rows[worst]["hi"], worst, floor,
              "-" if a.ref_rel is None else "%.4g" % a.ref_rel, rec["module_name"], label,
              "not-applicable" if na and not applied else (sw or "-"), dt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
