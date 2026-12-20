"""Opt-in, read-only training probe for the mad-debug slowdown route.

Off unless MAD_DEBUG_PROBE is set to a JSONL path. To turn it on, pass the
variable and this directory through the run's context:

    {"docker_env_vars": {"MAD_DEBUG_PROBE": "/mad_debug/probe.jsonl",
                         "PYTHONPATH": "/mad_debug_probe",
                         "MAD_DEBUG_TOKENS_PER_STEP": "4096"},
     "docker_mounts": {"/mad_debug": "<run dir>", "/mad_debug_probe": "<this dir>"}}

It writes one JSON line per optimizer step:

    t                   wall-clock seconds
    step                optimizer steps so far (this process)
    rank                RANK or LOCAL_RANK
    tokens              MAD_DEBUG_TOKENS_PER_STEP when set; otherwise batch size
                        times sequence length of the last batch the loader yielded
                        (the first tensor with two or more dimensions); else null
    alloc_mb, reserved_mb, retries
                        torch.cuda.memory_stats: allocated, reserved, failed allocs
    dataloader_wait_s   seconds spent in DataLoader.__next__ since the last step
    gc_pause_s          seconds spent in garbage collection since the last step
    recompiles          torch._dynamo unique graphs so far, or 0

It only observes. Any error disables the probe for the rest of the run and is
printed once, so training continues. The probe imports torch itself, at
interpreter start, before the model runs; it does not use a background thread
(a thread that imports torch submodules while the main thread imports torch
deadlocks).
"""

import gc
import importlib
import json
import os
import sys
import time

_PATH = os.environ.get("MAD_DEBUG_PROBE")


def _rank() -> int:
    try:
        return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")) or 0)
    except ValueError:
        return 0


class _State:
    def __init__(self, path: str) -> None:
        self.path = path
        self.step = 0
        self.gc_pause = 0.0
        self.loader_wait = 0.0
        self.batch_tokens = None
        self._gc_t0 = None
        self.disabled = False

    def write(self, row: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def gc_callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_t0 = time.perf_counter()
        elif phase == "stop" and self._gc_t0 is not None:
            self.gc_pause += time.perf_counter() - self._gc_t0
            self._gc_t0 = None

    def disable(self, exc: Exception) -> None:
        if not self.disabled:
            print(f"[debug-probe] disabled for this run: {exc}", file=sys.stderr)
        self.disabled = True


def _recompiles(torch) -> int:
    try:
        return int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
    except Exception:
        return 0


def _tokens_of(batch, depth: int = 0):
    """Batch size times sequence length of the first tensor-like value with two or more dimensions."""
    shape = getattr(batch, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[0]) * int(shape[1])
    if depth < 3:
        if isinstance(batch, dict):
            values = list(batch.values())
        elif isinstance(batch, (list, tuple)):
            values = list(batch)
        else:
            values = []
        for value in values:
            found = _tokens_of(value, depth + 1)
            if found:
                return found
    return None


def _step_hook(state: _State, torch):
    def hook(optimizer, args, kwargs):
        if state.disabled:
            return
        try:
            state.step += 1
            env_tokens = os.environ.get("MAD_DEBUG_TOKENS_PER_STEP")
            row = {"t": round(time.time(), 3), "step": state.step, "rank": _rank(),
                   "tokens": int(env_tokens) if env_tokens else state.batch_tokens}
            if torch.cuda.is_available():
                stats = torch.cuda.memory_stats()
                row.update(alloc_mb=round(stats.get("allocated_bytes.all.current", 0) / 2**20, 1),
                           reserved_mb=round(stats.get("reserved_bytes.all.current", 0) / 2**20, 1),
                           retries=int(stats.get("num_alloc_retries", 0)))
            row.update(dataloader_wait_s=round(state.loader_wait, 4), gc_pause_s=round(state.gc_pause, 4),
                       recompiles=_recompiles(torch))
            state.loader_wait = 0.0
            state.gc_pause = 0.0
            state.write(row)
        except Exception as exc:  # the probe never stops training
            state.disable(exc)
    return hook


def _wrap_loader(state: _State, torch) -> None:
    from torch.utils.data import dataloader as dl

    cls = dl._BaseDataLoaderIter
    orig = cls.__next__

    def timed_next(self):
        t0 = time.perf_counter()
        batch = orig(self)
        if not state.disabled:
            state.loader_wait += time.perf_counter() - t0
            state.batch_tokens = _tokens_of(batch) or state.batch_tokens
        return batch

    cls.__next__ = timed_next


def _optimizer_module(torch):
    """torch.optim.optimizer, imported on demand: torch does not always load it as an attribute."""
    module = getattr(getattr(torch, "optim", None), "optimizer", None)
    if module is None:
        try:
            module = importlib.import_module("torch.optim.optimizer")
        except Exception:  # noqa: BLE001 - any failure means no hook; the probe disables itself
            module = None
    return module


def install(torch, path: str) -> _State:
    """Attach the probe to a torch module. Used at interpreter start and by the tests."""
    state = _State(path)
    register = getattr(_optimizer_module(torch), "register_optimizer_step_post_hook", None)
    if register is None:
        state.disable(RuntimeError("this torch has no optimizer step hook"))
        return state
    register(_step_hook(state, torch))
    gc.callbacks.append(state.gc_callback)
    try:
        _wrap_loader(state, torch)
    except Exception as exc:
        print(f"[debug-probe] dataloader waits not measured: {exc}", file=sys.stderr)
    return state


if _PATH:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - no torch in this process: nothing to watch
        print(f"[debug-probe] disabled for this run: torch did not import: {exc}", file=sys.stderr)
    else:
        install(torch, _PATH)


def _install_hang_dump() -> None:
    """Opt-in periodic faulthandler stack dumps for mad-debug hang captures.

    Writes every MAD_DEBUG_HANG_DUMP_SEC seconds for as long as the process lives, one
    numbered file per dump (rank_R_pid_P_dumpNNN.txt). A one-shot timer would have to be
    set against the run timeout, but model setup time is not known in advance, so it
    fired after the kill. The last dump before a kill is close to the stop.
    """
    raw = os.environ.get("MAD_DEBUG_HANG_DUMP_SEC")
    if not raw:
        return
    try:
        sec = float(raw)
        if sec <= 0:
            return
        import faulthandler
        import threading
        stack_dir = os.environ.get("MAD_DEBUG_HANG_STACK_DIR")
        if not stack_dir:
            faulthandler.dump_traceback_later(sec, repeat=True)
            return
        os.makedirs(stack_dir, exist_ok=True)
        base = f"rank_{_rank()}_pid_{os.getpid()}"

        def _dump_loop() -> None:
            n = 0
            while True:
                time.sleep(sec)
                n += 1
                with open(os.path.join(stack_dir, f"{base}_dump{n:03d}.txt"), "w") as fh:
                    faulthandler.dump_traceback(file=fh, all_threads=True)

        threading.Thread(target=_dump_loop, name="mad-debug-hang-dump", daemon=True).start()
    except Exception as exc:  # noqa: BLE001 - never break training
        print(f"[debug-probe] hang stack dump disabled: {exc}", file=sys.stderr)


_install_hang_dump()


def _install_oom_snapshot(torch_mod=None, snap_path: str | None = None) -> bool:
    """Opt-in PyTorch memory history recording + dump on OutOfMemoryError."""
    target = snap_path or os.environ.get("MAD_DEBUG_OOM_SNAPSHOT")
    if not target:
        return False
    try:
        tmod = torch_mod
        if tmod is None:
            import torch as tmod  # type: ignore[no-redef]
        cuda = getattr(tmod, "cuda", None)
        mem = getattr(cuda, "memory", None)
        if not cuda or not mem or not cuda.is_available():
            return False
        record = getattr(mem, "_record_memory_history", None)
        dump = getattr(mem, "_dump_snapshot", None)
        if not record or not dump:
            return False
        max_entries = int(os.environ.get("MAD_DEBUG_OOM_MAX_ENTRIES", "100000"))
        record(max_entries=max_entries)
        orig_hook = sys.excepthook

        def _oom_excepthook(exc_type, exc_value, exc_tb):
            name = getattr(exc_type, "__name__", "")
            msg = str(exc_value)
            if "OutOfMemoryError" in name or "out of memory" in msg.lower():
                try:
                    parent = os.path.dirname(target)
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    dump(target)
                except Exception as exc:  # noqa: BLE001 - never mask original OOM
                    print(f"[debug-probe] oom snapshot dump failed: {exc}", file=sys.stderr)
            return orig_hook(exc_type, exc_value, exc_tb)

        sys.excepthook = _oom_excepthook
        return True
    except Exception as exc:  # noqa: BLE001 - never break training
        print(f"[debug-probe] oom snapshot disabled: {exc}", file=sys.stderr)
        return False


_install_oom_snapshot()
