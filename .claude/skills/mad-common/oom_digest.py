#!/usr/bin/env python3
"""Summarizer-first OOM digest for mad-debug v2 (stdlib only).

Compresses an OOM run's log, PyTorch memory snapshot (_dump_snapshot pickle or
JSON), optional early/late leak snapshots, and gpu-monitor.sh telemetry into a
compact (< 2 KB) JSON digest for deterministic classification and agentic fixes.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

_OOM_REQ_RE = re.compile(r"Tried to allocate\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB|bytes)", re.I)
_OOM_CAP_RE = re.compile(r"total capacity of\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)", re.I)
_OOM_FREE_RE = re.compile(r"of which\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB|bytes)\s+is free", re.I)
_OOM_ALLOC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB|bytes)\s+is allocated by PyTorch", re.I)
_OOM_UNALLOC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB|bytes)\s+is reserved by PyTorch but unallocated", re.I)
_HOST_OOM_RE = re.compile(r"MemoryError|oom-killer|Out of memory: Killed process|SIGKILL|exit code 137", re.I)
_GPU_OOM_RE = re.compile(r"OutOfMemoryError|(?:HIP|CUDA) out of memory", re.I)


# A progress bar "n/total [" (tqdm, Hugging Face Trainer) or a "step N" line before the OOM.
_PROGRESS_RE = re.compile(r"(?<![\d./])(\d+)/(\d+)\s*\[")
_STEP_LINE_RE = re.compile(r"\b(?:step|iter(?:ation)?)\b[\s:=#]*([0-9]+)", re.I)
LEAK_MIN_STEPS = 2  # memory climbing inside the first steps is activations and optimizer state, not a leak


def steps_before_oom(lines: list[str], oom_re: re.Pattern) -> int | None:
    """Training steps finished before the first OOM line; None when the log shows no step counter.

    Only the last progress bar counts: earlier bars are dataset tokenization or loading.
    """
    end = next((i for i, line in enumerate(lines) if oom_re.search(line)), len(lines))
    last_total, done, step_max = None, {}, None
    for line in lines[:end]:
        for m in _PROGRESS_RE.finditer(line):
            n, total = int(m.group(1)), int(m.group(2))
            last_total = total
            done[total] = max(done.get(total, 0), n)
        m = _STEP_LINE_RE.search(line)
        if m:
            step_max = max(step_max or 0, int(m.group(1)))
    if last_total is not None:
        return done[last_total]
    return step_max


def _to_gib(val: float, unit: str) -> float:
    u = unit.lower()
    if u == "bytes":
        return val / (1024.0**3)
    if u in ("mib", "mb"):
        return val / 1024.0
    return val


def _parse_monitor_per_gpu(path: Path | None) -> tuple[dict[str, float], float | None, float | None]:
    """Return (per_gpu_peak_vram_pct, max_gpu_peak_vram_pct, max_gpu_vram_growth_pct)."""
    if not path or not path.is_file():
        return {}, None, None
    series_by_gpu: dict[str, list[float]] = defaultdict(list)
    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gpu = row.get("gpu", "0")
            val = row.get("vram_pct") or row.get("vram")
            if val is not None and val != "":
                try:
                    series_by_gpu[f"gpu_{gpu}"].append(float(val))
                except ValueError:
                    pass
    if not series_by_gpu:
        return {}, None, None
    peaks = {g: round(max(vals), 1) for g, vals in sorted(series_by_gpu.items())}
    max_peak = max(peaks.values())
    growths = [vals[-1] - vals[0] for vals in series_by_gpu.values() if len(vals) >= 4]
    max_growth = round(max(growths), 1) if growths else None
    return peaks, max_peak, max_growth


def _load_snapshot(path: Path | None) -> dict | None:
    if not path or not path.is_file():
        return None
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(errors="replace"))
    with path.open("rb") as f:
        return pickle.load(f)


def _frame_label(frames: list[dict]) -> str:
    if not frames:
        return "<unknown>"
    skip = ("site-packages", "dist-packages", "/usr/lib/python", "<frozen")
    # Prefer user Python frames (.py / <string>) over C++ .so and CPython ELF frames
    for fr in frames:
        fn = str(fr.get("filename", ""))
        if not (fn.endswith(".py") or fn == "<string>"):
            continue
        if not any(s in fn for s in skip):
            name = Path(fn).name if fn != "<string>" else "<string>"
            return f"{name}:{fr.get('line', '?')} in {fr.get('name', '?')}"
    for fr in frames:
        fn = str(fr.get("filename", ""))
        if fn.endswith(".py") or fn == "<string>":
            name = Path(fn).name if fn != "<string>" else "<string>"
            return f"{name}:{fr.get('line', '?')} in {fr.get('name', '?')}"
    fr = frames[0]
    return f"{Path(str(fr.get('filename', '?'))).name}:{fr.get('line', '?')} in {fr.get('name', '?')}"


_OPTIMIZER_NAMES = {"step", "zero_grad", "adam", "adamw", "sgd", "_single_tensor_adam", "_multi_tensor_adam", "_fused_adam"}


def _classify_category(frames: list[dict]) -> str:
    """Category of one allocation, decided by its innermost frames.

    Outer frames such as a trainer's `training_step` are on the stack of every allocation in a
    step, so matching the whole stack would file activations as optimizer state.
    """
    inner = frames[:6]
    for fr in inner:
        fn = str(fr.get("filename", "")).lower()
        name = str(fr.get("name", "")).lower()
        if "optim" in fn or "adam" in fn or name in _OPTIMIZER_NAMES:
            return "optimizer_states"
    for fr in inner:
        name = str(fr.get("name", "")).lower()
        if any(k in name for k in ("backward", "grad", "load_state_dict", "parameter", "weight")):
            return "parameters_and_grads"
    return "activations_and_temp"


def _summarize_snapshot(snap: dict | None) -> tuple[dict[str, float], list[dict], dict[str, int]]:
    """Return (category_breakdown_gib, top_callsites, bytes_by_frame)."""
    if not snap or not isinstance(snap, dict):
        return {}, [], {}
    bytes_by_frame: dict[str, int] = defaultdict(int)
    count_by_frame: dict[str, int] = defaultdict(int)
    cat_bytes: dict[str, int] = defaultdict(int)

    for seg in snap.get("segments", []):
        for blk in seg.get("blocks", []):
            if blk.get("state") != "active_allocated":
                continue
            sz = int(blk.get("size", 0))
            if sz <= 0:
                continue
            frames = blk.get("frames") or []
            label = _frame_label(frames)
            bytes_by_frame[label] += sz
            count_by_frame[label] += 1
            cat_bytes[_classify_category(frames)] += sz

    breakdown = {k: round(v / (1024**3), 2) for k, v in sorted(cat_bytes.items())}
    top = [
        {"gib": round(sz / (1024**3), 2), "count": count_by_frame[frame], "frame": frame}
        for frame, sz in sorted(bytes_by_frame.items(), key=lambda kv: -kv[1])[:10]
    ]
    return breakdown, top, dict(bytes_by_frame)


def _diff_leak_snapshots(early_path: Path | None, late_path: Path | None) -> list[dict]:
    early = _load_snapshot(early_path)
    late = _load_snapshot(late_path)
    if not early or not late:
        return []
    _, _, b_early = _summarize_snapshot(early)
    _, _, b_late = _summarize_snapshot(late)
    deltas = []
    for frame, late_sz in b_late.items():
        diff = late_sz - b_early.get(frame, 0)
        if diff > 0:
            deltas.append({"growth_gib": round(diff / (1024**3), 3), "frame": frame})
    deltas.sort(key=lambda x: -x["growth_gib"])
    return deltas[:6]


def build_digest(
    log_path: Path | None = None,
    snapshot_path: Path | None = None,
    monitor_path: Path | None = None,
    early_snapshot: Path | None = None,
    late_snapshot: Path | None = None,
) -> dict:
    text = log_path.read_text(errors="replace") if log_path and log_path.is_file() else ""
    lines = text.splitlines()

    def grab(rx: re.Pattern) -> float | None:
        m = rx.search(text)
        return round(_to_gib(float(m.group(1)), m.group(2)), 2) if m else None

    req_gib = grab(_OOM_REQ_RE)
    cap_gib = grab(_OOM_CAP_RE)
    free_gib = grab(_OOM_FREE_RE)
    alloc_gib = grab(_OOM_ALLOC_RE)
    unalloc_gib = grab(_OOM_UNALLOC_RE)

    host_hits = [ln for ln in lines if _HOST_OOM_RE.search(ln)]
    gpu_hits = [ln for ln in lines if _GPU_OOM_RE.search(ln)]
    steps = steps_before_oom(lines, _GPU_OOM_RE)

    per_gpu_peaks, max_peak, max_growth = _parse_monitor_per_gpu(monitor_path)
    snap = _load_snapshot(snapshot_path)
    breakdown, top_callsites, _ = _summarize_snapshot(snap)
    leak_diff = _diff_leak_snapshots(early_snapshot, late_snapshot)

    can_test_expandable = False
    if host_hits and not gpu_hits:
        classification, confidence = "host_oom", "high"
    elif unalloc_gib is not None and unalloc_gib >= 1.0 and (req_gib is None or unalloc_gib >= 0.25 * req_gib):
        classification, confidence = "gpu_fragmentation", "high"
        can_test_expandable = True
    elif leak_diff:
        classification, confidence = "gpu_leak", "high"
    elif max_growth is not None and max_growth >= 15.0 and (steps is None or steps >= LEAK_MIN_STEPS):
        # Growth with no step counter is weak evidence: it may be one large forward pass.
        classification, confidence = "gpu_leak", "low" if steps is None else "medium"
    elif gpu_hits or req_gib is not None or (max_peak is not None and max_peak >= 95.0):
        classification, confidence = "gpu_capacity", "high" if (gpu_hits or snap) else "medium"
    else:
        classification, confidence = "unknown_oom", "low"

    return {
        "classification": classification,
        "confidence": confidence,
        "can_test_expandable": can_test_expandable,
        "max_gpu_peak_vram_pct": max_peak,
        "per_gpu_peak_vram_pct": per_gpu_peaks,
        "max_gpu_vram_growth_pct": max_growth,
        "steps_before_oom": steps,
        "oom_request_gib": req_gib,
        "capacity_gib": cap_gib,
        "free_gib": free_gib,
        "allocated_gib": alloc_gib,
        "unallocated_reserved_gib": unalloc_gib,
        "category_breakdown_gib": breakdown,
        "top_callsites": top_callsites,
        "leak_growth_callsites": leak_diff,
        "evidence_lines": (gpu_hits or host_hits)[:5],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize OOM telemetry and memory snapshots for mad-debug v2.")
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--monitor", type=Path, default=None)
    ap.add_argument("--early-snapshot", type=Path, default=None)
    ap.add_argument("--late-snapshot", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    digest = build_digest(
        log_path=args.log,
        snapshot_path=args.snapshot,
        monitor_path=args.monitor,
        early_snapshot=args.early_snapshot,
        late_snapshot=args.late_snapshot,
    )
    text = json.dumps(digest, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
