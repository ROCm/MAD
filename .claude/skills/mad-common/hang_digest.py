#!/usr/bin/env python3
"""Summarizer-first hang digest for mad-debug v2 (stdlib only).

Compresses a hang run's log tail, PyTorch Flight Recorder dumps, faulthandler
stack traces, and gpu-monitor.sh telemetry into a compact (< 2 KB) JSON digest
for deterministic classification and agentic root-causing.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

_COLLECTIVE_HANG_RE = re.compile(
    r"Watchdog caught collective operation timeout|NCCL.*timeout|RCCL.*timeout"
    r"|ProcessGroupNCCL.*timeout|collective.*timed out|all_reduce.*timeout"
    r"|WorkNCCL.*timed out|DistBackendError.*timeout|monitoredBarrier",
    re.I,
)
_DATALOADER_HANG_RE = re.compile(
    r"DataLoader worker.*(?:exited|killed|timed out)|_MultiProcessingDataLoaderIter"
    r"|/dev/shm|pin_memory.*thread|queue\.Empty",
    re.I,
)
_HOST_LOCK_RE = re.compile(
    r"Fatal Python error|Current thread 0x|TimeoutError|deadlock"
    r"|threading\.Lock|acquire\(blocking|futex|RLock",
    re.I,
)
_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+) in (.+)$')
_RANK_FILE_RE = re.compile(r"rank[_-]?(\d+)", re.I)
_DUMP_IDX_RE = re.compile(r"_dump(\d+)\.txt$")
_THREAD_HEADER_RE = re.compile(r"^(?:Current thread|Thread) 0x")


def _tail_lines(path: Path | None, n: int) -> list[str]:
    if not path or not path.is_file():
        return []
    lines = path.read_text(errors="replace").splitlines()
    return lines[-n:] if n > 0 and len(lines) > n else lines


_STEP_RE = re.compile(r"\b(?:step|iter(?:ation)?)\b[\s:=#]*([0-9]+)", re.I)
_TQDM_RE = re.compile(r"(?<![\d./])(\d+)/\d+\s*\[")
# The output contract line a run script prints when it ends: the run finished, so it did not hang.
_PERF_LINE_RE = re.compile(r"^performance:\s*'?[0-9][0-9.,eE+-]*'?\s+\S", re.M)


def _run_completed(log_path: Path | None) -> bool:
    if not log_path or not log_path.is_file():
        return False
    return bool(_PERF_LINE_RE.search(log_path.read_text(errors="replace")))
_UTIL_KEYS = ("util_pct", "gpu_util", "util", "gfx_activity")


def _tail_progressing(lines: list[str]) -> bool:
    """True when the log tail shows a step counter moving (two or more distinct values)."""
    seen: set[int] = set()
    for line in lines:
        for rx in (_STEP_RE, _TQDM_RE):
            m = rx.search(line)
            if m:
                seen.add(int(m.group(1)))
    return len(seen) >= 2


def _parse_monitor(path: Path | None) -> tuple[float | None, float | None]:
    """Return (tail_util_mean, tail_util_max) over the GPUs that carry the run.

    A GPU carries the run when its tail mean is at least 50%; the busiest GPU is
    enough to pass that test, and idle GPUs on the node are left out. Each sample
    is the mean over those GPUs. Other GPUs on the node would otherwise make any
    busy job look like a busy-wait hang.
    """
    if not path or not path.is_file():
        return None, None
    by_t: dict[float, dict[str, float]] = defaultdict(dict)
    with path.open(newline="", errors="replace") as f:
        for row in csv.DictReader(f):
            val = next((row[k] for k in _UTIL_KEYS if row.get(k) not in (None, "")), None)
            if val is None:
                continue
            try:
                by_t[float(row.get("t", 0) or 0)][str(row.get("gpu", ""))] = float(val)
            except ValueError:
                continue
    if not by_t:
        return None, None
    times = sorted(by_t)
    tail_t = times[max(0, len(times) - max(3, len(times) // 4)):]
    per_gpu: dict[str, list[float]] = defaultdict(list)
    for t in tail_t:
        for gpu, util in by_t[t].items():
            per_gpu[gpu].append(util)
    gpu_mean = {gpu: statistics.mean(vals) for gpu, vals in per_gpu.items()}
    busy = {gpu for gpu, m in gpu_mean.items() if m >= 50.0} or set(gpu_mean)
    series = [statistics.mean([by_t[t][g] for g in busy if g in by_t[t]])
              for t in tail_t if any(g in by_t[t] for g in busy)]
    if not series:
        return None, None
    return round(statistics.mean(series), 1), round(max(series), 1)


def _parse_flight_recorder(fr_dir: Path | None) -> dict | None:
    """Summarize PyTorch Flight Recorder JSON dumps across ranks."""
    if not fr_dir or not fr_dir.is_dir():
        return None
    # PyTorch writes one dump per rank under the TORCH_FR_DUMP_TEMP_FILE prefix (fr_trace_<rank>),
    # with or without a .json suffix. Only JSON dumps are parsed; anything else is ignored.
    files = sorted(p for p in fr_dir.iterdir() if p.is_file() and (p.suffix == ".json" or p.name.startswith("fr_trace")))
    if not files:
        return None

    per_rank: dict[int, list[dict]] = {}
    for idx, fpath in enumerate(files):
        data = None
        try:
            data = json.loads(fpath.read_text(errors="replace"))
        except Exception:
            try:
                import pickle
                with fpath.open("rb") as pf:
                    data = pickle.load(pf)
            except Exception:
                continue
        m = _RANK_FILE_RE.search(fpath.name)
        rank = int(data.get("rank", m.group(1) if m else idx)) if isinstance(data, dict) else idx
        entries = data.get("entries") if isinstance(data, dict) else None
        if isinstance(entries, list):
            per_rank[rank] = entries

    if not per_rank:
        return None

    last_completed: dict[int, int] = {}
    in_flight: dict[int, dict] = {}
    for rank, entries in per_rank.items():
        comp = [int(e.get("collective_seq_id", -1)) for e in entries if e.get("state") == "completed"]
        last_completed[rank] = max(comp) if comp else -1
        pending = [e for e in entries if e.get("state") in ("scheduled", "started")]
        if pending:
            in_flight[rank] = pending[-1]

    max_completed = max(last_completed.values()) if last_completed else -1
    stalled_ranks = sorted(in_flight.keys())
    missing_ranks = sorted(r for r in per_rank if r not in in_flight and last_completed[r] <= max_completed)

    stalled_op = None
    if stalled_ranks:
        op = in_flight[stalled_ranks[0]]
        pg = op.get("process_group", op.get("pg_name", "default"))
        name = op.get("profiling_name", op.get("op", "collective"))
        seq = op.get("collective_seq_id")
        stalled_op = f"{name}(pg={pg}, seq={seq})"

    divergent = []
    for r in missing_ranks:
        entries = per_rank[r]
        last_e = entries[-1] if entries else {}
        divergent.append({
            "rank": r,
            "last_completed_seq": last_completed[r],
            "last_op": last_e.get("profiling_name", last_e.get("op", "none")),
        })

    return {
        "ranks_dumped": len(per_rank),
        "stalled_ranks": stalled_ranks,
        "missing_ranks": missing_ranks,
        "last_completed_seq": max_completed,
        "stalled_op": stalled_op,
        "divergent_ranks": divergent[:4],
    }


def _top_app_frame(frames: list[tuple[str, str, str]]) -> str | None:
    if not frames:
        return None
    skip = ("site-packages", "dist-packages", "/usr/lib/python", "<frozen")
    # Skip torchrun launcher process dumps that have no user application frames
    if all(any(s in p for s in skip) or "torchrun" in p for p, _, _ in frames):
        return None
    for path, lineno, func in frames:
        if not any(s in path for s in skip):
            return f"{Path(path).name}:{lineno} in {func}"
    path, lineno, func = frames[0]
    return f"{Path(path).name}:{lineno} in {func}"


def _parse_stacks(stacks_path: Path | None) -> dict | None:
    """Group faulthandler stack traces by top application frame across ranks."""
    if not stacks_path or not stacks_path.exists():
        return None
    files = sorted(stacks_path.iterdir()) if stacks_path.is_dir() else [stacks_path]
    files = [f for f in files if f.is_file()]
    # The probe writes a numbered dump every interval (rank_R_pid_P_dumpNNN.txt). Only the
    # latest dump of each process describes the state at the stop.
    latest: dict[str, tuple[int, Path]] = {}
    for f in files:
        m = _DUMP_IDX_RE.search(f.name)
        key = _DUMP_IDX_RE.sub(".txt", f.name)
        idx = int(m.group(1)) if m else 0
        if key not in latest or idx > latest[key][0]:
            latest[key] = (idx, f)
    files = [v[1] for v in sorted(latest.values(), key=lambda v: v[1].name)]
    if not files:
        return None

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, fpath in enumerate(files):
        m = _RANK_FILE_RE.search(fpath.name)
        rank = int(m.group(1)) if m else idx
        # One dump holds every thread. Read each thread block on its own, most-recent frame
        # first, and skip the probe's own dump thread (it is the thread that writes the file).
        blocks: list[list[tuple[str, str, str]]] = []
        for line in fpath.read_text(errors="replace").splitlines():
            if _THREAD_HEADER_RE.match(line):
                blocks.append([])
                continue
            fm = _FRAME_RE.match(line)
            if fm and blocks:
                blocks[-1].append((fm.group(1), fm.group(2), fm.group(3).strip()))
        for frames in blocks:
            if any("sitecustomize.py" in p for p, _, _ in frames):
                continue
            top = _top_app_frame(frames)
            if top:
                groups[top].append(rank)

    if not groups:
        return None
    grouped = [
        {"ranks": sorted(set(ranks)), "top_app_frame": frame}
        for frame, ranks in sorted(groups.items(), key=lambda kv: -len(kv[1]))
    ]
    return {"grouped_by_frame": grouped[:6]}


def build_digest(
    log_path: Path | None = None,
    fr_dir: Path | None = None,
    stacks_path: Path | None = None,
    monitor_path: Path | None = None,
    tail_lines: int = 200,
) -> dict:
    tail = _tail_lines(log_path, tail_lines)
    coll_hits = [ln for ln in tail if _COLLECTIVE_HANG_RE.search(ln)]
    dl_hits = [ln for ln in tail if _DATALOADER_HANG_RE.search(ln)]
    lock_hits = [ln for ln in tail if _HOST_LOCK_RE.search(ln)]
    progressing = _tail_progressing(tail)

    util_mean, util_max = _parse_monitor(monitor_path)
    fr = _parse_flight_recorder(fr_dir)
    stacks = _parse_stacks(stacks_path)

    completed = _run_completed(log_path)

    # Classification priority: completed -> Flight Recorder / collective -> GPU busy -> dataloader -> host deadlock
    if completed:
        # An idle GPU after the run printed its performance line is a finished run, not a deadlock.
        classification = "no_hang_completed"
        confidence = "high"
    elif (fr and fr.get("stalled_op")) or coll_hits:
        classification = "collective_hang"
        confidence = "high" if (fr and fr.get("stalled_op")) else "medium"
    elif util_max is not None and util_max >= 90.0 and not progressing:
        classification = "gpu_busy_hang"
        confidence = "high"
    elif util_max is not None and util_max >= 90.0:
        # Busy GPUs and a moving step counter: the run was live when it was stopped, not hung.
        classification = "no_hang_progressing"
        confidence = "high"
    elif dl_hits:
        classification = "dataloader_hang"
        confidence = "medium"
    elif lock_hits or stacks or (util_max is not None and util_max <= 5.0):
        classification = "host_deadlock"
        confidence = "high" if (lock_hits and stacks) else "medium"
    else:
        classification = "unknown_hang"
        confidence = "low"

    out: dict = {
        "classification": classification,
        "confidence": confidence,
        "tail_lines_scanned": len(tail),
        "tail_gpu_util_mean_pct": util_mean,
        "tail_gpu_util_max_pct": util_max,
        "tail_step_progress": progressing,
        "run_completed": completed,
        "flight_recorder": fr,
        "stacks": stacks,
        "log_tail_signals": (coll_hits or dl_hits or lock_hits)[:5],
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize hang telemetry for mad-debug v2.")
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--fr-dir", type=Path, default=None)
    ap.add_argument("--stacks", type=Path, default=None)
    ap.add_argument("--monitor", type=Path, default=None)
    ap.add_argument("--tail-lines", type=int, default=200)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    digest = build_digest(
        log_path=args.log,
        fr_dir=args.fr_dir,
        stacks_path=args.stacks,
        monitor_path=args.monitor,
        tail_lines=args.tail_lines,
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
