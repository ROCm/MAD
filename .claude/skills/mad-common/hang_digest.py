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


def _tail_lines(path: Path | None, n: int) -> list[str]:
    if not path or not path.is_file():
        return []
    lines = path.read_text(errors="replace").splitlines()
    return lines[-n:] if n > 0 and len(lines) > n else lines


def _parse_monitor(path: Path | None) -> tuple[float | None, float | None]:
    """Return (tail_util_mean, tail_util_max) from gpu-monitor.sh CSV."""
    if not path or not path.is_file():
        return None, None
    rows: list[float] = []
    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in ("util_pct", "gpu_util", "util", "gfx_activity"):
                val = row.get(key)
                if val is not None and val != "":
                    try:
                        rows.append(float(val))
                        break
                    except ValueError:
                        pass
    if not rows:
        return None, None
    tail = rows[max(0, len(rows) - max(3, len(rows) // 4)):]
    return round(statistics.mean(tail), 1), round(max(tail), 1)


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
    if not files:
        return None

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, fpath in enumerate(files):
        m = _RANK_FILE_RE.search(fpath.name)
        rank = int(m.group(1)) if m else idx
        frames: list[tuple[str, str, str]] = []
        for line in fpath.read_text(errors="replace").splitlines():
            fm = _FRAME_RE.match(line)
            if fm:
                frames.append((fm.group(1), fm.group(2), fm.group(3).strip()))
        # faulthandler prints most-recent frame first inside a thread block
        top = _top_app_frame(frames)
        if top:
            groups[top].append(rank)

    if not groups:
        return None
    grouped = [
        {"ranks": sorted(ranks), "top_app_frame": frame}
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

    util_mean, util_max = _parse_monitor(monitor_path)
    fr = _parse_flight_recorder(fr_dir)
    stacks = _parse_stacks(stacks_path)

    # Classification priority: Flight Recorder / collective -> GPU busy -> dataloader -> host deadlock
    if (fr and fr.get("stalled_op")) or coll_hits:
        classification = "collective_hang"
        confidence = "high" if (fr and fr.get("stalled_op")) else "medium"
    elif util_max is not None and util_max >= 90.0:
        classification = "gpu_busy_hang"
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
