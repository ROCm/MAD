#!/usr/bin/env python3
"""Read-only intervention knob discovery for mad-debug v2 (stdlib only).

Inspects a model's run.sh / Python runner / models.json to propose the exact
--arg or env-var intervention for a ranked slowdown cause (data, periodic,
memory, kv_cache) without requiring the user to pass --arg upfront.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_CANDIDATES: dict[str, list[tuple[re.Pattern, str, str]]] = {
    "data": [
        (re.compile(r"--?(dataloader[_-]num[_-]workers)\b"), "dataloader_num_workers=4", "arg"),
        (re.compile(r"--?(num[_-]workers)\b"), "num_workers=4", "arg"),
        (re.compile(r"\b(DATALOADER_NUM_WORKERS)\b"), "DATALOADER_NUM_WORKERS=4", "env"),
        (re.compile(r"--?(prefetch[_-]factor)\b"), "prefetch_factor=4", "arg"),
    ],
    "periodic": [
        (re.compile(r"--?(save[_-]steps)\b"), "save_steps=500", "arg"),
        (re.compile(r"--?(eval[_-]steps)\b"), "eval_steps=500", "arg"),
        (re.compile(r"--?(checkpoint[_-]interval)\b"), "checkpoint_interval=500", "arg"),
        (re.compile(r"--?(save[_-]interval)\b"), "save_interval=500", "arg"),
    ],
    "kv_cache": [
        (re.compile(r"--?(gpu[_-]memory[_-]utilization)\b"), "gpu_memory_utilization=0.92", "arg"),
        (re.compile(r"--?(max[_-]num[_-]seqs)\b"), "max_num_seqs=64", "arg"),
        (re.compile(r"--?(max[_-]model[_-]len)\b"), "max_model_len=4096", "arg"),
    ],
}


def discover_knob(cause: str, script_dir: Path | None = None, files: list[Path] | None = None) -> dict:
    if cause == "memory":
        return {
            "status": "found",
            "cause": cause,
            "kind": "env",
            "proposal": "PYTORCH_HIP_ALLOC_CONF=expandable_segments:True",
            "source": "builtin",
            "matched_line": "allocator fragmentation mitigation",
        }

    patterns = _CANDIDATES.get(cause, [])
    if not patterns:
        return {"status": "unsupported_cause", "cause": cause, "proposal": None}

    scan_files: list[Path] = []
    if files:
        scan_files.extend(p for p in files if p.is_file())
    if script_dir and script_dir.is_dir():
        for ext in ("*.sh", "*.py", "models.json"):
            scan_files.extend(sorted(script_dir.glob(ext)))

    # Deduplicate while preserving order
    seen: set[Path] = set()
    ordered: list[Path] = []
    for p in scan_files:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            ordered.append(p)

    for rx, proposal, kind in patterns:
        for fpath in ordered:
            try:
                lines = fpath.read_text(errors="replace").splitlines()
            except OSError:
                continue
            for lineno, line in enumerate(lines, 1):
                if rx.search(line):
                    return {
                        "status": "found",
                        "cause": cause,
                        "kind": kind,
                        "proposal": proposal,
                        "source": f"{fpath.name}:{lineno}",
                        "matched_line": line.strip()[:160],
                    }

    return {
        "status": "not_found",
        "cause": cause,
        "proposal": None,
        "scanned_files": [p.name for p in ordered[:10]],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Discover model intervention knobs for mad-debug v2.")
    ap.add_argument("--cause", required=True, choices=["data", "periodic", "memory", "kv_cache"])
    ap.add_argument("--script-dir", type=Path, default=None)
    ap.add_argument("--file", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    res = discover_knob(args.cause, script_dir=args.script_dir, files=args.file)
    text = json.dumps(res, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
