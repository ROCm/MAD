#!/usr/bin/env python3
"""Append-only ledger.md + atomic status.json for mad-debug v2 (stdlib only).

Survives context compaction and enables zero-token status checks:
    python3 .claude/skills/mad-common/debug_ledger.py status --run-dir .mad-debug/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _status_path(run_dir: Path) -> Path:
    return run_dir / "status.json"


def _ledger_path(run_dir: Path) -> Path:
    return run_dir / "ledger.md"


def _write_status(run_dir: Path, state: dict) -> None:
    tmp = run_dir / "status.json.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(_status_path(run_dir))


def cmd_init(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ts = _now()
    state = {
        "run_id": args.run_id or run_dir.name,
        "tag": args.tag or "",
        "route": args.route or "pending",
        "phase": "INIT",
        "classification": None,
        "evidence_level": "claimed",
        "updated_at": ts,
        "milestones": 1,
    }
    _ledger_path(run_dir).write_text(
        f"# mad-debug ledger ({state['run_id']})\n\n"
        f"- `{ts}` **INIT** route={state['route']} tag={state['tag'] or '-'}\n"
    )
    _write_status(run_dir, state)
    print(json.dumps(state))
    return 0


def cmd_append(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sp = _status_path(run_dir)
    state = json.loads(sp.read_text()) if sp.is_file() else {
        "run_id": run_dir.name, "tag": "", "route": "pending",
        "phase": "INIT", "classification": None, "evidence_level": "claimed", "milestones": 0,
    }
    ts = _now()
    phase = args.phase.upper()
    note = (args.note or "").strip().replace("\n", " ")[:200]
    state["phase"] = phase
    if args.route:
        state["route"] = args.route
    if args.classification:
        state["classification"] = args.classification
    if args.evidence_level:
        state["evidence_level"] = args.evidence_level
    state["updated_at"] = ts
    state["milestones"] = int(state.get("milestones", 0)) + 1

    lp = _ledger_path(run_dir)
    with lp.open("a") as f:
        f.write(f"- `{ts}` **{phase}** {note}\n")
    _write_status(run_dir, state)
    print(json.dumps(state))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    sp = _status_path(Path(args.run_dir))
    if not sp.is_file():
        print(f"NO_STATUS ({sp})")
        return 1
    s = json.loads(sp.read_text())
    print(
        f"{s.get('run_id')} | route={s.get('route')} | phase={s.get('phase')} | "
        f"class={s.get('classification') or '-'} | level={s.get('evidence_level')} | "
        f"updated={s.get('updated_at')}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Manage mad-debug v2 ledger.md and status.json.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--run-dir", required=True)
    p_init.add_argument("--run-id", default="")
    p_init.add_argument("--tag", default="")
    p_init.add_argument("--route", default="pending")
    p_init.set_defaults(func=cmd_init)

    p_app = sub.add_parser("append")
    p_app.add_argument("--run-dir", required=True)
    p_app.add_argument("--phase", required=True)
    p_app.add_argument("--note", default="")
    p_app.add_argument("--route", default="")
    p_app.add_argument("--classification", default="")
    p_app.add_argument("--evidence-level", default="")
    p_app.set_defaults(func=cmd_append)

    p_st = sub.add_parser("status")
    p_st.add_argument("--run-dir", required=True)
    p_st.set_defaults(func=cmd_status)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
