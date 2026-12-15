#!/usr/bin/env python3
"""Send the rerun prompts, in order, to one continuous Claude Code session.

The post's prompts refer to earlier steps ("the run you just finished", "the
same way as the latency run"), so every prompt resumes the same session. Each
reply is saved as JSON (with its session_id) and as plain text.

Usage (from the MAD repo root):
  python3 docs/blog/transcripts/17-rerun-2026-12-15/run_session.py t1-01-explain-layers t1-02-validate-model ...
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "prompts")
OUT = os.path.join(HERE, "outputs")
SESSION_FILE = os.path.join(HERE, "session_id.txt")

os.makedirs(OUT, exist_ok=True)


def session_id():
    if os.path.exists(SESSION_FILE):
        return open(SESSION_FILE).read().strip()
    return None


def send(pid, prompt_text):
    sid = session_id()
    cmd = ["claude", "-p", "--output-format", "json", "--allowedTools=Workflow"]
    if sid:
        cmd += ["--resume", sid]
    cmd += os.environ.get("CLAUDE_EXTRA_ARGS", "").split()
    t0 = time.time()
    proc = subprocess.run(cmd, input=prompt_text, capture_output=True, text=True, cwd=os.getcwd())
    dt = time.time() - t0
    raw_path = os.path.join(OUT, f"{pid}.json")
    open(raw_path, "w").write(proc.stdout)
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        data = {"result": proc.stdout + proc.stderr, "is_error": True}
    if not sid and data.get("session_id"):
        open(SESSION_FILE, "w").write(data["session_id"] + "\n")
    if proc.stderr.strip():
        open(os.path.join(OUT, f"{pid}.stderr"), "w").write(proc.stderr)
    text = data.get("result", "")
    open(os.path.join(OUT, f"{pid}.txt"), "w").write(text + "\n")
    print(f"{pid}: exit={proc.returncode} error={data.get('is_error')} "
          f"turns={data.get('num_turns')} cost=${data.get('total_cost_usd', 0):.3f} "
          f"wall={dt/60:.1f}min session={data.get('session_id', sid)}", flush=True)
    return data


def main(ids):
    for pid in ids:
        body = open(os.path.join(PROMPTS, f"{pid}.txt")).read().strip()
        data = send(pid, body)
        if data.get("is_error"):
            print(f"STOP: {pid} reported an error; fix before continuing.", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
