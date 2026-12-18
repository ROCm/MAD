#!/usr/bin/env bash
# Run Numeric Doctor (/mad-debug-numeric) detached, in its own headless Claude session.
#
# The mad-debug workflow cannot start the debug skill from inside its own run
# (a workflow does not nest a skill that asks questions), so this helper does
# what geak-run.sh does for GEAK: it starts `claude -p` detached, under the
# host GPU lock, with a spending cap and a time bound. The session gets the
# answers Numeric Doctor would otherwise ask for, so it never waits for a person.
#
# Usage (from the MAD repo root):
#   nd-session.sh start <run-id> <run-script> <nan-signal> <budget-usd> <max-seconds>
#   nd-session.sh wait <run-id> [max-seconds]     # blocks up to 540s
#   nd-session.sh status <run-id>
#   nd-session.sh stop <run-id>
#
# Environment: ND_GPU_IDS (optional) is passed as GPU_IDS, so the run uses only
# the cards the host gives it (see tools/numeric-doctor/README.md, "Part of a
# shared host").
#
# Report first line:
#   ND_SESSION_STATUS=queued|running|succeeded|failed exit=<code|...> dir=<dir> artifact=<dir|none>
# `succeeded` means the session exited 0, a result.json appeared under
# tools/numeric-doctor/artifacts after the start, and check_run.sh printed
# CHECK_RUN=PASS or CHECK_RUN=NO_CARD (a model with no expected card). A session
# that returns early, or a check that FAILs, is reported as failed.
#
# State lives in .mad-debug/<run-id>/ (cmd, pid, log, started, exit_code, artifact).
# MAD_GPU_LOCK overrides the lock file (default /tmp/mad-gpu.lock, shared with
# mad-run.sh and geak-run.sh so GPU jobs queue instead of sharing GPUs).
set -euo pipefail

RUNS_DIR="${MAD_DEBUG_DIR:-.mad-debug}"
LOCK="${MAD_GPU_LOCK:-/tmp/mad-gpu.lock}"
ART_ROOT="tools/numeric-doctor/artifacts"
REPO_CHECK="${ND_CHECK_RUN:-tools/numeric-doctor/scripts/check_run.sh}"
MAX_WAIT=540
TOOLS='Skill,Read,Glob,Grep,Bash,Write,Edit,TodoWrite'

die() { echo "[nd-session] $*" >&2; exit 2; }

run_dir() {
  [[ "${1:-}" =~ ^[A-Za-z0-9._-]+$ ]] || die "run-id must match [A-Za-z0-9._-]+, got '${1:-}'"
  echo "$RUNS_DIR/$1"
}
existing_run_dir() {
  local dir
  dir="$(run_dir "${1:-}")"
  [ -d "$dir" ] || die "no run '${1}' under $RUNS_DIR"
  echo "$dir"
}
alive() { [ -f "$1/pid" ] && kill -0 "$(cat "$1/pid")" 2>/dev/null; }

# Newest result.json under the artifact root written after the session started.
find_artifact() {
  local dir="$1" found=""
  [ -f "$dir/started" ] || { echo none; return; }
  found="$(find "$ART_ROOT" -name result.json -newer "$dir/started" 2>/dev/null | sort | tail -n 1 || true)"
  if [ -n "$found" ]; then dirname "$found"; else echo none; fi
}

report() {
  local dir="$1" state code="none" art check=""
  art="$(find_artifact "$dir")"
  # The post-run check: PASS, or NO_CARD for a model with no expected card.
  if [ "$art" != none ] && [ -f "$REPO_CHECK" ]; then
    check="$(bash "$REPO_CHECK" "$art" 2>&1 | grep -o 'CHECK_RUN=[A-Z_]*' | tail -n 1 || true)"
  fi
  if [ -f "$dir/exit_code" ]; then
    code="$(cat "$dir/exit_code")"
    if [ "$code" = 0 ] && [ "$art" != none ] && { [ "$check" = CHECK_RUN=PASS ] || [ "$check" = CHECK_RUN=NO_CARD ]; }; then
      state=succeeded
    else
      state=failed
    fi
  elif alive "$dir"; then
    if [ -f "$dir/started" ]; then state=running; else state=queued; fi
  else
    state=failed; code=unknown
  fi
  echo "ND_SESSION_STATUS=$state exit=$code dir=$dir artifact=$art check=${check:-none}"
  if [ "$state" = queued ]; then
    echo "Waiting for the GPU lock $LOCK (another GPU run on this host holds it)."
  fi
  if [ "$state" = failed ] && [ "$code" = 0 ] && [ "$art" = none ]; then
    echo "claude exited 0 but no result.json was written under $ART_ROOT: the session returned before the investigation finished."
  fi
  if [ "$state" = failed ] && [ "$code" = 0 ] && [ "$art" != none ] && [ -z "$check" ]; then
    echo "result.json exists but $REPO_CHECK printed no CHECK_RUN line."
  fi
  echo "--- log tail ($dir/log) ---"
  tail -n 40 "$dir/log" 2>/dev/null || true
}

cmd_start() {
  local id="${1:-}" script="${2:-}" signal="${3:-}" budget="${4:-}" secs="${5:-}" gpus="${6:-${ND_GPU_IDS:-}}"
  [ $# -ge 5 ] && [ $# -le 6 ] || die "usage: nd-session.sh start <run-id> <run-script> <nan-signal> <budget-usd> <max-seconds> [gpu-ids]"
  [ -f models.json ] || die "run from the MAD repo root (models.json not found in $(pwd))"
  command -v flock >/dev/null && command -v setsid >/dev/null && command -v timeout >/dev/null \
    || die "flock, setsid and timeout (util-linux/coreutils) are required"
  command -v claude >/dev/null || die "claude is not on PATH"
  [ -f "$script" ] || die "run script '$script' not found"
  [[ "$budget" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "budget-usd must be a number, got '$budget'"
  [[ "$secs" =~ ^[0-9]+$ ]] || die "max-seconds must be a whole number, got '$secs'"
  local script_abs
  script_abs="$(cd "$(dirname "$script")" && pwd)/$(basename "$script")"
  local dir
  dir="$(run_dir "$id")"
  [ ! -e "$dir" ] || die "run '$id' already exists at $dir; pick a new run-id"
  mkdir -p "$dir"

  local prompt
  prompt="Run /mad-debug-numeric on $script_abs. Your questions are answered up front, so do not wait for a person: how to run the model is that run script; the NaN signal is: $signal; use the defaults for every other setting (root cause and fix on, no ask-me stops); if the plan exceeds 8 node-hours, still run it and say so in the report. Write everything under tools/numeric-doctor/artifacts/. Finish by writing report.md and result.json in the artifact directory, and do not hand over interactively. Do not edit files outside tools/numeric-doctor/artifacts/ and the repo's own scripts."
  printf '%q ' claude -p "$prompt" --output-format json --allowed-tools "$TOOLS" \
    --permission-mode auto --max-budget-usd "$budget" > "$dir/cmd"
  echo >> "$dir/cmd"
  echo "$script_abs" > "$dir/run_script.path"

  # setsid gives the session its own process group so `stop` can signal all of it.
  # fd 9 holds the GPU lock until the session and its children exit.
  setsid nohup bash -c '
    dir=$1 lock=$2 secs=$3 gpus=$4
    shift 4
    exec 9>"$lock"
    flock 9
    date +%s > "$dir/started"
    if [ -n "$gpus" ]; then export GPU_IDS="$gpus"; fi
    timeout "$secs" "$@"
    echo $? > "$dir/exit_code.tmp" && mv "$dir/exit_code.tmp" "$dir/exit_code"
  ' nd-session "$dir" "$LOCK" "$secs" "$gpus" \
    claude -p "$prompt" --output-format json --allowed-tools "$TOOLS" \
    --permission-mode auto --max-budget-usd "$budget" > "$dir/log" 2>&1 < /dev/null &
  echo $! > "$dir/pid"
  echo "[nd-session] started '$id' (pid $(cat "$dir/pid")); budget \$$budget; timeout ${secs}s"
  echo "[nd-session] poll with: bash .claude/skills/mad-common/nd-session.sh wait $id"
}

cmd_wait() {
  local dir max end
  dir="$(existing_run_dir "${1:-}")"
  max="${2:-$MAX_WAIT}"
  [[ "$max" =~ ^[0-9]+$ ]] || die "max-seconds must be a whole number, got '$max'"
  [ "$max" -le "$MAX_WAIT" ] || max=$MAX_WAIT
  end=$((SECONDS + max))
  while [ ! -f "$dir/exit_code" ] && alive "$dir" && [ "$SECONDS" -lt "$end" ]; do
    sleep $(( end - SECONDS < 10 ? end - SECONDS : 10 ))
  done
  report "$dir"
}

cmd_stop() {
  local dir pid
  dir="$(existing_run_dir "${1:-}")"
  if alive "$dir"; then
    pid="$(cat "$dir/pid")"
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do alive "$dir" || break; sleep 1; done
    alive "$dir" && kill -KILL -- "-$pid" 2>/dev/null || true
    [ -f "$dir/exit_code" ] || echo stopped > "$dir/exit_code"
    echo "[nd-session] stopped '$1'."
  fi
  report "$dir"
}

case "${1:-}" in
  start)  shift; cmd_start "$@" ;;
  wait)   shift; cmd_wait "$@" ;;
  status) shift; report "$(existing_run_dir "${1:-}")" ;;
  stop)   shift; cmd_stop "$@" ;;
  *) die "usage: nd-session.sh start <run-id> <run-script> <nan-signal> <budget-usd> <max-seconds> | wait <run-id> [secs] | status <run-id> | stop <run-id>" ;;
esac
