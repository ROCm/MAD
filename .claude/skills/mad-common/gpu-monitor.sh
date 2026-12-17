#!/usr/bin/env bash
# Host-side GPU monitor for the mad-debug slowdown route.
#
# Samples the GPUs with `amd-smi metric --json` (through debug-tools.py sample)
# every few seconds while a training run goes on, and appends one CSV row per
# GPU. It reads counters only, so it does not hold the GPU lock and does not
# perturb the run the way a profiler does.
#
# Usage (from the MAD repo root):
#   gpu-monitor.sh start <run-id> [interval-s=5] [training-pid]
#   gpu-monitor.sh status <run-id>
#   gpu-monitor.sh stop <run-id>
#
# Output: .mad-debug/<run-id>/monitor.csv (columns: t, gpu, sclk_mhz, temp_c,
# power_w, util_pct, vram_pct, throttle, ecc_uncorrectable, iowait_pct,
# proc_rss_mb). The training-pid is optional: it gives the process's resident
# memory when the run is a host process (in a container it is blank).
set -euo pipefail

RUNS_DIR="${MAD_DEBUG_DIR:-.mad-debug}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOL="$HERE/debug-tools.py"

die() { echo "[gpu-monitor] $*" >&2; exit 2; }

run_dir() {
  [[ "${1:-}" =~ ^[A-Za-z0-9._-]+$ ]] || die "run-id must match [A-Za-z0-9._-]+, got '${1:-}'"
  echo "$RUNS_DIR/$1"
}
alive() { [ -f "$1/monitor.pid" ] && kill -0 "$(cat "$1/monitor.pid")" 2>/dev/null; }

cmd_start() {
  local id="${1:-}" interval="${2:-5}" pid="${3:-}"
  [ -n "$id" ] || die "usage: gpu-monitor.sh start <run-id> [interval-s] [training-pid]"
  [[ "$interval" =~ ^[0-9]+$ ]] && [ "$interval" -ge 1 ] || die "interval must be whole seconds >= 1"
  command -v amd-smi >/dev/null || die "amd-smi is not on PATH"
  [ -f "$TOOL" ] || die "debug-tools.py not found next to this script"
  local dir
  dir="$(run_dir "$id")"
  mkdir -p "$dir"
  if alive "$dir"; then
    echo "[gpu-monitor] '$id' is already running (pid $(cat "$dir/monitor.pid"))"
    return 0
  fi
  local csv="$dir/monitor.csv"
  local pidarg=""
  [ -n "$pid" ] && pidarg="--pid $pid"
  # setsid gives the sampler its own process group so `stop` can end all of it.
  setsid nohup bash -c '
    csv=$1 interval=$2 tool=$3 log=$4; shift 4
    while :; do
      # shellcheck disable=SC2086
      python3 "$tool" sample --csv "$csv" "$@" >>"$log" 2>&1 || echo "[gpu-monitor] sample failed at $(date +%T)" >>"$log"
      sleep "$interval"
    done
  ' gpu-monitor "$csv" "$interval" "$TOOL" "$dir/monitor.log" $pidarg \
    >/dev/null 2>&1 < /dev/null &
  echo $! > "$dir/monitor.pid"
  echo "[gpu-monitor] started '$id' every ${interval}s (pid $(cat "$dir/monitor.pid")); csv: $csv"
}

cmd_status() {
  local dir rows
  dir="$(run_dir "${1:-}")"
  if alive "$dir"; then state=running; else state=stopped; fi
  rows=0
  [ -f "$dir/monitor.csv" ] && rows=$(($(wc -l < "$dir/monitor.csv") - 1))
  echo "GPU_MONITOR_STATUS=$state rows=$rows csv=$dir/monitor.csv"
  tail -n 5 "$dir/monitor.log" 2>/dev/null || true
}

cmd_stop() {
  local dir pid
  dir="$(run_dir "${1:-}")"
  if alive "$dir"; then
    pid="$(cat "$dir/monitor.pid")"
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in 1 2 3 4 5; do alive "$dir" || break; sleep 1; done
    alive "$dir" && kill -KILL -- "-$pid" 2>/dev/null || true
    echo "[gpu-monitor] stopped '$1'."
  fi
  cmd_status "$1"
}

case "${1:-}" in
  start)  shift; cmd_start "$@" ;;
  status) shift; cmd_status "$@" ;;
  stop)   shift; cmd_stop "$@" ;;
  *) die "usage: gpu-monitor.sh start <run-id> [interval-s] [training-pid] | status <run-id> | stop <run-id>" ;;
esac
