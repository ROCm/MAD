#!/bin/bash
#SBATCH --job-name=nd-session
#SBATCH --nodes=1
#SBATCH --time=03:00:00
# The warm session's holder job (`nd session start`, never submitted by hand): one node held for an
# investigation.  It makes every given profile's image usable on the node (`nd prepare`: pull / load), records
# the node in <ART>/jobs/<name>.session (node=, gpus=, images=pulling|ready|failed), then waits a BOUNDED
# time (the job's walltime) while `nd x` runs commands on the node as job steps (srun --overlap).
#
#   ND_SESSION_NAME=<name> ND_SESSION_ENVS='<env.sh> ...' ND_SESSION_LIFE=<seconds>   (set by nd session start)
#
# TERM (nd session stop, or the walltime warning --signal=B:TERM@60): removes the containers of this session's
# `nd x` commands (a container is the docker daemon's child -- a killed step would leave it pinning HBM),
# then exits; Slurm ends the job and frees the node.
set -uo pipefail
# shellcheck disable=SC1091
source "${ND_REPO_HOST:?run through nd session start}/scripts/env/lib.sh"
: "${ND_SESSION_NAME:?run through nd session start}"
nd_job_init
jd=$(nd_jobs_dir); mk=$jd/$ND_SESSION_NAME.session; jid=${SLURM_JOB_ID:-$$}
life=${ND_SESSION_LIFE:-10800} st0=$(date +%s)
cleanup() {
  echo "[$(date)] session $ND_SESSION_NAME ($jid) ending: removing its nd x containers"
  if command -v docker >/dev/null 2>&1; then
    docker ps -aq --filter "name=ndx-$jid-" 2>/dev/null | xargs -r docker rm -f >/dev/null 2>&1
  fi
  sed -i 's/^state=.*/state=ended/' "$mk" 2>/dev/null
  exit 0
}
trap cleanup TERM INT
w() { printf 'job=%s\nnode=%s\ngpus=%s\nimages=%s\nstarted=%s\nlife=%s\nstate=%s\n%s' "$jid" "$(hostname -s)" \
        "$(nd_ngpus)" "$1" "$st0" "$life" "${2:-up}" "${3:-}" > "$mk.tmp" && mv -f "$mk.tmp" "$mk"; }
echo "[$(date)] session $ND_SESSION_NAME host=$(hostname -s) job=$jid life=${life}s"
w pulling
envs=${ND_SESSION_ENVS:-${ND_ENV:-}}
fail="" t0=$SECONDS
# each profile alone: the job's environment holds the submitting profile's values, and a caller's value wins
# over a profile file's (nd_load_profile) -- without the -u list every image would be the first profile's
# (side by side: two 45 GB pulls overlap)
pids=() fs=()
for f in $envs; do
  # shellcheck disable=SC2046
  env $(nd_profile_unset_args "$f" "${ND_ENV:-}") ND_ENV="$f" "$ND" prepare & pids+=($!); fs+=("$f")
done
for i in "${!pids[@]}"; do nd_wait_pid "${pids[$i]}" || fail="$fail ${fs[$i]}"; done
if [ -n "$fail" ]; then
  # the node is freed at once: a session whose image cannot be had holds a node for nothing
  w failed ended "failed=$fail"$'\n'; echo "SESSION_IMAGES=FAILED$fail"; exit 1
else
  w ready up "prepare_secs=$((SECONDS - t0))"$'\n'; echo "SESSION_IMAGES=READY secs=$((SECONDS - t0))"
fi
# An nd x container whose `nd run` is gone (its step was killed: an interrupted nd x, a TERM to srun) runs on as the
# docker daemon's child and holds its GPU: removed here, every 30 s.  The `nd run` and its `docker run` client
# carry --name <container> on their command lines.
reap() {
  command -v docker >/dev/null 2>&1 || return 0
  local c
  for c in $(docker ps --filter "name=ndx-$jid-" --format '{{.Names}}' 2>/dev/null); do
    pgrep -u "$(id -u)" -f -- "--name $c( |\$)" >/dev/null 2>&1 && continue
    sleep 2; pgrep -u "$(id -u)" -f -- "--name $c( |\$)" >/dev/null 2>&1 && continue   # (a run just starting)
    echo "[$(date)] reaping $c: its nd run is gone"; docker rm -f "$c" >/dev/null 2>&1
  done
}
# bounded: the walltime ends it anyway; `sleep & wait` so TERM is handled at once
for _ in $(seq $(( life / 30 + 1 ))); do sleep 30 & wait $!; reap; done
cleanup
