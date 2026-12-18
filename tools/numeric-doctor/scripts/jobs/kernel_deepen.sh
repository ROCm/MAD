#!/bin/bash
#SBATCH --job-name=nd-kernel-deepen
#SBATCH --nodes=1
#SBATCH --time=01:00:00
# The kernel lane's deep job (reference/kernel-lane.md): after a module probe `MODULE_PROBE_RESULT=WRONG` (or an op
# check `OP_PROBE_RESULT=WRONG`), everything step 7 measures on the GPU, in one whole-node job, chosen by what the
# probe found (scripts/kernel_lane.py deepen):
#   GEMMs in the WRONG capsules -> ONE hipBLASLt solution sweep over every GEMM key of every WRONG capsule
#     (gemm_solution_sweep.py; a capsule whose keys another holds is not swept again), the pin file merged; then the
#     patch sweep (wait / barrier mutators incl. growth and the back-edge barrier, native_sweep.py with a
#     modcheck_replay.py trial, one mutator per GPU) on the WRONG family's default kernel, the weakest CLEAN mutator
#     localised per site, and a persistent overlay of the minimal CLEAN patch (fix_overlay.py);
#   no GEMM (a compiled / Triton module) -> scripts/kernel_diff.py when present (KDIFF_ARGS: its arguments);
#   an op outside every module -> its op capsule (<PROBE_DIR>/A/opcheck_<op>_<i>.pt) is one more WRONG capsule: the
#     same sweep over its key (KERNEL_DEEPEN_OP ... key=.. sol=<the default>; OP_ITERS iterations when a stock replay
#     of OP_ITERS is WRONG in each, bit-identical: deterministic), the patch sweep unless its default is
#     WRONG in every iteration, bit-identical, at the op check's bound (PATCH_DETERMINISTIC=1: anyway); without a
#     capsule (over the size cap) the solution its shapes dispatch on random data.
# The probe's contention (`gated=contention`: the mode it failed in) and dynamic compile (`gated=dynamic`) are carried
# to every replay.
#
#   PROBE_DIR=<ART>/diff/<probe job> [CANDS='<name>=<VAR=V ...>;...' (the probe's fixed_by variants: PROBE_ENV's)]
#   [ITERS=300] [MAX_PER_KEY=40] [BUDGET_MIN=30] [PATCH_ITERS=300] [PATCH_TOP=1] [NO_PATCH=1] [LOCALISE_MAX=16]
#   [MODULE=<m>] [CONTEND=none|side-stream|process] [DYNAMIC=1] [OP_ITERS=20] [PATCH_DETERMINISTIC=1] [OUT=<PROBE_DIR>/kernel_lane]
#     ND_ENV=<ARTIFACT_DIR>/env.sh nd submit --name deepen --gpus 8 --exclusive --time 01:00:00 --step step7 -- kernel_deepen.sh
#
# Output (the job log; everything also in <OUT>/deepen.json):
#   KERNEL_DEEPEN_KEYS module=<m> keys=<n>            the GEMM keys each WRONG capsule dispatches
#   KERNEL_DEEPEN_OP capsule=<opcheck_..pt> op=<op> shapes=<..> key=<key> sol=<default idx> near=<2^k|-> ...
#   KERNEL_DEEPEN_SOLSWEEP module=<m> keys=<n> SOLSWEEP_RESULT=WRONG_SET n=.. sols=.. common=.. families=.. shared=..
#   KERNEL_DEEPEN_PINCHECK module=<m> SOLSWEEP_PIN_CHECK=CLEAN|WRONG bad=<k>/<N> ...
#   KERNEL_DEEPEN_WRONG_DEFAULT key=<op>,<params> sol=<idx> bad=<k>/<N> results=<r> kernel=<name>
#   KERNEL_DEEPEN_PATCH sol=<idx> mut=<mutator[@addr]> outcome=CLEAN|WRONG|UNDERPOWERED|VOID|TIMEOUT|ERROR bad=<k>/<N> ...
#   KERNEL_DEEPEN_PATCH_MIN sol=<idx> minimal=<rows> sites=<0x..> overlay=<libpath> READBACK=OK|FAIL ...
#   KERNEL_DEEPEN_CANDS='<name>=<VAR=V ...>;...'     -> CANDS= of kernel_fix.sh and ENV_ARMS= of the seeds wave
#   KERNEL_DEEPEN_RESULT=<GEMM|COMPILED|OP|NO_TARGET|ERROR> ... json=<OUT>/deepen.json
set -u
# shellcheck disable=SC1091
source "${ND_REPO_HOST:?run through nd submit, or export ND_REPO_HOST}/scripts/env/lib.sh"
nd_job_init
: "${PROBE_DIR:?PROBE_DIR=<ART>/diff/<the probe job>}"
ART=${ND_ART_HOST:-}
[ -d "$PROBE_DIR" ] || PROBE_DIR=$ART/$PROBE_DIR
[ -f "$PROBE_DIR/probe.txt" ] || [ -f "$PROBE_DIR/opprobe.txt" ] || nd_die "PROBE_DIR=$PROBE_DIR: no probe.txt / opprobe.txt"
OUT=${OUT:-$PROBE_DIR/kernel_lane}
mkdir -p "$OUT" && chmod 777 "$OUT"
args=(deepen --probe "$(rt_path "$PROBE_DIR")" --out "$(rt_path "$OUT")" --iters "${ITERS:-300}"
      --max-per-key "${MAX_PER_KEY:-40}" --budget-min "${BUDGET_MIN:-30}" --patch-iters "${PATCH_ITERS:-300}"
      --patch-top "${PATCH_TOP:-1}" --localise-max "${LOCALISE_MAX:-16}")
[ -n "${CANDS:-}" ] && args+=(--cands "$CANDS")
[ -n "${MODULE:-}" ] && args+=(--module "$MODULE")
[ -n "${CONTEND:-}" ] && args+=(--contend "$CONTEND")
[ "${DYNAMIC:-0}" = 1 ] && args+=(--dynamic)
[ "${NO_PATCH:-0}" = 1 ] && args+=(--no-patch)
[ "${PATCH_DETERMINISTIC:-0}" = 1 ] && args+=(--patch-deterministic)
[ -n "${OP_ITERS:-}" ] && args+=(--op-iters "$OP_ITERS")
echo "[$(date)] kernel_deepen host=$(hostname -s) job=${SLURM_JOB_ID:-local} probe=$PROBE_DIR out=$OUT"
t0=$SECONDS
# in the background with a TERM trap (exec.sh): a walltime warning stops the sweep gracefully
"$ND" run --gpus all ${KDIFF_ARGS:+--env "KDIFF_ARGS=$KDIFF_ARGS"} --env PYTHONUNBUFFERED=1 -- \
  "python3 \$ND_REPO/scripts/kernel_lane.py $(printf '%q ' "${args[@]}")" > >(tee "$OUT/deepen.log") 2>&1 &
c=$!
trap 'echo "[$(date)] TERM -- stopping"; kill -TERM $c 2>/dev/null' TERM INT
nd_wait_pid $c; rc=$?
echo "KERNEL_DEEPEN_TIME seconds=$((SECONDS - t0)) rc=$rc"
LEDGER=${LEDGER:-$ART/ledger.md}
sleep 1   # tee drains
last=$(grep -h '^KERNEL_DEEPEN_RESULT=' "$OUT/deepen.log" 2>/dev/null | tail -1)
[ -f "$LEDGER" ] && [ -n "$last" ] && python3 "$ND_REPO_HOST/scripts/ledger.py" "$LEDGER" note "${STEP:-step7[G1]}" "$last" >/dev/null
exit $rc
