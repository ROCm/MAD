#!/bin/bash
#SBATCH --job-name=nd-verify-nodes
#SBATCH --time=01:00:00
# debug-numeric step 6: does the reproducer reproduce on OTHER nodes? (`step6-finish.md`)  The package's own
# script runs as a vendor would (package_run.sh: empty environment, from the package's dir) on each of the
# job's K nodes at once -- distinct hosts by construction -- each on its own copy of the package (a run writes
# into its dir). A reproducer that reproduced only on the node 5b ran on looked complete and was not
# (2026-11-23: a stream-K GEMM band present on one node only).
#
#   PACKAGE=<extracted package dir> [SCRIPT=run.sh] [PACKAGE_ENV="K=V ..."] \
#     ND_ENV=<ARTIFACT_DIR>/env.sh scripts/nd submit --name nodes --gpus 8 --nodes 2 --exclusive \
#       --exclude <the 5b host> --step 'step6[G1]' -- verify_nodes.sh
#
# Per node: <ART>/verify_nodes/<job>/<host>.log (the package's output) and its verdict from the package's
# LADDER_RESULT= line (a native package's NATIVE_TOTAL=<hits>/<runs>: reproduced when hits > 0). Last line:
#   NODES_REPRODUCED=<k>/<K> hosts=<host>:<REPRODUCED|NOT_REPRODUCED|ERROR>,... [NODE_DEPENDENT]
# k < K with no ERROR = the node is a variable of the bug: ledger it, say it in the README, step 7 reads it.
set -u
# shellcheck disable=SC1091
source "${ND_REPO_HOST:?run through nd submit, or export ND_REPO_HOST}/scripts/env/lib.sh"
nd_job_init
P=${PACKAGE:?PACKAGE=<extracted package dir>}
P=$(cd -- "$P" && pwd -P) || nd_die "no package dir $PACKAGE"
[ -f "$P/${SCRIPT:-run.sh}" ] || nd_die "no ${SCRIPT:-run.sh} in $P"
K=${NODES:-${SLURM_JOB_NUM_NODES:-1}}
# independent runs, not one multi-rank job: no node may be ended because another finished first (nd_multinode's
# srun --wait grace, 60 s, killed the second node's replay mid-run -- 2026-11-24); 0 = srun waits for all
export ND_NODE_GRACE=0
nd_multinode "$K"
OUT=${OUT:-${ND_ART_HOST:-$PWD}/verify_nodes/${SLURM_JOB_ID:-$$}}
mkdir -p "$OUT" && chmod 777 "$OUT"
echo "verify on $K node(s): $ND_HOSTS  package=$P  out=$OUT"
# one task per node: copy the package, run it through package_run.sh, log per Slurm node name (a node's hostname can differ:
# Slurm reported one node under another node's hostname, 2026-11-24)
"${ND_LAUNCH[@]}" bash -c '
  h=${SLURMD_NODENAME:-$(hostname -s)}; d='"$OUT"'/pkg.$h
  rm -rf "$d" && cp -a '"$P"' "$d" && chmod -R a+rwX "$d"
  PACKAGE=$d SCRIPT='"${SCRIPT:-run.sh}"' bash '"$ND_REPO_HOST"'/scripts/jobs/package_run.sh > '"$OUT"'/$h.log 2>&1
  echo "NODE_DONE $h rc=$?"'
lrc=$?
# the node runs' Slurm step killed under the batch script (2026-12-01: `STEP <job>.0 ... CANCELLED ... DUE to
# SIGNAL Terminated`, both nodes mid-ladder): every node then reads ERROR, which is not the package's error
[ "$lrc" -ne 0 ] && echo "NODE_RUNS_TERMINATED launcher rc=$lrc: the node runs were stopped before their result -- resubmit; an ERROR below is not the package's"
k=0 n=0 errs=0 res=() kdiff=0
# the capture's kernel, as the package README records it (make_repro_readme.py: `* solution_index <n> ...`)
pkern=$(grep -m1 -oE 'solution_index:? *[0-9]+' "$P/README.md" 2>/dev/null | grep -oE '[0-9]+$')
for h in ${ND_HOSTS//,/ }; do
  n=$((n + 1)); f=$OUT/$h.log
  line=$(grep -hoE '^(LADDER_RESULT|REPRO_RESULT|NATIVE_TOTAL|MODCHECK_REPLAY_RESULT)=.*' "$f" 2>/dev/null | tail -n 1)
  case $line in
    # a module reproducer (step4-lockstep.md, modcheck_package.sh): WRONG = reproduced (2026-12-16: read as ERROR)
    MODCHECK_REPLAY_RESULT=WRONG*) v=REPRODUCED ;;
    MODCHECK_REPLAY_RESULT=CLEAN*) v=NOT_REPRODUCED ;;
    # ERROR: the replay's contention (a package built with CONTEND=..., baked into its run.sh) never loaded the GPU
    MODCHECK_REPLAY_RESULT=ERROR*) v=ERROR ;;
    NATIVE_TOTAL=*) h_=${line#NATIVE_TOTAL=}; n_=${h_#*/}; n_=${n_%% *}; h_=${h_%%/*}   # a native package: <hits>/<runs>
                    # copies that crashed or ran nothing make the total incomplete: not node evidence
                    if [[ $line == *" errors="* ]] || [ "${n_:-0}" = 0 ]; then v=ERROR
                    elif [ "${h_:-0}" -gt 0 ] 2>/dev/null; then v=REPRODUCED; else v=NOT_REPRODUCED; fi ;;
    *) v=$(sed -E 's/^[A-Z_]+=([A-Z_]+).*/\1/' <<<"$line") ;;
  esac
  case $v in
    REPRODUCED) k=$((k + 1)) ;;
    NOT_REPRODUCED|CLEAN|NOT_SET_UP) v=NOT_REPRODUCED ;;   # NOT_SET_UP: the futility stop, ran clean -- not a package error
    *) v=ERROR; errs=$((errs + 1)) ;;
  esac
  res+=("$h:$v")
  # the package ran and reproduced there: its image is there now and the node shows the bug, so later jobs
  # can pin it (missing, a verify job pulled the image elsewhere, 2026-12-07-3).  Not a NOT_REPRODUCED node:
  # pinned there a verify job's stock arm came back clean -- VOID (2026-12-07-4, a node picking another solution)
  [ "$v" = REPRODUCED ] && nd_note_image_node "$h"
  echo "  $h: ${line:-no result line -- read $f}"
  if [ "$v" = ERROR ]; then
    # a node run cut short shows no result line; this site records preempted and finished jobs alike as
    # PREEMPTED 0:0 (sched_slurm.sh), so say what the log ends with -- a preemption read as a package
    # error once (2026-12-01: resubmitted, 2/2)
    echo "    last lines: $(tail -n 2 "$f" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
    echo "    cut short (preemption, walltime)? resubmit before reading it as the package's error"
  fi
  # a node that picks another kernel for the shape is not a load question (2026-12-01: two nodes chose
  # solution 13995 where the capture's had the faulty one; the summary sent the run to step5-pressure)
  nk=$(grep -h -m1 -oE '^solution_index: *[0-9]+' "$OUT"/pkg."$h"/out/kernel.*.txt 2>/dev/null | head -1 | grep -oE '[0-9]+$')
  if [ -n "$pkern" ] && [ -n "$nk" ] && [ "$nk" != "$pkern" ]; then
    kdiff=$((kdiff + 1))
    echo "    KERNEL_DIFFERS: this node ran solution $nk, the capture's was $pkern -- a different kernel was selected"
    echo "    (compare $OUT/pkg.$h/out/kernel.*.txt with the README's; a grouped GEMM's file names ONE group's)"
  fi
done
tag=""; [ "$errs" = 0 ] && [ "$k" -lt "$n" ] && [ "$k" -gt 0 ] && tag=" NODE_DEPENDENT"
[ "$errs" = 0 ] && [ "$k" = 0 ] && tag=" REPRODUCES_NOWHERE_ELSE"
[ "$kdiff" -gt 0 ] && tag="$tag KERNEL_DIFFERS"
echo "NODES_REPRODUCED=$k/$n hosts=$(IFS=,; echo "${res[*]}")$tag"
# ledgered here, not left to the agent (2026-12-01: a run added it by hand); under nd submit --step
L=${ND_ART_HOST:-}/ledger.md
[ -f "$L" ] && python3 "$ND_REPO_HOST/scripts/ledger.py" "$L" note "${ND_STEP:-step6}" \
  "NODES_REPRODUCED=$k/$n hosts=$(IFS=,; echo "${res[*]}")$tag job=${SLURM_JOB_ID:-local} package=$P" >/dev/null 2>&1
# the verdict is the NODES_REPRODUCED line: without a ledger the `[ -f ] &&` above returned 1 and the job read
# FAILED although every node reproduced (2026-12-17)
exit 0
