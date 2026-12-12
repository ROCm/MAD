#!/bin/bash
# Offline check of how a launcher ends a job, and of the colocated launcher end to end.
#   - cluster_job_verdict (cluster.sh): the CSV is published first, then the job fails
#     on a node's non-zero exit, on missing results, or on any FAILURE row.
#   - run_multinode.slurm, run against stand-in srun / docker / hostname / fuser: the
#     container's exit status reaches the job, the teardown runs on a cancel during the
#     run, the barrier port is per job, the PP default is the node count, the MoRI
#     and fabric env reach the container, and a MAD_CONFIG-only card is refused.
# No cluster, no GPUs, no docker.
set -u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# A stand-in "long" run: 30 s, with a fraction unique to this test run so its
# leftovers can be found and killed without touching anything else. A cancelled
# run's other ranks may start theirs after the cancel, so they are killed on exit.
_LONG_SLEEP="30.$$"
TMP="$(mktemp -d)"; trap 'pkill -xf "sleep ${_LONG_SLEEP}" 2>/dev/null; rm -rf "$TMP"' EXIT
pass=0; fail=0
_ok()  { printf "  PASS  %s\n" "$1"; pass=$((pass+1)); }
_bad() { printf "  FAIL  %s\n" "$1"; fail=$((fail+1)); }
_is()  { [ "$1" = "$2" ] && _ok "$3" || { _bad "$3"; printf "        got:  %s\n        want: %s\n" "$1" "$2"; }; }
_has() { case "$1" in *"$2"*) _ok "$3" ;; *) _bad "$3"; printf "        missing: %s\n" "$2" ;; esac; }
_hasnot() { case "$1" in *"$2"*) _bad "$3"; printf "        unexpected: %s\n" "$2" ;; *) _ok "$3" ;; esac; }

CSV_OK='model,performance,metric,status\nm,1.0,tok/s,SUCCESS\n'
CSV_FAIL='model,performance,metric,status\nm,1.0,tok/s,SUCCESS\nm,0,tok/s,FAILURE\n'

echo "=== cluster_job_verdict ==="
_verdict() { # srun_rc csv(or empty) [require]
    local d="$TMP/v.$RANDOM"; mkdir -p "$d/logs"
    [ -n "$2" ] && printf "%b" "$2" > "$d/logs/perf.csv"
    env -i PATH="$PATH" HOME="$TMP" bash -c '. "$0" >/dev/null 2>&1; cluster_job_verdict "$1" "$2" "$3" ${4:+"$4"} >/dev/null 2>&1; echo "rc=$?"' \
        "$DIR/common/cluster.sh" "$1" "$d/logs/perf.csv" "$d/perf_M.csv" "${3:-}"
    [ -f "$d/perf_M.csv" ] && echo published || echo unpublished
}
_is "$(_verdict 0 "$CSV_OK" | tr '\n' ' ')"   "rc=0 published "   "all rows SUCCESS: passes, CSV published"
_is "$(_verdict 0 "$CSV_FAIL" | tr '\n' ' ')" "rc=1 published "   "a FAILURE row fails the job, CSV still published"
_is "$(_verdict 137 "$CSV_OK" | tr '\n' ' ')" "rc=137 published " "a node's exit status fails the job, CSV still published"
_is "$(_verdict 0 "" | tr '\n' ' ')"          "rc=1 unpublished " "no results fails the job"
_is "$(_verdict 0 "" 0 | tr '\n' ' ')"        "rc=0 unpublished " "no results passes when none were required"
CSV_HEADER='model,performance,metric,status\n'
_is "$(_verdict 0 "$CSV_HEADER" | tr '\n' ' ')"   "rc=1 published "   "a header and no rows is no result: fails the job"
_is "$(_verdict 0 "$CSV_HEADER" 0 | tr '\n' ' ')" "rc=0 published "   "...unless no results were required"

echo ""
echo "=== cluster.sh leaves PP_SIZE to the colocated launcher ==="
_is "$(env -i PATH="$PATH" HOME="$TMP" bash -c '. "$0" >/dev/null 2>&1; echo "${PP_SIZE-unset}"' "$DIR/common/cluster.sh")" \
    "unset" "cluster.sh does not default PP_SIZE"

echo ""
echo "=== run_multinode.slurm, end to end with stand-ins ==="
B="$TMP/bin"; mkdir -p "$B" "$TMP/model" "$TMP/nvme" "$TMP/shared" "$TMP/jit"
cat > "$B/srun" <<'EOF'
#!/bin/bash
# Runs the bash -c body once per node of --nodelist, as SLURM_PROCID 0..n-1.
nl=""; body=""
while [ $# -gt 0 ]; do
    case "$1" in --nodelist=*) nl="${1#*=}" ;; bash) shift; [ "$1" = -c ] && shift; body="$1"; break ;; esac
    shift
done
i=0; rc=0
for n in ${nl//,/ }; do SLURM_PROCID=$i bash -c "$body" || rc=$?; i=$((i+1)); done
exit $rc
EOF
cat > "$B/docker" <<'EOF'
#!/bin/bash
echo "docker $*" >> "$STUB_LOG"
if [ "$1" = run ]; then
    mkdir -p "$LOG_PATH/$SLURM_JOB_ID"
    [ -n "${STUB_CSV:-}" ] && printf "%b" "$STUB_CSV" > "$LOG_PATH/$SLURM_JOB_ID/perf.csv"
    [ -n "${STUB_SLEEP:-}" ] && sleep "$STUB_SLEEP"
    exit "${STUB_DOCKER_RC:-0}"
fi
exit 0
EOF
printf '#!/bin/bash\n[ "$1" = -I ] && echo 10.0.0.1 || echo node\n' > "$B/hostname"
printf '#!/bin/bash\necho "fuser $*" >> "$STUB_LOG"\n' > "$B/fuser"
# `scontrol show hostnames LIST`, for a launcher that expands the nodelist with it.
printf '#!/bin/bash\n[ "$1 $2" = "show hostnames" ] && tr , "\\n" <<<"$3"\n' > "$B/scontrol"
chmod +x "$B"/*

_colo() { # [VAR=value ...] -> runs the launcher; prints its exit status; stand-in log in $TMP/run/stub.log
    rm -rf "$TMP/run"; mkdir -p "$TMP/run/logs"
    ( cd "$TMP/run" && env -i PATH="$B:$PATH" HOME="$TMP" USER=t STUB_LOG="$TMP/run/stub.log" \
        LOG_PATH="$TMP/run/logs" SLURM_JOB_ID=4242 SLURM_NNODES=2 SLURM_JOB_NODELIST=nodeA,nodeB \
        DOCKER_IMAGE_NAME=img MODEL_NAME=M MODEL_PATH="$TMP/model" MAD_GPU_ARCH=gfx950 \
        CLUSTER_SYSFS_IB="$TMP/none" NVME_ROOT="$TMP/nvme" SHARED_MOUNT="$TMP/shared" JIT_CACHE_HOST="$TMP/jit" STUB_CSV="$CSV_OK" "$@" \
        bash "$DIR/vllm_multinode/run_multinode.slurm" > "$TMP/run/out.txt" 2>&1; echo $? )
}
_stub() { cat "$TMP/run/stub.log" 2>/dev/null; }

_is "$(_colo)" "0" "2 nodes, no PP_SIZE given: runs (PP defaults to the node count)"
_has "$(_stub)" "-e PP_SIZE=2 " "PP_SIZE=2 reaches the container"
_has "$(_stub)" "-e CONTAINER_BARRIER_PORT=25242 " "barrier port derived from the job id"
_hasnot "$(_stub)" "fuser" "nothing is killed on a fixed port"
_has "$(_stub)" "set -o pipefail" "the container command keeps the server's exit status through tee"
_has "$(cat "$TMP/run/perf_M.csv" 2>/dev/null)" "SUCCESS" "perf CSV published to the job directory"
_hasnot "$(_stub)" "PYTORCH_HIP_ALLOC_CONF" "no MoRI backend: no MoRI platform env"
_hasnot "$(_stub)" "-e NCCL_IB_GID_INDEX=" "unknown fabric: cluster.sh fallbacks are not forwarded"

_is "$(_colo STUB_DOCKER_RC=3)" "3" "a container that exits 3 fails the job with 3"
_has "$(cat "$TMP/run/perf_M.csv" 2>/dev/null)" "SUCCESS" "...and its CSV is still published"
_is "$(_colo STUB_CSV="$CSV_FAIL")" "1" "a FAILURE row fails the job"
_is "$(_colo STUB_CSV=)" "1" "no results fails the job"

_is "$(_colo MODEL_NAME= MAD_CONFIG=mad-config.kimi-k3.yaml)" "1" "a MAD_CONFIG card without MODEL_NAME stops at once"
_has "$(cat "$TMP/run/out.txt")" "MODEL_NAME is empty" "...and says what is missing"
_hasnot "$(_stub)" "docker run" "...before any container starts"

_colo ALL2ALL_BACKEND=mori_low_latency PYTORCH_ALLOC_CONF=custom NCCL_SOCKET_IFNAME=ens3 >/dev/null
_has "$(_stub)" "-e PYTORCH_HIP_ALLOC_CONF=expandable_segments:False " "MoRI backend: moriio.env reaches the container"
_has "$(_stub)" "-e PYTORCH_ALLOC_CONF=custom " "...a submit-time value wins over the file"
_has "$(_stub)" "-e MORI_GPU_ARCHS=gfx950 " "...MORI_GPU_ARCHS follows the detected GPU"
_has "$(_stub)" "-e NCCL_SOCKET_IFNAME=ens3 " "a passed fabric setting reaches the container"

# A cancel during the run: the teardown is installed before srun, so it runs.
rm -rf "$TMP/run"; mkdir -p "$TMP/run/logs"
( cd "$TMP/run" && exec env -i PATH="$B:$PATH" HOME="$TMP" USER=t STUB_LOG="$TMP/run/stub.log" \
    LOG_PATH="$TMP/run/logs" SLURM_JOB_ID=4242 SLURM_NNODES=2 SLURM_JOB_NODELIST=nodeA,nodeB \
    DOCKER_IMAGE_NAME=img MODEL_NAME=M MODEL_PATH="$TMP/model" MAD_GPU_ARCH=gfx950 \
    CLUSTER_SYSFS_IB="$TMP/none" NVME_ROOT="$TMP/nvme" SHARED_MOUNT="$TMP/shared" JIT_CACHE_HOST="$TMP/jit" STUB_SLEEP="$_LONG_SLEEP" \
    bash "$DIR/vllm_multinode/run_multinode.slurm" > "$TMP/run/out.txt" 2>&1 ) &
_lp=$!
for _i in $(seq 1 50); do grep -q "docker run" "$TMP/run/stub.log" 2>/dev/null && break; sleep 0.2; done
kill -TERM "$_lp"; wait "$_lp"; _rc=$?
_is "$_rc" "143" "TERM during the run ends the job with 143"
_has "$(_stub)" "docker stop colocated_M_4242" "TERM during the run stops the containers"
# Only this test's own stand-in sleeps (the TERM leaves them orphaned), never
# another process on the machine that happens to run `sleep 30`.
pkill -xf "sleep ${_LONG_SLEEP}" 2>/dev/null

echo ""
echo "=== run_xPyD_models.slurm (vLLM disagg): ports and containers of this job only ==="
# On a copy of scripts/: this launcher publishes its CSV into its own directory.
cp -a "$DIR" "$TMP/scripts"
cp -a "$DIR/../compat" "$TMP/compat"     # the platform and fabric catalog cluster.sh reads
rm -rf "$TMP/run"; mkdir -p "$TMP/run/logs"
( cd "$TMP/run" && env -i PATH="$B:$PATH" HOME="$TMP" USER=t STUB_LOG="$TMP/run/stub.log" \
    LOG_PATH="$TMP/run/logs" SLURM_JOB_ID=4242 SLURM_NNODES=2 SLURM_JOB_NODELIST=nodeA,nodeB \
    DOCKER_IMAGE_NAME=img MODEL_NAME=DeepSeek-V3 MODEL_PATH="$TMP/model" MAD_GPU_ARCH=gfx942 xP=1 yD=1 \
    RUN_MORI=1 WIDE_EP=1 CLUSTER_SYSFS_IB="$TMP/none" NVME_ROOT="$TMP/nvme" SHARED_MOUNT="$TMP/shared" \
    JIT_CACHE_HOST="$TMP/jit" STUB_CSV="$CSV_OK" \
    bash "$TMP/scripts/vllm_dissag/run_xPyD_models.slurm" > "$TMP/run/out.txt" 2>&1 )
_has "$(_stub)" "-e BARRIER_PORT=25242 " "rixl barrier port derived from the job id"
_has "$(_stub)" "-e BARRIER_PORT_MORI=25242 " "moriio barrier port derived from the job id"
_hasnot "$(_stub)" "fuser" "nothing is killed on a fixed port"
_has "$(_stub)" "docker ps -q --filter label=mad.launcher=vllm_disagg --filter label=mad.user=" "only this launcher's and this user's leftover containers are stopped"
_hasnot "$(_stub)" "name=^container_" "...not every container_* on the node"
_has "$(_stub)" "--label mad.launcher=vllm_disagg --label mad.user=" "...and the containers it starts carry those labels"

echo ""
echo "=== the NIAH wrapper leaves max_tokens to benchmark_niah.py ==="
# The chat harness's own default (8192) applies: a reasoning model needs room for its trace
# before the answer (Kimi-K3 at 2048 scored 1/10 on two of four lengths, cut off mid-trace).
_chat="$(sed -n '/^else$/,/^fi$/p' "$DIR/vllm_dissag/benchmark_niah.sh" | grep -v '^ *#')"
_has    "$_chat" "benchmark_niah.py" "the chat path runs benchmark_niah.py"
_hasnot "$_chat" "NIAH_MAXTOK=" "benchmark_niah.sh does not override NIAH_MAXTOK on the chat path"
_has "$(grep '^MAXTOK' "$DIR/vllm_dissag/benchmark_niah.py")" '"8192"' "benchmark_niah.py defaults to 8192"
_has "$(sed -n '/NIAH_METHOD:-/,/^else$/p' "$DIR/vllm_dissag/benchmark_niah.sh")" "benchmark_niah_methods.py" "NIAH_METHOD selects the prompt-method harness"

echo "======================================================"
echo "  launcher_verdict_assert: ${pass} passed, ${fail} failed"
echo "======================================================"
[[ "$fail" == "0" ]]
