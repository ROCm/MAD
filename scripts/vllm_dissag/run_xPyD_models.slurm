#!/bin/bash
#SBATCH --job-name=vllm-pd    # Specify a custom string for your slurm batch job
#SBATCH -N 2                  # Default 2 nodes (1P/1D); override with sbatch -N for larger topologies
#SBATCH --ntasks-per-node=1
#SBATCH --spread-job
#SBATCH --gres=gpu:8      # Request 8 GPUs and 8 NICs (use --gres if specific GPU resources are needed)
#SBATCH --time=24:00:00         # Set a time limit for the job (HH:MM:SS)
#SBATCH --output="/shared_inference/%u/model_blog_logs/slurm-%j.out"
#SBATCH --error="/shared_inference/%u/model_blog_logs/slurm-%j.err"


# ------------------------
# Auto-detect and cd to the script directory so that $(pwd) always
# points to the folder containing the server scripts, regardless of
# where the user called sbatch from.
#
# Priority:
# 1. BASH_SOURCE — works for direct invocation (bash script.sh)
# 2. SLURM_SUBMIT_DIR + script path — when sbatch submits from repo root,
#    SLURM_SUBMIT_DIR is the CWD, not the script dir. Append the relative
#    path from the SBATCH command to get the actual script directory.
# 3. SLURM_SUBMIT_DIR alone — last resort (assumes sbatch was run from
#    the script directory).
# ------------------------
_resolve_script_dir() {
    # Try BASH_SOURCE first (works for direct invocation)
    if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
        local _d
        _d="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
        if [[ -n "$_d" && -f "$_d/vllm_disagg.sh" ]]; then
            echo "$_d"
            return 0
        fi
    fi

    # Try SLURM_SUBMIT_DIR + relative script path
    # When madengine does: sbatch scripts/vllm_dissag/run_xPyD_models.slurm
    # SLURM_SUBMIT_DIR = repo root, so we need to append the dirname
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        local _candidate="$SLURM_SUBMIT_DIR/scripts/vllm_dissag"
        if [[ -f "$_candidate/vllm_disagg.sh" ]]; then
            echo "$_candidate"
            return 0
        fi
        # Maybe they ran sbatch from the script dir itself
        if [[ -f "$SLURM_SUBMIT_DIR/vllm_disagg.sh" ]]; then
            echo "$SLURM_SUBMIT_DIR"
            return 0
        fi
    fi

    # Fallback
    echo "."
    return 1
}

SCRIPT_DIR="$(_resolve_script_dir)"
cd "$SCRIPT_DIR" || { echo "Error: cannot cd to $SCRIPT_DIR" >&2; exit 1; }

# Site config: filesystem roots, partition, fabric device, ports, timeouts.
# Sourced, so `environment > these defaults`, which is what lets plain
# sbatch and madengine drive this script identically -- both speak only
# environment variables, and this file just fills what neither of them set.
# Model-specific performance flags stay in models.yaml, not here.
MAD_SCRIPTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [ ! -f "${MAD_SCRIPTS_DIR}/common/cluster.sh" ]; then
    echo "Error: missing ${MAD_SCRIPTS_DIR}/common/cluster.sh" >&2
    exit 1
fi
. "${MAD_SCRIPTS_DIR}/common/cluster.sh"

REQUIRED_FILES=("vllm_disagg.sh" "parallelism.sh" "connectors/rixl.sh" "connectors/moriio.sh" "models.yaml" "benchmark_xPyD.sh" "parse_to_csv.py" "socket_barrier.py" "socket_wait.py" "connectors/moriio.env" "connectors/rixl.env")
for f in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "$f" ]]; then
        echo "Error: Required file '$f' not found in $(pwd)." >&2
        echo "Please run sbatch from the scripts/vllm_dissag/ directory, e.g.:" >&2
        echo "  cd MAD/scripts/vllm_dissag && sbatch run_xPyD_models.slurm" >&2
        exit 1
    fi
done
echo "Running from: $(pwd)"

# ------------------------
# Print current time in UTC and PST formats
# ------------------------
echo "=== Job Start Time ==="
echo "UTC Time: $(TZ=UTC date '+%Y-%m-%d %H:%M:%S %Z')"
echo "PST Time: $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S %Z')"
echo "======================="
echo ""

# Define valid model names (must have a models.yaml entry)
VALID_MODELS=( \
    "Llama-3.1-405B-Instruct-FP8-KV" \
    "amd-Llama-3.3-70B-Instruct-FP8-KV" \
    "DeepSeek-V3" \
    "DeepSeek-V3-5layer" \
    "gpt-oss-120b" \
    "DeepSeek-R1" \
    "Qwen3-32B" \
    "Qwen3-30B-A3B" \
    "GLM-5.1-FP8" \
    "Kimi-K3" \
    "Kimi-K3-MXFP4" \
    "Kimi-K3-MXFP4-MI355X" \
    "DeepSeek-V4-Flash-FP8" \
    "DeepSeek-V4-Pro-FP8" \
    "GLM-5.3-Flash-FP8-gfx942" \
    "GLM-5.3-Flash-MXFP4-gfx942" \
    "Kimi-K3.1-Pro-gfx942" \
    "Kimi-K3.1-Pro-gfx942-dspark" \
)

# Models allowed for CONNECTOR=moriio WIDE_EP=1 (MoRI-EP; legacy RUN_MORI=1)
MORI_EP_VALID_MODELS=( \
    "DeepSeek-V3" \
    "DeepSeek-V3-5layer" \
    "DeepSeek-R1" \
    "GLM-5.1-FP8" \
    "Kimi-K3" \
    "Kimi-K3-MXFP4" \
    "Kimi-K3-MXFP4-MI355X" \
    "DeepSeek-V4-Flash-FP8" \
    "DeepSeek-V4-Pro-FP8" \
    "GLM-5.3-Flash-FP8-gfx942" \
    "GLM-5.3-Flash-MXFP4-gfx942" \
)

# Models allowed for CONNECTOR=rixl WIDE_EP=1 EP_BACKEND=deepep (legacy RUN_DEEPEP=1)
DEEPEP_VALID_MODELS=( \
    "DeepSeek-V3" \
    "DeepSeek-V3-5layer" \
    "DeepSeek-R1" \
)


validate_model_name() {
  local is_valid_model=false

  for model in "${VALID_MODELS[@]}"; do
    if [[ "$MODEL_NAME" == "$model" ]]; then
      is_valid_model=true
      break
    fi
  done

  if ! $is_valid_model; then
    printf "Error: Invalid MODEL_NAME: '%s'\nValid models are:\n" "$MODEL_NAME"
    for model in "${VALID_MODELS[@]}"; do
      printf "  - %s\n" "$model"
    done
    exit 1
  fi

  echo "MODEL_NAME '$MODEL_NAME' is valid."
  return 0
}

validate_model_name "${MODEL_NAME}"

model_allows_mori_ep() {
  local m="$1"
  for x in "${MORI_EP_VALID_MODELS[@]}"; do
    [[ "$m" == "$x" ]] && return 0
  done
  return 1
}

model_allows_deepep() {
  local m="$1"
  for x in "${DEEPEP_VALID_MODELS[@]}"; do
    [[ "$m" == "$x" ]] && return 0
  done
  return 1
}

# ---------------------------------------------------------------------------
# Axis selection -> single launcher (vllm_disagg.sh).
# Two axes: CONNECTOR={rixl|moriio} x WIDE_EP={0=TP|1=wideEP}; EP_BACKEND only
# when WIDE_EP=1 (rixl->deepep, moriio->mori). Legacy RUN_MORI / RUN_DEEPEP are
# still honored via a back-compat shim. The launcher itself does the final
# CONNECTOR/WIDE_EP/EP_BACKEND validation; here we resolve them + gate the model
# against the existing allowlists.
# ---------------------------------------------------------------------------
RUN_FILE="vllm_disagg.sh"
_run_mori="${RUN_MORI:-0}"
_run_deepep="${RUN_DEEPEP:-0}"

if [[ "$_run_mori" == "1" && "$_run_deepep" == "1" ]]; then
  echo "Error: Both RUN_MORI and RUN_DEEPEP are set to 1. Set only one." >&2
  exit 1
fi

# Back-compat: legacy flags map onto the axes when CONNECTOR is not set explicitly.
if [[ -z "${CONNECTOR:-}" ]]; then
  if [[ "$_run_mori" == "1" ]]; then
    CONNECTOR=moriio; WIDE_EP="${WIDE_EP:-1}"; EP_BACKEND="${EP_BACKEND:-mori}"
  elif [[ "$_run_deepep" == "1" ]]; then
    CONNECTOR=rixl; WIDE_EP="${WIDE_EP:-1}"; EP_BACKEND="${EP_BACKEND:-deepep}"
  else
    # Default keeps the historical "no flags" behavior: rixl + TP.
    CONNECTOR=rixl; WIDE_EP="${WIDE_EP:-0}"
  fi
fi
WIDE_EP="${WIDE_EP:-0}"

# Models that ONLY run wideEP (DP/EP), never TP: the DeepSeek family is served with
# the MoRI-EP / DeepEP recipe (block=16, MLA off, per-role cudagraph); on rixl its TP
# argv would double the model's own --compilation-config and drop the mandatory
# +quant_fp8 op. Reject early.
# GLM-5.1-FP8 (MLA+DSA) is validated only under MoRI-EP wideEP; moriio+TP is untested.
# Kimi-K3 and Kimi-K3-MXFP4 are wideEP-only as well (see their models.yaml blocks).
# GLM-5.3-Flash (MLA+DSA+KDA) is wideEP-only too.
WIDE_EP_ONLY_MODELS=( "DeepSeek-V3" "DeepSeek-V3-5layer" "DeepSeek-R1" "GLM-5.1-FP8" "Kimi-K3" "Kimi-K3-MXFP4" "Kimi-K3-MXFP4-MI355X" "DeepSeek-V4-Flash-FP8" "DeepSeek-V4-Pro-FP8" "GLM-5.3-Flash-FP8-gfx942" "GLM-5.3-Flash-MXFP4-gfx942" )
# The exception: the DeepSeek family also runs TP on the moriio connector, from the tp:
# blocks in models.yaml (the TP baseline next to wideEP). Their TP flags are written for
# that connector, which emits the one --compilation-config with +quant_fp8 itself; rixl
# TP stays rejected.
MORIIO_TP_MODELS=( "DeepSeek-V3" "DeepSeek-V3-5layer" "DeepSeek-R1" )
model_is_wide_ep_only() {
  local m="$1"
  if [[ "${CONNECTOR:-}" == "moriio" ]]; then
    for x in "${MORIIO_TP_MODELS[@]}"; do [[ "$m" == "$x" ]] && return 1; done
  fi
  for x in "${WIDE_EP_ONLY_MODELS[@]}"; do [[ "$m" == "$x" ]] && return 0; done
  return 1
}

# TP models that run only on CONNECTOR=moriio (the Kimi-K3.1 cards need MoRIIO READ mode).
MORIIO_TP_ONLY_MODELS=( "Kimi-K3.1-Pro-gfx942" "Kimi-K3.1-Pro-gfx942-dspark" )
model_is_moriio_tp_only() {
  local m="$1"
  for x in "${MORIIO_TP_ONLY_MODELS[@]}"; do [[ "$m" == "$x" ]] && return 0; done
  return 1
}

# Model allowlist gate (kept, sglang-style). wideEP modes use the per-backend
# allowlists; TP uses the global VALID_MODELS (already validated above) minus the
# wideEP-only models.
if [[ "$WIDE_EP" == "0" ]]; then
  if model_is_wide_ep_only "$MODEL_NAME"; then
    echo "Error: MODEL_NAME '$MODEL_NAME' is wideEP-only (set WIDE_EP=1). TP mode is not supported for it." >&2
    printf "wideEP-only models:\n"; for m in "${WIDE_EP_ONLY_MODELS[@]}"; do printf "  - %s\n" "$m"; done
    exit 1
  fi
  if model_is_moriio_tp_only "$MODEL_NAME" && [[ "${CONNECTOR}" != "moriio" ]]; then
    echo "Error: MODEL_NAME '$MODEL_NAME' runs only with CONNECTOR=moriio (got CONNECTOR=${CONNECTOR})." >&2
    exit 1
  fi
elif [[ "$WIDE_EP" == "1" && "${CONNECTOR}" == "moriio" ]]; then
  if ! model_allows_mori_ep "$MODEL_NAME"; then
    echo "Error: CONNECTOR=moriio WIDE_EP=1 but MODEL_NAME '$MODEL_NAME' is not in MORI_EP_VALID_MODELS" >&2
    printf "MoRI EP allowed models:\n"; for m in "${MORI_EP_VALID_MODELS[@]}"; do printf "  - %s\n" "$m"; done
    exit 1
  fi
elif [[ "$WIDE_EP" == "1" && "${CONNECTOR}" == "rixl" ]]; then
  if ! model_allows_deepep "$MODEL_NAME"; then
    echo "Error: CONNECTOR=rixl WIDE_EP=1 (deepep) but MODEL_NAME '$MODEL_NAME' is not in DEEPEP_VALID_MODELS" >&2
    printf "DeepEP allowed models:\n"; for m in "${DEEPEP_VALID_MODELS[@]}"; do printf "  - %s\n" "$m"; done
    exit 1
  fi
fi

# Tiered prefix caching overlay (orthogonal axis; default none). Forwarded to the container.
KV_OFFLOAD="${KV_OFFLOAD:-none}"
OFFLOAD_BACKEND="${OFFLOAD_BACKEND:-native}"
export CONNECTOR WIDE_EP EP_BACKEND KV_OFFLOAD OFFLOAD_BACKEND
echo "Launcher: $RUN_FILE  (CONNECTOR=${CONNECTOR} WIDE_EP=${WIDE_EP} EP_BACKEND=${EP_BACKEND:-<n/a>} KV_OFFLOAD=${KV_OFFLOAD} OFFLOAD_BACKEND=${OFFLOAD_BACKEND}) for model '$MODEL_NAME'"

# ---------------------------------------------------------------------------
# Connector platform env: per-connector <connector>.env holds the ROCm-7.2.3
# runtime env that MUST reach the container at PID 1 (e.g. expandable_segments:False
# for GPU-RDMA registration). Source the resolved connector's file and collect its
# KEY=VALUE lines into CONNECTOR_ENV_ARGS as `-e KEY=${KEY:-VALUE}` pairs, so a
# submit-time export of the same name still overrides. Forwarded in the docker run.
# ---------------------------------------------------------------------------
CONNECTOR_ENV_FILE="${SCRIPT_DIR}/connectors/${CONNECTOR}.env"
CONNECTOR_ENV_ARGS=""
if [[ -f "$CONNECTOR_ENV_FILE" ]]; then
  echo "Loading connector platform env: $CONNECTOR_ENV_FILE"
  while IFS= read -r _line; do
    [[ "$_line" =~ ^[[:space:]]*# || -z "${_line// }" ]] && continue
    _k="${_line%%=*}"; _v="${_line#*=}"
    CONNECTOR_ENV_ARGS+=" -e ${_k}=${!_k:-$_v}"   # submit-time export of $_k wins
  done < "$CONNECTOR_ENV_FILE"
else
  echo "WARN: connector env file not found: $CONNECTOR_ENV_FILE" >&2
fi

if [[ -z "${DOCKER_IMAGE_NAME:-}" ]]; then
  echo "Error: DOCKER_IMAGE_NAME is not set. Please export DOCKER_IMAGE_NAME before running." >&2
  echo "  There is no public prebuilt image. Build your own from the provided Dockerfile:" >&2
  echo "    docker build -f docker/vllm_disagg_inference.ubuntu.amd.Dockerfile \\" >&2
  echo "      -t <your-registry>/vllm-disagg:local .   # all connectors (WITH_NIXL=1 default)" >&2
  echo "    (add --build-arg WITH_NIXL=0 for a lean MoRI-EP-only image)" >&2
  echo "  then: export DOCKER_IMAGE_NAME=<your-registry>/vllm-disagg:local" >&2
  exit 1
fi
export DOCKER_IMAGE_NAME

# Set current directory to be REPO directory with all relevant scripts
NIXL_REPO_DIR=$(pwd)
LOG_PATH="${LOG_PATH:-${SHARED_MOUNT:-/shared_inference}/${USER}/model_blog_logs}"

xP="${xP:-1}" #-> Number of Prefill NODES (a pool may span >1 node)
yD="${yD:-1}" #-> Number of Decode  NODES (a pool may span >1 node)
# MODEL_DIR / MODEL_NAME defaults come from cluster.sh.
# EP_TP_SIZE: tensor-parallel degree within each DP rank on the wideEP path. Default 1
# keeps the historical one-DP-rank-per-GPU layout; >1 only when the replicated
# (non-expert) weights do not fit a single GPU. See vllm_disagg.sh topology math.
# Not TP_SIZE: cluster.sh (sourced above) defaults that to GPUS_PER_NODE for the
# colocated launcher.
# Resolve it from the recipe (TP within each EP pool; unset/1 = plain wideEP) so
# submit-time topology/JIT decisions match the in-container launcher. env/-e still wins.
#
# _recipe_env KEY: the value of KEY in this model's models.yaml env: block, or empty.
# The in-container launcher exports that whole block itself; the few keys below
# are needed earlier, on the batch node, to size the job and gate it.
_recipe_env() {
  [[ -n "${MODEL_NAME:-}" && -f "${SCRIPT_DIR}/models.yaml" ]] || return 0
  MODELS_YAML="${SCRIPT_DIR}/models.yaml" MODEL_NAME="$MODEL_NAME" KEY="$1" python3 - <<'PY'
import os, yaml
m = yaml.safe_load(open(os.environ["MODELS_YAML"])) or {}
cfg = m.get(os.environ["MODEL_NAME"]) or {}
print((cfg.get("env") or {}).get(os.environ["KEY"], ""))
PY
}
[[ -z "${EP_TP_SIZE:-}" ]] && EP_TP_SIZE="$(_recipe_env EP_TP_SIZE)"
export EP_TP_SIZE="${EP_TP_SIZE:-1}"

# GPU_ARCHS: the architectures this model's recipe is written for (models.yaml).
# Checked against the allocated nodes before anything expensive happens -- see
# cluster_require_gpu_arch in cluster.sh. The model card's skip_gpu_arch states the
# same thing for orchestrators; tests/argv_assert.sh keeps the two consistent.
[[ -z "${GPU_ARCHS:-}" ]] && GPU_ARCHS="$(_recipe_env GPU_ARCHS)"
export GPU_ARCHS

# TP-within-EP (EP_TP_SIZE>1) is only valid on the wideEP MoRIIO path. Per-pool sizing is
# validated in vllm_disagg.sh (EP_TP_SIZE must divide GPUS_PER_NODE). Recommended shape: 2P/2D.
if (( ${EP_TP_SIZE:-1} > 1 )); then
  if [[ "$WIDE_EP" != "1" || "$CONNECTOR" != "moriio" ]]; then
    echo "Error: EP_TP_SIZE=${EP_TP_SIZE} (TP-within-EP) requires CONNECTOR=moriio WIDE_EP=1." >&2
    exit 1
  fi
fi



# ------------------------
# Model path validation and selection across all nodes
# ------------------------
echo "Looking for model: $MODEL_NAME (weights dir: $MODEL_WEIGHTS_NAME)"
echo "Checking model availability across all allocated nodes..."

# Get all allocated nodes
ALL_NODES=$(cluster_expand_nodelist "$SLURM_JOB_NODELIST")
TOTAL_NODES=$(echo "$ALL_NODES" | wc -l)

echo "Total allocated nodes: $TOTAL_NODES"
echo "Nodes: $(echo "$ALL_NODES" | tr '\n' ' ')"

# Function to check model path on all nodes

# Before the weights probe: the wrong GPU should cost seconds, not a checkpoint read.
cluster_require_gpu_arch "${MODEL_NAME}" "${GPU_ARCHS}" || exit 1
cluster_report_rdma_rails
# MoRI JIT-compiles its EP kernels for MORI_GPU_ARCHS. connectors/moriio.env pins it to
# gfx942, which on MI355X builds kernels for the wrong GPU. Follow the detected arch
# unless the submitter set it (the later -e wins in docker run).
if [ -z "${MORI_GPU_ARCHS:-}" ] && [ -n "${MAD_GPU_ARCH:-}" ]; then
  CONNECTOR_ENV_ARGS+=" -e MORI_GPU_ARCHS=${MAD_GPU_ARCH}"
fi

# Walk the candidate list from cluster.sh: local NVMe, then shared NFS, then an
# explicit MODEL_DIR. Requires the weights on EVERY allocated node -- all ranks
# load from one path, so a partial hit fails the run deep into bring-up.
cluster_resolve_model_path || exit 1

echo "Final MODEL_PATH: $MODEL_PATH"
echo ""


# Calculate NUM_NODES based on xP and yD
NUM_NODES=$((xP + yD))
echo "Calculated NUM_NODES: $NUM_NODES (xP=$xP + yD=$yD, proxy co-located on prefill master)"
if [[ "${WIDE_EP:-0}" == "1" ]]; then
    echo "Parallelism: EP_TP_SIZE=$EP_TP_SIZE -> DP ranks/node = ${GPUS_PER_NODE:-8}/$EP_TP_SIZE (wideEP)"
else
    echo "Parallelism: TP (WIDE_EP=0) -> degree from the model's tp: flags in models.yaml"
fi

# DeepEP configuration (only exported when RUN_DEEPEP=1)
if [[ "$_run_deepep" == "1" ]]; then
    export PREFILL_DEEPEP_BACKEND="${PREFILL_DEEPEP_BACKEND:-deepep_high_throughput}"
    export DECODE_DEEPEP_BACKEND="${DECODE_DEEPEP_BACKEND:-deepep_low_latency}"
    export ENABLE_DBO="${ENABLE_DBO:-false}"
    export DBO_COMM_SMS="${DBO_COMM_SMS:-}"
    export ENABLE_PROFILING="${ENABLE_PROFILING:-false}"
    echo "DeepEP config: PREFILL_BACKEND=$PREFILL_DEEPEP_BACKEND DECODE_BACKEND=$DECODE_DEEPEP_BACKEND DBO=$ENABLE_DBO"
fi

# ------------------------
# Extract first NUM_NODES from SLURM allocation and update SLURM variables
# ------------------------
echo "Original SLURM allocation:"
echo "SLURM_JOB_NODELIST: $SLURM_JOB_NODELIST"
echo "SLURM_NNODES: $SLURM_NNODES"
echo "SLURM_NTASKS: $SLURM_NTASKS"

# Get the full nodelist and extract first NUM_NODES
FULL_NODELIST=$(cluster_expand_nodelist "$SLURM_JOB_NODELIST")

# NUM_NODES comes from xP+yD, not from the allocation, so a short allocation used
# to be truncated by the `head` below into a silently wrong topology: pools would
# be built from nodes that were never allocated, and the run would fail much later
# with a confusing connector timeout. Fail here instead, while the cause is obvious.
_AVAILABLE_NODES=$(echo "$FULL_NODELIST" | grep -c .)
if [ "$_AVAILABLE_NODES" -lt "$NUM_NODES" ]; then
    echo "Error: topology needs ${NUM_NODES} nodes (xP=${xP} + yD=${yD}) but the allocation has ${_AVAILABLE_NODES}." >&2
    echo "       Size the allocation to match: 'distributed.nnodes' in the model card," >&2
    echo "       'sbatch -N ${NUM_NODES}', or 'salloc -N ${NUM_NODES}'." >&2
    exit 1
fi

SELECTED_NODES=$(echo "$FULL_NODELIST" | head -n $NUM_NODES)
NEW_SLURM_NODELIST=$(echo "$SELECTED_NODES" | paste -sd,)

# Update SLURM environment variables
export SLURM_NNODES=$NUM_NODES
export SLURM_NTASKS=$NUM_NODES
export SLURM_JOB_NUM_NODES=$NUM_NODES
export SLURM_NPROCS=$NUM_NODES
export SLURM_JOB_NODELIST="$NEW_SLURM_NODELIST"
export SLURM_NODELIST="$NEW_SLURM_NODELIST"

# Keep other SLURM variables as they were or set defaults
export SLURM_TASKS_PER_NODE="1(x$NUM_NODES)"

export SLURM_CLUSTER_NAME="${SLURM_CLUSTER_NAME}"
export SLURM_JOB_CPUS_PER_NODE="${SLURM_JOB_CPUS_PER_NODE}"
export SLURM_JOB_PARTITION="${SLURM_JOB_PARTITION}"
export SLURM_JOBID="${SLURM_JOBID:-$SLURM_JOB_ID}"
export SLURM_JOB_ACCOUNT="${SLURM_JOB_ACCOUNT}"
export SLURM_NTASKS_PER_NODE=1
export SLURM_SUBMIT_HOST="${SLURM_SUBMIT_HOST}"
export SLURM_JOB_ID="${SLURM_JOB_ID}"
# SLURM_JOB_QOS and SLURM_CONF are site facts and come from cluster.sh.
export SLURM_JOB_NAME="${SLURM_JOB_NAME:-1p1d_bench-serving}"

echo ""
echo "Updated SLURM Environment Variables:"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_JOB_NODELIST: $SLURM_JOB_NODELIST"
echo "SLURM_NNODES: $SLURM_NNODES"
echo "SLURM_NTASKS: $SLURM_NTASKS"
echo "SLURM_TASKS_PER_NODE: $SLURM_TASKS_PER_NODE"
echo "SLURM_JOB_CPUS_PER_NODE: $SLURM_JOB_CPUS_PER_NODE"
echo "SLURM_JOB_PARTITION: $SLURM_JOB_PARTITION"
echo "SLURM_JOB_NUM_NODES: $SLURM_JOB_NUM_NODES"
echo "SLURM_JOBID: $SLURM_JOBID"
echo "SLURM_JOB_QOS: $SLURM_JOB_QOS"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "SLURM_JOB_ACCOUNT: $SLURM_JOB_ACCOUNT"
echo "SLURM_NPROCS: $SLURM_NPROCS"
echo "SLURM_SUBMIT_HOST: $SLURM_SUBMIT_HOST"
echo "SLURM_CONF: $SLURM_CONF"
echo "SLURM_JOB_NAME: $SLURM_JOB_NAME"
echo "SLURM_NTASKS_PER_NODE: $SLURM_NTASKS_PER_NODE"
#echo "SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"
echo "SLURM_CLUSTER_NAME: $SLURM_CLUSTER_NAME"
echo "ulimit: $(ulimit -a)"
echo ""
echo "Selected nodes for execution:"
echo "$SELECTED_NODES"
echo ""

# Node information
USER_NAME=$(whoami)
MASTER_NODE=$(echo "$SELECTED_NODES" | head -n 1)
MASTER_ADDR=$(srun --nodes=1 --ntasks=1 --time=00:20:00 --nodelist="$MASTER_NODE" bash -c 'hostname -I')
MASTER_ADDR=$(echo "$MASTER_ADDR" | awk 'NR==1 {print $1}')
MASTER_PORT=39566  # Choose an open port

IPS=()

for NODE in $SELECTED_NODES; do
    IP=$(srun --nodes=1 --ntasks=1 --time=00:20:00 --nodelist="$NODE" bash -c 'hostname -I')
    IP=$(echo "$IP" | awk 'NR==1 {print $1}')
    IPS+=("$IP")
done

echo "Selected node IPs: ${IPS[*]}" | sed 's/ /,/g'

NIXL_COOKBOOK_PATH="/opt/nixl-vllm-cookbook"
BENCHMARK_ITR="${BENCHMARK_ITR:-1}"
BENCHMARK_CON="${BENCHMARK_CON:-}"
BENCHMARK_COMBINATIONS="${BENCHMARK_COMBINATIONS:-}"

# Benchmark script selector: BENCHMARK_SCRIPT tag -> file run by the launcher.
#   sweep        (default) -> benchmark_xPyD.sh         (general concurrency sweep)
#   long_context           -> benchmark_long_context.sh (per-shape warmup, c=1-first)
#   agentic                -> benchmark_agentic.sh      (aiperf agentic trace replay)
# The launcher/connectors auto-enable prefix caching + server /metrics when
# BENCHMARK_SCRIPT=agentic.
#   niah                   -> benchmark_niah.sh         (needle-in-a-haystack; NIAH_WORDS)
#   validate               -> benchmark_validate.sh     (niah then smoke; curl already ran)
BENCHMARK_SCRIPT="${BENCHMARK_SCRIPT:-sweep}"
case "$BENCHMARK_SCRIPT" in
    sweep)        BENCHMARK_SCRIPT_FILE="benchmark_xPyD.sh" ;;
    long_context) BENCHMARK_SCRIPT_FILE="benchmark_long_context.sh" ;;
    agentic)      BENCHMARK_SCRIPT_FILE="benchmark_agentic.sh" ;;
    niah)         BENCHMARK_SCRIPT_FILE="benchmark_niah.sh" ;;
    validate)     BENCHMARK_SCRIPT_FILE="benchmark_validate.sh" ;;
    multiturn)    BENCHMARK_SCRIPT_FILE="benchmark_multiturn.sh" ;;
    *) echo "Error: invalid BENCHMARK_SCRIPT='$BENCHMARK_SCRIPT' (valid: sweep, long_context, agentic, niah, validate, multiturn)" >&2; exit 1 ;;
esac
if [[ ! -f "$BENCHMARK_SCRIPT_FILE" ]]; then
    echo "Error: selected benchmark script '$BENCHMARK_SCRIPT_FILE' not found in $(pwd)." >&2
    exit 1
fi
echo "BENCHMARK_SCRIPT='$BENCHMARK_SCRIPT' -> $BENCHMARK_SCRIPT_FILE"

NNODES=$NUM_NODES

echo "MASTER_NODE is ${MASTER_NODE}"
echo "MASTER_ADDR is ${MASTER_ADDR}"
echo "MASTER_PORT is ${MASTER_PORT}"
echo "NNODES is ${NNODES}"
echo "REPO Directory is ${NIXL_REPO_DIR}"

if [ ! -d "$LOG_PATH" ]; then
    mkdir -p "$LOG_PATH"
cluster_mark_dir "$LOG_PATH" "per-job logs from vLLM disaggregated runs (one directory per SLURM job id)"
    echo "Created directory: $LOG_PATH"
else
    echo "Directory already exists: $LOG_PATH"
fi

export CONNECTOR_ENV_ARGS="$CONNECTOR_ENV_ARGS"
export LOG_PATH=$LOG_PATH
export NIXL_REPO_DIR=$NIXL_REPO_DIR
export NIXL_COOKBOOK_PATH=$NIXL_COOKBOOK_PATH
export NNODES=$NNODES
export MASTER_ADDR=$MASTER_ADDR
export MASTER_PORT=$MASTER_PORT
export MODEL_PATH=$MODEL_PATH
export xP=$xP
export yD=$yD
export MODEL_NAME=$MODEL_NAME
export USER_NAME=$USER_NAME
export IPADDRS="$(echo "${IPS[*]}" | sed 's/ /,/g')"
export BENCHMARK_ITR=$BENCHMARK_ITR
export BENCHMARK_CON="${BENCHMARK_CON}"
export BENCHMARK_COMBINATIONS="${BENCHMARK_COMBINATIONS}"
export BENCHMARK_SCRIPT="${BENCHMARK_SCRIPT}"
export BENCHMARK_SCRIPT_FILE="${BENCHMARK_SCRIPT_FILE}"

export DOCKER_CONT_NAME="container_${MODEL_NAME}_${SLURM_JOB_ID}"
# Container-creation barrier ports (connectors/rixl.sh: BARRIER_PORT, moriio.sh:
# BARRIER_PORT_MORI), one per job unless set (cluster_barrier_port). They used to be
# fixed (15000, 2222), and each node freed them first with `fuser -k`, which killed
# whatever else -- another job of this user on a shared node -- was listening there.
export BARRIER_PORT="${BARRIER_PORT:-$(cluster_barrier_port)}"
export BARRIER_PORT_MORI="${BARRIER_PORT_MORI:-$BARRIER_PORT}"
export RUN_FILE_FULL="$NIXL_COOKBOOK_PATH/${RUN_FILE}"

# Use only the selected nodes for srun execution
SELECTED_NODELIST_SRUN=$(echo "$SELECTED_NODES" | paste -sd,)

rm -f "$LOG_PATH/$SLURM_JOB_ID/BOOT_FATAL"
# --kill-on-bad-exit: a node that exits on BOOT_FATAL takes the step down, and the
# cleanup srun below then stops every container. A bare scancel would skip that
# cleanup and leave containers holding GPUs after their docker client is killed.
srun --kill-on-bad-exit=1 --nodelist="$SELECTED_NODELIST_SRUN" bash -c '
echo "Rank $SLURM_PROCID on $(hostname)";
# Leftover containers of this launcher and this user only (any earlier job), by the labels
# every container it starts carries; a container of another user or another launcher is
# not ours to stop, whatever its name. A node whose GPUs are still held fails the start-up
# GPU check with the reason (vllm_disagg.sh _check_gpus_clean).
docker ps -q --filter "label=mad.launcher=vllm_disagg" --filter "label=mad.user=${USER}" | xargs --no-run-if-empty docker stop;
docker rm -f $DOCKER_CONT_NAME 2>/dev/null || true;
if [ "${FORCE_FRESH_IMAGE:-0}" = "1" ]; then
  echo "[image] FORCE_FRESH_IMAGE=1: pulling latest $DOCKER_IMAGE_NAME on $(hostname), stale cache will NOT be used";
  docker pull $DOCKER_IMAGE_NAME || { echo "[image] FATAL: docker pull failed; refusing to run on a possibly-stale cached image" >&2; exit 1; };
  echo "[image] now using $(docker image inspect --format {{.Id}} $DOCKER_IMAGE_NAME 2>/dev/null)";
else
  docker pull $DOCKER_IMAGE_NAME 2>/dev/null || true;
fi

# --- Create host-local compilation cache dirs (ext4, survives container restarts) ---
mkdir -p /tmp/vllm_cache/{aiter_jit,triton,vllm,comgr} 2>/dev/null || true;

# --- Persistent JIT cache mount ---
# The image points AITER_JIT_DIR/TRITON_CACHE_DIR/VLLM_CACHE_ROOT/COMGR_CACHE_DIR at
# /opt/vllm_cache. Mount a host dir there so AITER CK kernels compile ONCE and are reused
# across runs. Cold compile is ~15 min for the DeepSeek MoE/FP8 GEMM kernel set; a warm
# boot is ~1 min. Keyed by image ID so a new image starts a fresh cache and does not reuse
# stale-ABI shared objects. Host dir on local NVMe. Override JIT_CACHE_HOST, or set
# JIT_CACHE_PERSIST=0 to disable and fall back to the image empty in-container cache.
# NOTE: this whole section runs inside a single-quoted `srun bash -c '...'`, so avoid
# single quotes here; the image-id hash is extracted with tr, not sed.
if [ "${JIT_CACHE_PERSIST:-1}" = "1" ]; then
    _IMG_RAW=$(docker image inspect --format "{{.Id}}" "$DOCKER_IMAGE_NAME" 2>/dev/null);
    _IMG_KEY=$(printf "%s" "$_IMG_RAW" | tr -cd "a-f0-9" | cut -c1-12);
    _IMG_KEY="${_IMG_KEY:-noimg}";
    _JIT_BASE="${JIT_CACHE_HOST:-${NVME_ROOT:-/mnt/m2m_nobackup}/${USER}/vllm_jit_cache/${_IMG_KEY}}";
    # TP-within-EP (EP_TP_SIZE>1): prefill/decode compile different AITER kernel variants — separate caches.
    if (( ${EP_TP_SIZE:-1} > 1 )) && [ "${JIT_CACHE_SPLIT_ROLE:-1}" = "1" ]; then
        if [ "${SLURM_PROCID}" -lt "${xP}" ]; then
            _JIT_ROLE="prefill";
        else
            _JIT_ROLE="decode";
        fi
        _JIT_CACHE_HOST="${_JIT_BASE}/${_JIT_ROLE}";
    else
        _JIT_CACHE_HOST="${_JIT_BASE}";
    fi
    mkdir -p "$_JIT_CACHE_HOST"/{aiter_jit,triton,vllm,comgr} 2>/dev/null || true;
    # Inline, not cluster_mark_dir: this runs in the srun body, a separate shell on
    # the compute node where cluster.sh was never sourced, so the function is not
    # defined here and would fail with "command not found" once per node.
    if [ ! -e "$_JIT_CACHE_HOST/README.ci" ]; then
        printf "Signature: 8a477f597d28d172789f06886806bc55\n# Cache directory created by MAD CI.\n" \
            > "$_JIT_CACHE_HOST/CACHEDIR.TAG" 2>/dev/null || true
        printf "%s\n%s\n\n%s\n" \
            "What: JIT/Triton/AITER kernel cache for one docker image" \
            "Written by: MAD CI disagg launcher" \
            "Safe to delete when no job is running; it is rebuilt on demand." \
            > "$_JIT_CACHE_HOST/README.ci" 2>/dev/null || true
    fi
    # Stale AITER build locks in this cache are cleared inside the container, which
    # owns them (_clear_stale_jit_locks); JIT_CACHE_HOST / JIT_LOCK_STALE_MIN go in.
    _JIT_CACHE_MOUNT="-v ${_JIT_CACHE_HOST}:/opt/vllm_cache";
    echo "[jit-cache] persistent image ${_IMG_KEY}: ${_JIT_CACHE_HOST} to /opt/vllm_cache";
else
    _JIT_CACHE_MOUNT="";
fi

# --- Host RDMA library mounts ---
# Bind-mount the host rdma-core user libs (libibverbs/librdmacm + the mlx5/ionic/bnxt/efa/hns
# providers + /etc/libibverbs.d) into the container so its NIC enumeration matches the host.
# Set DISABLE_HOST_RDMA_MOUNTS=1 to skip this when host and container rdma-core ABI versions
# differ: a self-consistent container stack (e.g. the matching rdma-core in a v0.26.0 image)
# would otherwise be shadowed by the host libs and break enumeration.
# (Keep this block free of apostrophes: it runs inside a single-quoted srun bash -c.)
_RDMA_MOUNTS=""
_LIBDIR=/usr/lib/x86_64-linux-gnu

if [ "${DISABLE_HOST_RDMA_MOUNTS:-0}" != "1" ]; then
    # -f, not -e: docker creates a DIRECTORY at a bind-mount source that does not
    # exist, so on a node lacking one of these libs the first run leaves an empty
    # directory behind and every later run mounts a directory over a file inside the
    # image, which docker rejects ("not a directory"). Self-propagating and per-node,
    # so it presents as an intermittent failure. Full note in
    # scripts/vllm_multinode/run_multinode.slurm.
    for _lib in libibverbs.so libibverbs.so.1 librdmacm.so librdmacm.so.1; do
        [ -f "$_LIBDIR/$_lib" ] && _RDMA_MOUNTS="$_RDMA_MOUNTS -v $_LIBDIR/$_lib:$_LIBDIR/$_lib:ro"
    done
    for _vlib in $_LIBDIR/libibverbs.so.1.* $_LIBDIR/librdmacm.so.1.*; do
        # Require a regular file (see libmlx5 loop below): a dirty node can have a
        # stray directory named like a versioned .so (e.g. libibverbs.so.1.14.39.0),
        # which `-e` accepts and docker then bind-mounts dir-onto-file -> exit 125.
        [ -f "$_vlib" ] && _RDMA_MOUNTS="$_RDMA_MOUNTS -v $_vlib:$_vlib:ro"
    done

    for _pattern in libmlx5.so* libionic*.so* libbnxt_re*.so* libefa.so* libhns.so*; do
        for _vlib in $_LIBDIR/${_pattern}; do
            # Require a regular file AFTER symlink resolution: `-e` also accepts a directory
            # matching one of these globs, and docker then bind-mounts a directory onto a
            # file target -> "not a directory" -> container create exit 125.
            [ -f "$_vlib" ] && _RDMA_MOUNTS="$_RDMA_MOUNTS -v $_vlib:$_vlib:ro"
        done
    done

    [ -d "$_LIBDIR/libibverbs" ] && _RDMA_MOUNTS="$_RDMA_MOUNTS -v $_LIBDIR/libibverbs:$_LIBDIR/libibverbs:ro"
    [ -d /etc/libibverbs.d ]     && _RDMA_MOUNTS="$_RDMA_MOUNTS -v /etc/libibverbs.d:/etc/libibverbs.d:ro"
fi
echo "[host-rdma] mounts: ${_RDMA_MOUNTS:-(none)}"
# AGENTIC_CONFIG may use $HOME (e.g. from models.json); expand at submit time.
[ -n "${AGENTIC_CONFIG:-}" ] && AGENTIC_CONFIG="${AGENTIC_CONFIG/#$HOME/$HOME}"

# GPU_MEMORY_UTILIZATION precedence:
#   1. Submit-time `-e GPU_MEMORY_UTILIZATION=X` (explicit override)
#   2. models.yaml env: block (static per-model value)
#   3. Launcher fallback below (topology-aware: 0.70 at EP>=32, else 0.8)
#
# Models needing topology-dependent values (e.g., GLM) should OMIT the key from
# yaml and use the fallback. Models needing a static value can specify it in yaml.
# The 0.70 at EP>=32 accounts for larger MoRI dispatch/combine buffers at high EP
# width; measured on GLM but applies to any MoRI model as a safe default.
_EP_WIDTH=$(( yD * ${GPUS_PER_NODE:-8} ))
if [ "$_EP_WIDTH" -ge 32 ]; then _GPU_MEM_UTIL_LAUNCHER_DEFAULT=0.70; else _GPU_MEM_UTIL_LAUNCHER_DEFAULT=0.8; fi
echo "GPU_MEMORY_UTILIZATION launcher fallback: ${_GPU_MEM_UTIL_LAUNCHER_DEFAULT} (decode EP width ${_EP_WIDTH})"

# Stop this node container when the task is signalled. scancel sends SIGTERM here, but
# the container belongs to the docker daemon and its PID 1 is a plain bash that ignores
# SIGTERM, so a cancelled job left its container running and holding every GPU: one
# cancelled job left its container holding 1535 GB on a node. docker run
# runs in the background so the trap fires as soon as the signal lands.
_stop_container() {
    [ -n "$_trace_pid" ] && kill "$_trace_pid" 2>/dev/null;
    docker stop -t 10 "$DOCKER_CONT_NAME" >/dev/null 2>&1
    docker rm -f "$DOCKER_CONT_NAME" >/dev/null 2>&1
}
trap "_stop_container; exit 143" TERM INT
# Site storage, bound at the same path inside: shared storage, local NVMe, and
# MODEL_DIR when it is outside both. All three come from cluster.sh or the caller.
# Only paths present on this node: docker creates a missing bind source as an empty
# directory, which would shadow the weights. Evaluated here, on each node.
_SITE_MOUNTS=""
for _p in ${SHARED_MOUNT:-/shared_inference} ${NVME_ROOT:-/mnt/m2m_nobackup} ${MODEL_DIR:-}; do
    [ -d "$_p" ] || continue
    _covered=0
    for _m in $_SITE_MOUNTS; do case "$_p/" in "${_m%%:*}"/*) _covered=1 ;; esac; done
    [ "$_covered" = 1 ] || _SITE_MOUNTS="$_SITE_MOUNTS $_p:$_p"
done
_SITE_MOUNTS="$(for _m in $_SITE_MOUNTS; do printf -- " -v %s" "$_m"; done)"
echo "[mounts] site storage:${_SITE_MOUNTS:- none}"
# Any further variables the run needs inside the container, by name: CONTAINER_ENV is a
# comma- or space-separated list of names, each passed as a bare `-e NAME`, so docker
# takes the value from this environment (values with spaces or quotes pass unchanged).
# For settings no launcher knob covers: the env vars a request names, or debug switches.
_EXTRA_ENV=""
for _v in ${CONTAINER_ENV//,/ }; do _EXTRA_ENV="$_EXTRA_ENV -e $_v"; done
[ -n "$_EXTRA_ENV" ] && echo "[env] passed into the container:${_EXTRA_ENV}"
# Which processes take GPU memory while the servers start, sampled from the host, where
# the kernel per-process GPU records resolve to command lines and containers (the
# container cannot see host pids). See gpu_mem_trace.sh. Written straight into LOG_PATH:
# the job directory under it is created by the container root user. Off unless
# GPU_MEM_TRACE=1 (a diagnostic for start-up memory failures); GPU_MEM_TRACE_SECS /
# GPU_MEM_TRACE_INTERVAL set its length and rate.
_trace_pid="";
if [ "${GPU_MEM_TRACE:-0}" = "1" ] && [ -f "$NIXL_REPO_DIR/gpu_mem_trace.sh" ]; then
    _trace_out="${LOG_PATH}/gpu_mem_trace_${SLURM_JOB_ID}_NODE${SLURM_PROCID}.log";
    bash "$NIXL_REPO_DIR/gpu_mem_trace.sh" "$_trace_out" </dev/null >/dev/null 2>&1 &
    _trace_pid=$!;
    echo "[gpu-mem-trace] $(hostname): GPU memory holders sampled into $_trace_out";
fi
docker run --rm \
    --label mad.launcher=vllm_disagg \
    --label "mad.user=${USER}" \
    --device /dev/dri \
    --device /dev/kfd \
    --device /dev/infiniband \
    --network host \
    --ipc host \
    --group-add video \
    --cap-add SYS_PTRACE \
    --security-opt seccomp=unconfined \
    --privileged \
    -v $HOME:$HOME \
    ${_SITE_MOUNTS} \
    -v $HOME/.ssh:/root/.ssh \
    --shm-size ${DOCKER_SHM_SIZE:-256G} \
    --ulimit nofile=524288:524288 \
    --ulimit memlock=-1:-1 \
    -v ${LOG_PATH}:/run_logs \
    -v $NIXL_REPO_DIR:$NIXL_COOKBOOK_PATH \
    -v /tmp/vllm_cache:/tmp/vllm_cache \
    ${_JIT_CACHE_MOUNT} \
    $_RDMA_MOUNTS \
    --entrypoint /bin/bash \
    -e SLURM_JOB_ID=$SLURM_JOB_ID \
    -e SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST \
    -e DOCKER_IMAGE_NAME=${DOCKER_IMAGE_NAME:-unknown} \
    -e NNODES=$NNODES \
    -e NODE_RANK=$SLURM_PROCID \
    -e MASTER_ADDR=$MASTER_ADDR \
    -e MASTER_PORT=$MASTER_PORT \
    -e MODEL_PATH=$MODEL_PATH \
    -e NIXL_COOKBOOK_PATH=$NIXL_COOKBOOK_PATH \
    -e NIXL_REPO_DIR=$NIXL_REPO_DIR \
    ${AGENTIC_CONC:+-e AGENTIC_CONC=$AGENTIC_CONC} \
    ${DURATION:+-e DURATION=$DURATION} \
    ${AGENTIC_PORT:+-e AGENTIC_PORT=$AGENTIC_PORT} \
    ${MODEL_PREFIX:+-e MODEL_PREFIX=$MODEL_PREFIX} \
    ${WEKA_LOADER_OVERRIDE:+-e WEKA_LOADER_OVERRIDE=$WEKA_LOADER_OVERRIDE} \
    ${AIPERF_UNSAFE_OVERRIDE:+-e AIPERF_UNSAFE_OVERRIDE=$AIPERF_UNSAFE_OVERRIDE} \
    ${AGENTIC_CACHE_WARMUP_DURATION:+-e AGENTIC_CACHE_WARMUP_DURATION=$AGENTIC_CACHE_WARMUP_DURATION} \
    ${MAX_MODEL_LEN:+-e MAX_MODEL_LEN=$MAX_MODEL_LEN} \
    ${AGENTIC_CONFIG:+-e AGENTIC_CONFIG=$AGENTIC_CONFIG} \
    ${AGENTIC_WORKLOAD:+-e AGENTIC_WORKLOAD=$AGENTIC_WORKLOAD} \
    ${SUITE_CORPUS_DIR:+-e SUITE_CORPUS_DIR=$SUITE_CORPUS_DIR} \
    ${SUITE_CORPUS_FORCE:+-e SUITE_CORPUS_FORCE=$SUITE_CORPUS_FORCE} \
    ${AGENTIC_STRICT_CONTEXT:+-e AGENTIC_STRICT_CONTEXT=$AGENTIC_STRICT_CONTEXT} \
    ${AGENTIC_HF_ISL_TAIL:+-e AGENTIC_HF_ISL_TAIL=$AGENTIC_HF_ISL_TAIL} \
    ${AIPERF_PIN:+-e AIPERF_PIN=$AIPERF_PIN} \
    ${AGENTIC_UTILS_PIN:+-e AGENTIC_UTILS_PIN=$AGENTIC_UTILS_PIN} \
    ${HF_HOME:+-e HF_HOME=$HF_HOME} \
    ${ENABLE_SERVER_METRICS:+-e ENABLE_SERVER_METRICS=$ENABLE_SERVER_METRICS} \
    ${ENABLE_PREFIX_CACHE:+-e ENABLE_PREFIX_CACHE=$ENABLE_PREFIX_CACHE} \
    ${DRY_RUN:+-e DRY_RUN=$DRY_RUN} \
    -e xP=$xP \
    -e yD=$yD \
    -e EP_TP_SIZE=$EP_TP_SIZE \
    ${PERF_GPU_ARCH:+-e PERF_GPU_ARCH=$PERF_GPU_ARCH} \
    ${GPUS_PER_NODE:+-e GPUS_PER_NODE=$GPUS_PER_NODE} \
    -e USER_NAME=$USER_NAME \
    -e MODEL_NAME=$MODEL_NAME \
    -e BENCHMARK_ITR=$BENCHMARK_ITR \
    -e BENCHMARK_CON="${BENCHMARK_CON}" \
    -e BENCHMARK_COMBINATIONS="${BENCHMARK_COMBINATIONS}" \
    ${BENCHMARK_PROMPTS_PER_CON:+-e BENCHMARK_PROMPTS_PER_CON=$BENCHMARK_PROMPTS_PER_CON} \
    ${BENCHMARK_MIN_PROMPTS:+-e BENCHMARK_MIN_PROMPTS=$BENCHMARK_MIN_PROMPTS} \
    ${PERF_LATENCY_METRICS:+-e PERF_LATENCY_METRICS=$PERF_LATENCY_METRICS} \
    ${STEP_TIMEOUT:+-e STEP_TIMEOUT=$STEP_TIMEOUT} \
    ${GPU_CLEAN_CHECK:+-e GPU_CLEAN_CHECK=$GPU_CLEAN_CHECK} \
    ${GPU_CLEAN_MAX_USED_GIB:+-e GPU_CLEAN_MAX_USED_GIB=$GPU_CLEAN_MAX_USED_GIB} \
    ${JIT_CACHE_HOST:+-e JIT_CACHE_HOST=$JIT_CACHE_HOST} \
    ${JIT_LOCK_STALE_MIN:+-e JIT_LOCK_STALE_MIN=$JIT_LOCK_STALE_MIN} \
    ${BENCHMARK_PORT:+-e BENCHMARK_PORT=$BENCHMARK_PORT} \
    ${PROXY_TYPE:+-e PROXY_TYPE=$PROXY_TYPE} \
    ${HOLD_AFTER_READY:+-e HOLD_AFTER_READY=$HOLD_AFTER_READY} \
    ${ROUTER_PORT:+-e ROUTER_PORT=$ROUTER_PORT} \
    ${MORI_PROXY_PING_PORT:+-e MORI_PROXY_PING_PORT=$MORI_PROXY_PING_PORT} \
    -e IPADDRS=$IPADDRS \
    ${CONNECTOR:+-e CONNECTOR=$CONNECTOR} \
    ${WIDE_EP:+-e WIDE_EP=$WIDE_EP} \
    ${EP_BACKEND:+-e EP_BACKEND=$EP_BACKEND} \
    ${BARRIER_PORT:+-e BARRIER_PORT=$BARRIER_PORT} \
    ${BARRIER_PORT_MORI:+-e BARRIER_PORT_MORI=$BARRIER_PORT_MORI} \
    ${KV_OFFLOAD:+-e KV_OFFLOAD=$KV_OFFLOAD} \
    ${OFFLOAD_BACKEND:+-e OFFLOAD_BACKEND=$OFFLOAD_BACKEND} \
    ${OFFLOAD_CPU_BYTES_PER_NODE:+-e OFFLOAD_CPU_BYTES_PER_NODE=$OFFLOAD_CPU_BYTES_PER_NODE} \
    ${LMCACHE_MAX_LOCAL_CPU_SIZE:+-e LMCACHE_MAX_LOCAL_CPU_SIZE=$LMCACHE_MAX_LOCAL_CPU_SIZE} \
    ${OFFLOAD_DISK_PATH:+-e OFFLOAD_DISK_PATH=$OFFLOAD_DISK_PATH} \
    ${LMCACHE_MAX_LOCAL_DISK_SIZE:+-e LMCACHE_MAX_LOCAL_DISK_SIZE=$LMCACHE_MAX_LOCAL_DISK_SIZE} \
    ${PYTHONHASHSEED:+-e PYTHONHASHSEED=$PYTHONHASHSEED} \
    ${PROMETHEUS_MULTIPROC_DIR:+-e PROMETHEUS_MULTIPROC_DIR=$PROMETHEUS_MULTIPROC_DIR} \
    ${MORIIO_READ_MODE:+-e MORIIO_READ_MODE=$MORIIO_READ_MODE} \
    ${MORIIO_MULTINODE:+-e MORIIO_MULTINODE=$MORIIO_MULTINODE} \
    ${ROUTER_POLICY:+-e ROUTER_POLICY=$ROUTER_POLICY} \
    ${ROUTER_PREFILL_POLICY:+-e ROUTER_PREFILL_POLICY=$ROUTER_PREFILL_POLICY} \
    ${ROUTER_DECODE_POLICY:+-e ROUTER_DECODE_POLICY=$ROUTER_DECODE_POLICY} \
    ${ROUTER_INTRA_NODE_DP:+-e ROUTER_INTRA_NODE_DP=$ROUTER_INTRA_NODE_DP} \
    ${PREFILL_EXTRA_FLAGS:+-e PREFILL_EXTRA_FLAGS="$PREFILL_EXTRA_FLAGS"} \
    ${DECODE_EXTRA_FLAGS:+-e DECODE_EXTRA_FLAGS="$DECODE_EXTRA_FLAGS"} \
    ${PREFILL_EXTRA_ENV+-e PREFILL_EXTRA_ENV="$PREFILL_EXTRA_ENV"} \
    ${DECODE_EXTRA_ENV+-e DECODE_EXTRA_ENV="$DECODE_EXTRA_ENV"} \
    ${RUN_MORI:+-e RUN_MORI=$RUN_MORI} \
    ${RUN_DEEPEP:+-e RUN_DEEPEP=$RUN_DEEPEP} \
    ${VLLM_ALL2ALL_BACKEND:+-e VLLM_ALL2ALL_BACKEND=$VLLM_ALL2ALL_BACKEND} \
    ${PREFILL_MORI_BACKEND:+-e PREFILL_MORI_BACKEND=$PREFILL_MORI_BACKEND} \
    ${DECODE_MORI_BACKEND:+-e DECODE_MORI_BACKEND=$DECODE_MORI_BACKEND} \
    ${KV_BLOCK_SIZE:+-e KV_BLOCK_SIZE=$KV_BLOCK_SIZE} \
    -e KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-}" \
    ${MAX_MODEL_LEN:+-e MAX_MODEL_LEN=$MAX_MODEL_LEN} \
    ${ENABLE_PREFIX_CACHING:+-e ENABLE_PREFIX_CACHING=$ENABLE_PREFIX_CACHING} \
    ${VLLM_ROCM_USE_AITER_MLA:+-e VLLM_ROCM_USE_AITER_MLA=$VLLM_ROCM_USE_AITER_MLA} \
    ${ROUTER_BINARY:+-e ROUTER_BINARY=$ROUTER_BINARY} \
    ${ROUTER_BOOT_INSTALL:+-e ROUTER_BOOT_INSTALL=$ROUTER_BOOT_INSTALL} \
    ${ROUTER_REPO:+-e ROUTER_REPO=$ROUTER_REPO} \
    ${ROUTER_REF:+-e ROUTER_REF=$ROUTER_REF} \
    ${RUST_TOOLCHAIN:+-e RUST_TOOLCHAIN=$RUST_TOOLCHAIN} \
    ${ROUTER_SKIP_MORIIO_DP_SIZE:+-e ROUTER_SKIP_MORIIO_DP_SIZE=$ROUTER_SKIP_MORIIO_DP_SIZE} \
    ${KV_CACHE_DTYPE:+-e KV_CACHE_DTYPE=$KV_CACHE_DTYPE} \
    ${MORIIO_TOY_PROXY:+-e MORIIO_TOY_PROXY=$MORIIO_TOY_PROXY} \
    ${BENCHMARK_SCRIPT:+-e BENCHMARK_SCRIPT=$BENCHMARK_SCRIPT} \
    ${BENCHMARK_SCRIPT_FILE:+-e BENCHMARK_SCRIPT_FILE=$BENCHMARK_SCRIPT_FILE} \
    ${MT_SWEEP:+-e MT_SWEEP="$MT_SWEEP"} \
    ${MT_PREFIX_LEN:+-e MT_PREFIX_LEN=$MT_PREFIX_LEN} \
    ${MT_PREFIX_LEN_LIST:+-e MT_PREFIX_LEN_LIST=$MT_PREFIX_LEN_LIST} \
    ${MT_CON_LIST:+-e MT_CON_LIST=$MT_CON_LIST} \
    ${MT_Q1_LEN:+-e MT_Q1_LEN=$MT_Q1_LEN} \
    ${MT_Q2_LEN:+-e MT_Q2_LEN=$MT_Q2_LEN} \
    ${MT_OSL1:+-e MT_OSL1=$MT_OSL1} \
    ${MT_OSL2:+-e MT_OSL2=$MT_OSL2} \
    ${MT_NUM_PROMPTS:+-e MT_NUM_PROMPTS=$MT_NUM_PROMPTS} \
    ${MT_SEED:+-e MT_SEED=$MT_SEED} \
    ${MT_DRYRUN:+-e MT_DRYRUN=$MT_DRYRUN} \
    ${NIAH_WORDS:+-e NIAH_WORDS="$NIAH_WORDS"} \
    ${NIAH_SEEDS:+-e NIAH_SEEDS=$NIAH_SEEDS} \
    ${NIAH_HALT_ON_FAIL:+-e NIAH_HALT_ON_FAIL=$NIAH_HALT_ON_FAIL} \
    ${NIAH_WARMUP:+-e NIAH_WARMUP=$NIAH_WARMUP} \
    ${NIAH_MAXTOK:+-e NIAH_MAXTOK=$NIAH_MAXTOK} \
    ${NIAH_TIMEOUT:+-e NIAH_TIMEOUT=$NIAH_TIMEOUT} \
    ${NIAH_METHOD:+-e NIAH_METHOD=$NIAH_METHOD} \
    ${NIAH_LIST_PRIME:+-e NIAH_LIST_PRIME=$NIAH_LIST_PRIME} \
    ${NIAH_STOP:+-e NIAH_STOP=$NIAH_STOP} \
    ${NIAH_LOGPROBS:+-e NIAH_LOGPROBS=$NIAH_LOGPROBS} \
    ${NIAH_TERSE:+-e NIAH_TERSE=$NIAH_TERSE} \
    ${NIAH_STOP_BLANK:+-e NIAH_STOP_BLANK=$NIAH_STOP_BLANK} \
    ${NIAH_PAIR_SLEEP_S:+-e NIAH_PAIR_SLEEP_S=$NIAH_PAIR_SLEEP_S} \
    ${NIAH_WARMUP_SCORE_SLEEP_S:+-e NIAH_WARMUP_SCORE_SLEEP_S=$NIAH_WARMUP_SCORE_SLEEP_S} \
    ${NIAH_DS_WRAP:+-e NIAH_DS_WRAP=$NIAH_DS_WRAP} \
    ${NIAH_MIN_TOKENS:+-e NIAH_MIN_TOKENS=$NIAH_MIN_TOKENS} \
    ${DSV4_ENABLE_HMA:+-e DSV4_ENABLE_HMA=$DSV4_ENABLE_HMA} \
    ${DSV4_TRANSFER_ATTN:+-e DSV4_TRANSFER_ATTN=$DSV4_TRANSFER_ATTN} \
    ${DSV4_STORAGE_UPSTREAM_SPAN:+-e DSV4_STORAGE_UPSTREAM_SPAN=$DSV4_STORAGE_UPSTREAM_SPAN} \
    ${DSV4_EAGER:+-e DSV4_EAGER=$DSV4_EAGER} \
    ${CONTAINER_BARRIER_TIMEOUT_SECONDS:+-e CONTAINER_BARRIER_TIMEOUT_SECONDS=$CONTAINER_BARRIER_TIMEOUT_SECONDS} \
    ${PY_BOOT_DEPS:+-e PY_BOOT_DEPS=$PY_BOOT_DEPS} \
    -e SKIP_RUNTIME_PATCH=${SKIP_RUNTIME_PATCH:-1} \
    ${STEP_SEC_PER_TOK:+-e STEP_SEC_PER_TOK=$STEP_SEC_PER_TOK} \
    ${SHAPE_WARMUP:+-e SHAPE_WARMUP=$SHAPE_WARMUP} \
    ${USE_INDUCTOR_GRAPH_PARTITION:+-e USE_INDUCTOR_GRAPH_PARTITION=$USE_INDUCTOR_GRAPH_PARTITION} \
    ${MORIIO_READ_MODE:+-e MORIIO_READ_MODE=$MORIIO_READ_MODE} \
    ${PREFILL_CUDAGRAPH_MODE:+-e PREFILL_CUDAGRAPH_MODE=$PREFILL_CUDAGRAPH_MODE} \
    ${DECODE_CUDAGRAPH_MODE:+-e DECODE_CUDAGRAPH_MODE=$DECODE_CUDAGRAPH_MODE} \
    ${CUDAGRAPH_CAPTURE_SIZES:+-e CUDAGRAPH_CAPTURE_SIZES="$CUDAGRAPH_CAPTURE_SIZES"} \
    ${MORI_RDMA_TC:+-e MORI_RDMA_TC=$MORI_RDMA_TC} \
    ${MORI_RDMA_SL:+-e MORI_RDMA_SL=$MORI_RDMA_SL} \
    ${MORI_SHMEM_HEAP_SIZE:+-e MORI_SHMEM_HEAP_SIZE=$MORI_SHMEM_HEAP_SIZE} \
    ${PREFILL_DEEPEP_BACKEND:+-e PREFILL_DEEPEP_BACKEND=$PREFILL_DEEPEP_BACKEND} \
    ${DECODE_DEEPEP_BACKEND:+-e DECODE_DEEPEP_BACKEND=$DECODE_DEEPEP_BACKEND} \
    ${ENABLE_DBO:+-e ENABLE_DBO=$ENABLE_DBO} \
    ${DBO_COMM_SMS:+-e DBO_COMM_SMS=$DBO_COMM_SMS} \
    ${ENABLE_PROFILING:+-e ENABLE_PROFILING=$ENABLE_PROFILING} \
    ${NCCL_IB_HCA:+-e NCCL_IB_HCA=$NCCL_IB_HCA} \
    ${NCCL_IB_GID_INDEX:+-e NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX} \
    ${NCCL_NET_GDR_LEVEL:+-e NCCL_NET_GDR_LEVEL=$NCCL_NET_GDR_LEVEL} \
    ${NCCL_CROSS_NIC:+-e NCCL_CROSS_NIC=$NCCL_CROSS_NIC} \
    ${NCCL_SOCKET_IFNAME:+-e NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME} \
    ${GLOO_SOCKET_IFNAME:+-e GLOO_SOCKET_IFNAME=$GLOO_SOCKET_IFNAME} \
    -e MORI_SOCKET_IFNAME=${MORI_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-eth0}} \
    ${MORI_IB_GID_INDEX:+-e MORI_IB_GID_INDEX=$MORI_IB_GID_INDEX} \
    ${MORI_RDMA_DEVICES:+-e MORI_RDMA_DEVICES=$MORI_RDMA_DEVICES} \
    ${MORI_NUM_QP_PER_PE:+-e MORI_NUM_QP_PER_PE=$MORI_NUM_QP_PER_PE} \
    ${VLLM_MORIIO_QP_PER_TRANSFER:+-e VLLM_MORIIO_QP_PER_TRANSFER=$VLLM_MORIIO_QP_PER_TRANSFER} \
    ${VLLM_MORIIO_NUM_WORKERS:+-e VLLM_MORIIO_NUM_WORKERS=$VLLM_MORIIO_NUM_WORKERS} \
    ${VLLM_MORIIO_POST_BATCH_SIZE:+-e VLLM_MORIIO_POST_BATCH_SIZE=$VLLM_MORIIO_POST_BATCH_SIZE} \
    ${GPU_MEMORY_UTILIZATION:+-e GPU_MEMORY_UTILIZATION=$GPU_MEMORY_UTILIZATION} \
    -e _GPU_MEM_UTIL_LAUNCHER_DEFAULT=$_GPU_MEM_UTIL_LAUNCHER_DEFAULT \
    -e GPUS_PER_NODE=${GPUS_PER_NODE:-8} \
    ${GPU_MAX_HW_QUEUES:+-e GPU_MAX_HW_QUEUES=$GPU_MAX_HW_QUEUES} \
    ${HIP_FORCE_DEV_KERNARG:+-e HIP_FORCE_DEV_KERNARG=$HIP_FORCE_DEV_KERNARG} \
    ${HSA_NO_SCRATCH_RECLAIM:+-e HSA_NO_SCRATCH_RECLAIM=$HSA_NO_SCRATCH_RECLAIM} \
    ${VLLM_HANDSHAKE_TIMEOUT_MINS:+-e VLLM_HANDSHAKE_TIMEOUT_MINS=$VLLM_HANDSHAKE_TIMEOUT_MINS} \
    ${VLLM_ENGINE_READY_TIMEOUT_S:+-e VLLM_ENGINE_READY_TIMEOUT_S=$VLLM_ENGINE_READY_TIMEOUT_S} \
    ${ROCSHMEM_HEAP_SIZE:+-e ROCSHMEM_HEAP_SIZE=$ROCSHMEM_HEAP_SIZE} \
    ${ROCSHMEM_MAX_NUM_CONTEXTS:+-e ROCSHMEM_MAX_NUM_CONTEXTS=$ROCSHMEM_MAX_NUM_CONTEXTS} \
    ${LOG_WAIT_TIMEOUT_SECONDS:+-e LOG_WAIT_TIMEOUT_SECONDS=$LOG_WAIT_TIMEOUT_SECONDS} \
    ${NCCL_DEBUG:+-e NCCL_DEBUG=$NCCL_DEBUG} \
    ${NCCL_DEBUG_SUBSYS:+-e NCCL_DEBUG_SUBSYS=$NCCL_DEBUG_SUBSYS} \
    ${NCCL_DEBUG_FILE:+-e NCCL_DEBUG_FILE=$NCCL_DEBUG_FILE} \
    ${TRITON_CACHE_DIR:+-e TRITON_CACHE_DIR=$TRITON_CACHE_DIR} \
    ${VLLM_CACHE_ROOT:+-e VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT} \
    ${COMGR_CACHE_DIR:+-e COMGR_CACHE_DIR=$COMGR_CACHE_DIR} \
    ${AITER_JIT_DIR:+-e AITER_JIT_DIR=$AITER_JIT_DIR} \
    -e DISTRIBUTED_TIMEOUT_SECONDS=${DISTRIBUTED_TIMEOUT_SECONDS:-7200} \
    -e VLLM_RPC_TIMEOUT=${VLLM_RPC_TIMEOUT:-300000} \
    -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-3600} \
    ${VLLM_LOGGING_LEVEL:+-e VLLM_LOGGING_LEVEL=$VLLM_LOGGING_LEVEL} \
    ${CONNECTOR_ENV_ARGS} \
    ${_EXTRA_ENV} \
    ${VLLM_CUDAGRAPH_MODE:+-e VLLM_CUDAGRAPH_MODE=$VLLM_CUDAGRAPH_MODE} \
    ${CUDAGRAPH_CAPTURE_SIZES:+-e CUDAGRAPH_CAPTURE_SIZES="$CUDAGRAPH_CAPTURE_SIZES"} \
    --name $DOCKER_CONT_NAME \
    $DOCKER_IMAGE_NAME -c "
        set -o pipefail
        mkdir -p /run_logs/${SLURM_JOB_ID}
        $RUN_FILE_FULL 2>&1 | tee /run_logs/${SLURM_JOB_ID}/pd_vllm_bench_NODE${SLURM_PROCID}.log
    " &
_docker_pid=$!
wait "$_docker_pid"
_docker_rc=$?
[ -n "$_trace_pid" ] && kill "$_trace_pid" 2>/dev/null;
trap - TERM INT
if [ -f "$LOG_PATH/$SLURM_JOB_ID/BOOT_FATAL" ]; then
    echo "BOOT_FATAL on $(hostname): $(cat "$LOG_PATH/$SLURM_JOB_ID/BOOT_FATAL"); ending the step";
    exit 3;
fi
exit "$_docker_rc"
'
_srun_rc=$?
srun --nodelist="$SELECTED_NODELIST_SRUN" bash -c 'docker stop $DOCKER_CONT_NAME 2>/dev/null || true; docker rm $DOCKER_CONT_NAME 2>/dev/null || true'

# The job's verdict (cluster_job_verdict, cluster.sh). benchmark_xPyD.sh / benchmark_niah.sh
# write /run_logs/$SLURM_JOB_ID/perf.csv inside the container (= $LOG_PATH on the host), but
# madengine resolves a model's `multiple_results` against the JOB DIRECTORY it launched us
# from, so the CSV is published there under the declared name first. Then the job fails when a
# node's container exited non-zero, when there are no parseable results (madengine would
# otherwise record exit_code=0 and "0 successful, 0 failed", the same as a clean run), or when
# any row is FAILURE. The container's exit status used to be dropped here: the run script's
# output is piped through tee, and nothing read the srun status, so a node whose server died
# still ended the job COMPLETED when an earlier cell had written a CSV.
cluster_job_verdict "$_srun_rc" "${LOG_PATH}/${SLURM_JOB_ID}/perf.csv" "$(pwd)/perf_${MODEL_NAME}.csv" || exit $?

