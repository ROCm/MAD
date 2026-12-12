#!/bin/bash
# Offline argv + env assertions for the unified launcher: checks that each connector ×
# WIDE_EP × role cell emits the expected `vllm serve` flags/env (and omits the wrong ones).
# No cluster / no GPUs. Exits 0 if all assertions hold.
#
# Covers:
#   - moriio+TP (Llama): exactly ONE --compilation-config, has --disable-custom-all-reduce,
#     has --tensor-parallel-size, NO -tp 1 / --enable-expert-parallel / --all2all-backend
#   - moriio+wideEP (DSV3): -tp 1 + --data-parallel-size + --enable-expert-parallel +
#     --all2all-backend mori_high_throughput + --block-size 16, exactly ONE --compilation-config
#   - slurm docker -e forwards the RDMA-fix env (expandable_segments:False x2, IPC_MODE_LEGACY=0)
set -u
# The fabric values a launcher gives the containers (cluster.sh MAD_FABRIC_*), for the CX7 family.
MADFAB="$(CLUSTER_ARCHETYPE=cx7 python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/common/platform/fabric.py" container-env)"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SLURM="$DIR/run_xPyD_models.slurm"
# What runs on each node is node.sh, which the launcher starts with srun; checks of
# what reaches the container read both.
NODE="$DIR/node.sh"
pass=0; fail=0

# emit argv for a cell at a given NODE_RANK (xP=1 yD=1: rank 0 prefill, rank 1 decode)
_argv_at() { # rank connector wide_ep ep_backend model model_path
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK="$1" xP=1 yD=1 CONNECTOR="$2" WIDE_EP="$3" EP_BACKEND="$4" \
    MODEL_NAME="$5" MODEL_PATH="$6" MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}

# emit argv for a cell
_argv() { # connector wide_ep ep_backend model model_path
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=1 yD=1 CONNECTOR="$1" WIDE_EP="$2" EP_BACKEND="$3" \
    MODEL_NAME="$4" MODEL_PATH="$5" MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}

# emit argv for a cell with a KV_OFFLOAD tier set
_argv_off() { # connector wide_ep ep_backend model model_path kv_offload [backend] [disk_path]
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=1 yD=1 CONNECTOR="$1" WIDE_EP="$2" EP_BACKEND="$3" \
    MODEL_NAME="$4" MODEL_PATH="$5" KV_OFFLOAD="$6" ${7:+OFFLOAD_BACKEND="$7"} ${8:+OFFLOAD_DISK_PATH="$8"} \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}

# emit argv for one node of a multi-node (2P2D) cell
_argv_node() { # connector wide_ep ep_backend model model_path xP yD node_rank   (_ARGV_EXTRA: more env)
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" ${_ARGV_EXTRA:-} \
    DRY_RUN=1 NODE_RANK="$8" xP="$6" yD="$7" CONNECTOR="$1" WIDE_EP="$2" EP_BACKEND="$3" \
    MODEL_NAME="$4" MODEL_PATH="$5" MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}
_has()   { grep -qF -- "$2" <<<"$1" && { printf "  PASS  %s\n" "$3"; pass=$((pass+1)); } || { printf "  FAIL  %s (missing: %s)\n" "$3" "$2"; fail=$((fail+1)); }; }
_hasre() { grep -qE -- "$2" <<<"$1" && { printf "  PASS  %s\n" "$3"; pass=$((pass+1)); } || { printf "  FAIL  %s (missing: %s)\n" "$3" "$2"; fail=$((fail+1)); }; }
_hasnot(){ grep -qF -- "$2" <<<"$1" && { printf "  FAIL  %s (unexpected: %s)\n" "$3" "$2"; fail=$((fail+1)); } || { printf "  PASS  %s\n" "$3"; pass=$((pass+1)); }; }
_count() { local n; n="$(grep -cF -- "$2" <<<"$1")"; [[ "$n" == "$3" ]] && { printf "  PASS  %s (=%s)\n" "$4" "$n"; pass=$((pass+1)); } || { printf "  FAIL  %s (got %s want %s)\n" "$4" "$n" "$3"; fail=$((fail+1)); }; }
# assert a flag line ($2) is immediately followed by an exact value line ($3) in argv $1
_hasadj() { grep -A1 -xF -- "$2" <<<"$1" | grep -qxF -- "$3" && { printf "  PASS  %s\n" "$4"; pass=$((pass+1)); } || { printf "  FAIL  %s (want %s -> %s)\n" "$4" "$2" "$3"; fail=$((fail+1)); }; }
_eq() { [[ "$1" == "$2" ]] && { printf "  PASS  %s\n" "$3"; pass=$((pass+1)); } || { printf "  FAIL  %s (got '%s' want '%s')\n" "$3" "$1" "$2"; fail=$((fail+1)); }; }

echo "=== moriio + TP (Llama-70B) ==="
A="$(_argv moriio 0 '' amd-Llama-3.3-70B-Instruct-FP8-KV /m/Llama)"
_has    "$A" "--tensor-parallel-size" "has --tensor-parallel-size"
_has    "$A" "--disable-custom-all-reduce" "has --disable-custom-all-reduce"
_count  "$A" "--compilation-config" 1 "exactly one --compilation-config"
_hasnot "$A" "--enable-expert-parallel" "no --enable-expert-parallel"
_hasnot "$A" "--all2all-backend" "no --all2all-backend"
_hasnot "$A" "--data-parallel-size" "no --data-parallel-size"

echo ""
echo "=== moriio + wideEP (DeepSeek-V3, EP) ==="
B="$(_argv moriio 1 mori DeepSeek-V3 /m/DSV3)"
_has    "$B" "--enable-expert-parallel" "has --enable-expert-parallel"
_has    "$B" "--data-parallel-size" "has --data-parallel-size"
_has    "$B" "mori_high_throughput" "prefill all2all = mori_high_throughput"
_has    "$B" "--block-size" "has --block-size"
_has    "$B" "16" "block-size value 16 present"
_count  "$B" "--compilation-config" 1 "exactly one --compilation-config"
_hasnot "$B" "--tensor-parallel-size" "no --tensor-parallel-size (uses -tp 1)"

echo ""
echo "=== moriio + wideEP (Kimi-K3, gfx942 a8w4 SiTUv2) ==="
# Kimi-K3 on gfx942 must requantise the MoE to int4: without --quantization-config
# the a16w4 SiTUv2 heuristic kernel cannot be codegen'd and vLLM dies with
# "LLVM ERROR: Do not know how to expand this operator's operand!" inside
# determine_available_memory (docs/kimi-k3.md, Known failure modes).
K="$(_argv_at 0 moriio 1 mori Kimi-K3 /m/Kimi-K3)"
_has    "$K" "--quantization-config" "prefill: has --quantization-config"
_has    "$K" "int4_per_group_32" "prefill: MoE requantised to int4_per_group_32"
_has    "$K" "--enable-expert-parallel" "prefill: has --enable-expert-parallel (wideEP-only model)"
_has    "$K" "--reasoning-parser" "prefill: has --reasoning-parser"
_has    "$K" "kimi_k3" "prefill: reasoning parser is kimi_k3"
_has    "$K" '"cudagraph_mode":"NONE"' "prefill: cudagraph_mode NONE"
_has    "$K" "mori_high_throughput" "prefill: all2all = mori_high_throughput"
_has    "$K" '"kv_role":"kv_producer"' "prefill: kv_role = kv_producer"
_count  "$K" "--compilation-config" 1 "prefill: exactly one --compilation-config"
_hasnot "$K" "mori_low_latency" "prefill: not the decode all2all backend"

KD="$(_argv_at 1 moriio 1 mori Kimi-K3 /m/Kimi-K3)"
_has    "$KD" "--quantization-config" "decode: has --quantization-config"
_has    "$KD" '"cudagraph_mode":"PIECEWISE"' "decode: cudagraph_mode PIECEWISE"
_has    "$KD" "mori_low_latency" "decode: all2all = mori_low_latency"
_has    "$KD" '"kv_role":"kv_consumer"' "decode: kv_role = kv_consumer"
_count  "$KD" "--compilation-config" 1 "decode: exactly one --compilation-config"
_hasnot "$KD" "mori_high_throughput" "decode: not the prefill all2all backend"

echo ""
echo "=== moriio + TP (DeepSeek-V3, the TP baseline) ==="
for _r in 0 1; do
  T="$(_argv_at "$_r" moriio 0 '' DeepSeek-V3 /m/DSV3)"
  _role=prefill; [[ "$_r" == "1" ]] && _role=decode
  _hasadj "$T" "--tensor-parallel-size" "8" "$_role: --tensor-parallel-size 8"
  _count  "$T" "--compilation-config" 1 "$_role: exactly one --compilation-config"
  _has    "$T" '"+quant_fp8"' "$_role: +quant_fp8 kept"
  _hasadj "$T" "--block-size" "16" "$_role: block-size 16 (as wideEP)"
  _hasadj "$T" "--kv-cache-dtype" "fp8" "$_role: fp8 KV"
  _hasadj "$T" "--kv-cache-memory-bytes" "20000000000" "$_role: same per-GPU KV budget as wideEP"
  _has    "$T" "--no-enable-prefix-caching" "$_role: prefix caching off (as wideEP)"
  _hasnot "$T" "--enable-expert-parallel" "$_role: no expert parallel"
  _hasnot "$T" "--all2all-backend" "$_role: no all2all"
  _hasnot "$T" "--data-parallel-size" "$_role: no DP"
done
_has "$(_argv_at 1 moriio 0 '' DeepSeek-V3 /m/DSV3)" '"cudagraph_mode":"PIECEWISE"' "decode: PIECEWISE cudagraph"
_has "$(_argv_at 0 moriio 0 '' DeepSeek-V3 /m/DSV3)" '"cudagraph_mode":"NONE"' "prefill: eager (cudagraph NONE)"
_has "$(grep -m1 '^MORIIO_TP_MODELS=' "$SLURM")" '"DeepSeek-V3"' "slurm lets DeepSeek-V3 run moriio TP"
_hasnot "$(grep -m1 '^MORIIO_TP_MODELS=' "$SLURM")" '"GLM-5.1-FP8"' "GLM stays wideEP-only"

# Kimi-K3 is wideEP-only; moriio+TP for it is untested and must stay gated.
# Scoped to the array's own line: "Kimi-K3" also appears in MORI_EP_VALID_MODELS,
# so grepping the whole file would pass even with Kimi-K3 removed from this gate.
W="$(grep -m1 '^WIDE_EP_ONLY_MODELS=' "$SLURM")"
_has "$W" 'WIDE_EP_ONLY_MODELS=' "slurm declares WIDE_EP_ONLY_MODELS"
_has "$W" '"Kimi-K3"' "slurm gates Kimi-K3 as wideEP-only"
# MORI_EP_VALID_MODELS is a line-continued array, so take the whole block.
M="$(sed -n '/^MORI_EP_VALID_MODELS=/,/^)/p' "$SLURM")"
_has "$M" '"Kimi-K3"' "slurm accepts Kimi-K3 as a MoRI-EP model"
# validate_model_name runs before any connector gate, so a model missing from
# VALID_MODELS exits 1 no matter which lists above accept it.
V="$(sed -n '/^VALID_MODELS=/,/^)/p' "$SLURM")"
_has "$V" '"Kimi-K3"' "slurm VALID_MODELS accepts Kimi-K3"
_has "$V" '"Kimi-K3-MXFP4"' "slurm VALID_MODELS accepts Kimi-K3-MXFP4"

echo ""
echo "=== moriio + wideEP (Kimi-K3-MXFP4, 2P/2D TP2×DP8) ==="
_argv_k3() {
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=2 yD=2 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
    MODEL_NAME=Kimi-K3-MXFP4 MODEL_PATH=/m/K3 \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}
C="$(_argv_k3)"
_has    "$C" "--tensor-parallel-size" "K3 has --tensor-parallel-size"
_hasadj  "$C" "--tensor-parallel-size" "2" "K3 TP=2 (value adjacent to flag)"
_has    "$C" "--data-parallel-size" "K3 has --data-parallel-size"
_hasadj  "$C" "--data-parallel-size" "8" "K3 dp_size=8 (adjacent)"
_has    "$C" "--data-parallel-size-local" "K3 has dp_local flag"
_hasadj  "$C" "--data-parallel-size-local" "4" "K3 dp_local=4 (adjacent)"
_has    "$C" "--enable-expert-parallel" "K3 has EP"
_has    "$C" "moriio_pod_hosts" "K3 kv config has pod hosts"
_has    "$C" "--api-server-count=8" "K3 api-server-count=dp_size"
_has    "$C" "--reasoning-parser" "K3 reasoning parser flag"
_has    "$C" "kimi_k3" "K3 reasoning parser value"
_hasnot "$C" "-tp 1" "K3 not -tp 1"
_count  "$C" "--max-model-len" 1 "K3 --max-model-len once (recipe flag; MAX_MODEL_LEN not added again)"

echo ""
echo "=== -e EP_TP_SIZE=1 override beats the recipe (K3 falls back to plain wideEP -tp 1) ==="
Cov="$(env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=2 yD=2 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
    MODEL_NAME=Kimi-K3-MXFP4 MODEL_PATH=/m/K3 EP_TP_SIZE=1 \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f')"
_hasadj "$Cov" "-tp" "1" "EP_TP_SIZE=1 override -> -tp 1 (adjacent)"
_hasnot "$Cov" "--tensor-parallel-size" "EP_TP_SIZE=1 override -> no --tensor-parallel-size"

echo ""
echo "=== EP_TP_SIZE divisibility guard rejects an indivisible value ==="
if env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=2 yD=2 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
    MODEL_NAME=Kimi-K3-MXFP4 MODEL_PATH=/m/K3 EP_TP_SIZE=3 \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" >/dev/null 2>&1; then
  printf "  FAIL  EP_TP_SIZE=3 should be rejected (indivisible by GPUS_PER_NODE=8)\n"; fail=$((fail+1))
else
  printf "  PASS  EP_TP_SIZE=3 rejected (indivisible by GPUS_PER_NODE=8)\n"; pass=$((pass+1))
fi

echo ""
echo ""
echo "=== non-K3 wideEP: EP_TP_SIZE dormant (plain -tp 1, no role split) ==="
# emit argv for an explicit rank/topology cell
_argv_rank() { # connector wide ep model rank xP yD   (_ARGV_EXTRA="NAME=VALUE ...": more env)
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" ${_ARGV_EXTRA:-} \
    DRY_RUN=1 NODE_RANK="$5" xP="$6" yD="$7" CONNECTOR="$1" WIDE_EP="$2" EP_BACKEND="$3" \
    MODEL_NAME="$4" MODEL_PATH=/m/M MASTER_ADDR=10.0.0.1 \
    IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}
Dm="$(_argv_rank moriio 1 mori DeepSeek-V3 0 2 2)"
_hasadj "$Dm" "-tp" "1" "DSV3 wideEP -> -tp 1 (adjacent)"
_hasnot "$Dm" "--tensor-parallel-size" "DSV3 wideEP -> no --tensor-parallel-size"
# At EP_TP_SIZE=1 the router only targets master-node ranks; a pod-host list there
# would misroute them on the K3 connector (it maps rank -> host by remote_dp_size).
_hasnot "$Dm" "moriio_pod_hosts" "DSV3 wideEP 2P/2D -> no pod-hosts (EP_TP_SIZE=1)"
_has    "$Dm" "--api-server-count" "DSV3 wideEP -> has --api-server-count"
Dh="$(_argv_rank moriio 1 mori DeepSeek-V3 1 2 2)"
_has    "$Dh" "--headless" "DSV3 wideEP headless child -> --headless"
_hasnot "$Dh" "--kv-transfer-config" "DSV3 wideEP headless child -> no --kv-transfer-config"

echo ""
echo "=== multi-node layout: DeepSeek-V4 (its recipe sets MORIIO_MULTINODE=1), or any model on request ==="
# Child ranks carry the connector with proxy_ip emptied (the prefill side handshakes with every
# remote DP rank; an empty proxy_ip keeps them from registering with the router as workers).
V4h="$(_argv_rank moriio 1 mori DeepSeek-V4-Flash-FP8 1 2 2)"
_has    "$V4h" "--kv-transfer-config" "DSV4 wideEP headless child -> --kv-transfer-config"
_has    "$V4h" '"proxy_ip":""' "DSV4 wideEP headless child -> proxy_ip emptied"
_has    "$V4h" '"qp_per_transfer":4,"num_workers":4,"post_batch_size":-1' "DSV4 -> its recipe's transfer tuning (4 QPs, 4 workers, unbatched)"
DhOn="$(_ARGV_EXTRA="MORIIO_MULTINODE=1" _argv_rank moriio 1 mori DeepSeek-V3 1 2 2)"
_has    "$DhOn" '"proxy_ip":""' "MORIIO_MULTINODE=1 -> DSV3 child takes the multi-node layout"
_has    "$(cat "$SLURM" "$DIR/node.sh" 2>/dev/null)" 'MORIIO_MULTINODE:+-e MORIIO_MULTINODE=' "the launcher forwards MORIIO_MULTINODE to the container"

echo ""
echo "=== MoRI-IO read_mode only when asked for ==="
_hasnot "$Dm" "read_mode" "default config has no read_mode (connector default WRITE)"
Rm="$(_ARGV_EXTRA="MORIIO_READ_MODE=1" _argv_rank moriio 1 mori DeepSeek-V3 0 2 2)"
_has    "$Rm" '"read_mode":true' "MORIIO_READ_MODE=1 -> read_mode true"

echo ""
echo "=== EP_TP_SIZE>1 needs equal pools ==="
if env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=2 yD=1 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
    MODEL_NAME=Kimi-K3-MXFP4 MODEL_PATH=/m/K3 MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" >/dev/null 2>&1; then
  echo "  FAIL  EP_TP_SIZE=2 with xP=2 yD=1 should be rejected"; fail=$((fail+1))
else
  echo "  PASS  EP_TP_SIZE=2 with xP=2 yD=1 rejected"; pass=$((pass+1))
fi

echo ""
echo "=== TP_SIZE from cluster.sh does not leak into the wideEP layout ==="
# cluster.sh exports TP_SIZE=GPUS_PER_NODE for the colocated launcher; the disagg
# launcher reads only EP_TP_SIZE, so DSV3 stays TP1/DP16.
Dt="$(env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=2 yD=2 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
    MODEL_NAME=DeepSeek-V3 MODEL_PATH=/m/M TP_SIZE=8 MASTER_ADDR=10.0.0.1 \
    IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f')"
_hasadj "$Dt" "-tp" "1" "TP_SIZE=8 in env -> DSV3 still -tp 1"
_hasadj "$Dt" "--data-parallel-size" "16" "TP_SIZE=8 in env -> DSV3 still dp_size=16"

echo ""
echo "=== EP_TP_SIZE knob is model-agnostic (DSV3 behaves like K3 per value) ==="
_argv_eptp() { # model ep_tp_size
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=2 yD=2 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
    MODEL_NAME="$1" MODEL_PATH=/m/M EP_TP_SIZE="$2" MASTER_ADDR=10.0.0.1 \
    IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}
_guard_rejects() { # model ep_tp_size  (indivisible -> vllm_disagg exits nonzero)
  if env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
      DRY_RUN=1 NODE_RANK=0 xP=2 yD=2 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
      MODEL_NAME="$1" MODEL_PATH=/m/M EP_TP_SIZE="$2" MASTER_ADDR=10.0.0.1 \
      IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
      GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
      bash "$DIR/vllm_disagg.sh" >/dev/null 2>&1; then
    printf "  FAIL  %s EP_TP_SIZE=%s should be rejected (indivisible)\n" "$1" "$2"; fail=$((fail+1))
  else
    printf "  PASS  %s EP_TP_SIZE=%s rejected by divisibility guard\n" "$1" "$2"; pass=$((pass+1))
  fi
}
for M in DeepSeek-V3 Kimi-K3-MXFP4; do
  E1="$(_argv_eptp "$M" 1)"
  _hasadj "$E1" "-tp" "1" "$M EP_TP_SIZE=1 -> -tp 1 (adjacent)"
  _has    "$E1" "--api-server-count=8" "$M EP_TP_SIZE=1 -> api-server-count=8"
  E4="$(_argv_eptp "$M" 4)"
  _hasadj "$E4" "--tensor-parallel-size" "4" "$M EP_TP_SIZE=4 -> TP=4 (adjacent)"
  _has    "$E4" "--api-server-count=4" "$M EP_TP_SIZE=4 -> api-server-count=4"
  _guard_rejects "$M" 3
done

echo "=== KV_OFFLOAD=cpu, default backend = OffloadingConnector (moriio wideEP DSV3) ==="
O="$(_argv_off moriio 1 mori DeepSeek-V3 /m/DSV3 cpu)"
_has    "$O" "MultiConnector" "wraps in MultiConnector"
_has    "$O" "OffloadingConnector" "default backend adds OffloadingConnector (native)"
_hasnot "$O" "SimpleCPUOffloadConnector" "SimpleCPU not used unless selected"
_has    "$O" "cpu_bytes_to_use" "OffloadingConnector has cpu_bytes_to_use"
_has    "$O" "MoRIIOConnector" "base MoRIIOConnector preserved inside MultiConnector"
_has    "$O" "--enable-prefix-caching" "prefix caching enabled under offload"
_hasnot "$O" "--no-enable-prefix-caching" "no --no-enable-prefix-caching under offload"

echo ""
echo "=== KV_OFFLOAD=cpu, OFFLOAD_BACKEND=SimpleCPUOffloadConnector (moriio wideEP DSV3) ==="
OS="$(_argv_off moriio 1 mori DeepSeek-V3 /m/DSV3 cpu SimpleCPUOffloadConnector)"
_has    "$OS" "SimpleCPUOffloadConnector" "explicit SimpleCPUOffloadConnector selected"
_has    "$OS" "cpu_bytes_to_use" "SimpleCPUOffloadConnector has cpu_bytes_to_use"
_hasnot "$OS" "TieringOffloadingSpec" "SimpleCPU has no fs tier"

echo ""
echo "=== KV_OFFLOAD=fs, default backend = OffloadingConnector + TieringOffloadingSpec ==="
OF="$(_argv_off moriio 1 mori DeepSeek-V3 /m/DSV3 fs OffloadingConnector /mnt/nvme)"
_has    "$OF" "OffloadingConnector" "fs tier uses OffloadingConnector"
_has    "$OF" "TieringOffloadingSpec" "fs tier adds TieringOffloadingSpec"
_has    "$OF" "secondary_tiers" "fs tier adds secondary_tiers"

echo ""
echo "=== KV_OFFLOAD=cpu (tiered prefix cache; rixl deepep DSV3) ==="
OD="$(_argv_off rixl 1 deepep DeepSeek-V3 /m/DSV3 cpu)"
_has    "$OD" "MultiConnector" "wraps in MultiConnector"
_has    "$OD" "OffloadingConnector" "default backend adds OffloadingConnector (native)"
_has    "$OD" "NixlConnector" "base NixlConnector preserved inside MultiConnector"
_has    "$OD" "--enable-prefix-caching" "prefix caching enabled under offload"
_hasnot "$OD" "--no-enable-prefix-caching" "no --no-enable-prefix-caching under offload"

echo ""
echo "=== KV_OFFLOAD=none is unchanged (no MultiConnector; disagg recipe intact) ==="
N="$(_argv_off moriio 1 mori DeepSeek-V3 /m/DSV3 none)"
_hasnot "$N" "MultiConnector" "no MultiConnector when offload disabled"
_hasnot "$N" "OffloadingConnector" "no offload connector when offload disabled"
_has    "$N" "--no-enable-prefix-caching" "prefix caching stays off (base recipe)"

echo ""
echo "=== connector platform env files carry the RDMA-fix env ==="
# The ROCm-7.2.3 GPU-RDMA env now lives in per-connector .env files; the slurm
# sources connectors/<CONNECTOR>.env and forwards each var via docker -e.
S="$(cat "$SLURM" "$NODE")"
_has "$S" 'CONNECTOR_ENV_FILE="${CONNECTORS_DIR}/${CONNECTOR}.env"' "slurm sources connector .env"
_has "$S" '${CONNECTOR_ENV_ARGS}' "slurm forwards CONNECTOR_ENV_ARGS in docker run"
for cf in moriio rixl; do
  F="$DIR/connectors/${cf}.env"
  if [[ -f "$F" ]]; then
    E="$(cat "$F")"
    _has "$E" "PYTORCH_ALLOC_CONF=expandable_segments:False" "${cf}.env: PYTORCH_ALLOC_CONF"
    _has "$E" "PYTORCH_HIP_ALLOC_CONF=expandable_segments:False" "${cf}.env: PYTORCH_HIP_ALLOC_CONF"
    _has "$E" "HSA_ENABLE_IPC_MODE_LEGACY=0" "${cf}.env: IPC_MODE_LEGACY=0"
    _hasnot "$E" "MORI_GPU_ARCHS=" "${cf}.env: no MORI_GPU_ARCHS pin (the image's arch, or the detected GPU)"
  else
    printf "  FAIL  connectors/%s.env missing\n" "$cf"; fail=$((fail+1))
  fi
done
# parse check: the slurm's KEY=${KEY:-VAL} loop yields correct -e args (+ override wins)
_parse() { # $1=connector ; reads its .env with same logic as the slurm
  local A="" l k v
  while IFS= read -r l; do
    [[ "$l" =~ ^[[:space:]]*# || -z "${l// }" ]] && continue
    k="${l%%=*}"; v="${l#*=}"; A+=" -e ${k}=${!k:-$v}"
  done < "$DIR/connectors/$1.env"
  printf '%s' "$A"
}
_has "$(_parse moriio)" "-e PYTORCH_HIP_ALLOC_CONF=expandable_segments:False" "parse yields HIP_ALLOC -e arg"
_has "$(PYTORCH_HIP_ALLOC_CONF=expandable_segments:True _parse moriio)" "-e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True" "submit-time override wins"

# Per-shape warmup must stay opt-in: it is on the shared sweep path, so a default-on gate
# would change the measured TPOT of every already-validated recipe. GLM opts in via its
# models.yaml env:, and both GLM-only knobs need a docker -e line or they cannot be
# A/B-tested from the submit side (the recipe applies whenever the key is absent).
echo ""
echo "=== per-shape warmup is opt-in, not default-on ==="
B="$(cat "$DIR/benchmark_xPyD.sh")"
_has    "$B" '${SHAPE_WARMUP:-0}' "benchmark_xPyD.sh: warmup gate defaults OFF"
_hasnot "$B" '${SHAPE_WARMUP:-1}' "benchmark_xPyD.sh: gate is not default-on"
_OPTIN="$(python3 - "$DIR/models.yaml" <<'PY'
import sys, yaml
y = yaml.safe_load(open(sys.argv[1])) or {}
optin = [m for m, c in y.items()
         if isinstance(c, dict) and (c.get("env") or {}).get("SHAPE_WARMUP") == "1"]
print("[" + ",".join(sorted(optin)) + "]")
PY
)"
_has "$_OPTIN" "[GLM-5.1-FP8]" "models.yaml: GLM-5.1-FP8 is the ONLY warmup opt-in"
_has "$(cat "$SLURM" "$NODE")" '${SHAPE_WARMUP:+-e SHAPE_WARMUP=' "slurm forwards SHAPE_WARMUP override"
_has "$(cat "$SLURM" "$NODE")" '${USE_INDUCTOR_GRAPH_PARTITION:+-e USE_INDUCTOR_GRAPH_PARTITION=' "slurm forwards IGP override"

# MoRIIO READ mode must stay opt-in: the kv-transfer-config is built for every moriio model,
# so the default JSON has to be unchanged. The GLM-5.3-Flash and Kimi-K3.1 gfx942 cards opt in via their models.yaml env:.
echo ""
echo "=== MoRIIO read_mode is opt-in, not default-on ==="
C="$(cat "$DIR/connectors/moriio.sh")"
_has "$C" '${MORIIO_READ_MODE:-0}' "moriio.sh: read_mode gate defaults OFF"
_kv() { env "$@" bash -c 'source "$1"; KV_PORT=1 MASTER_ADDR=h PROXY_PORT=1 PROXY_PING_PORT=1 SERVE_PORT=1 LOCAL_PING_PORT=1 HANDSHAKE_PORT=1 NOTIFY_PORT=1 _moriio_build_kv_transfer_config kv_producer' _ "$DIR/connectors/moriio.sh"; }
_hasnot "$(_kv)" '"read_mode":true' "moriio.sh: default kv-transfer-config is not read mode (the key is left out: the connector's WRITE)"
_has "$(_kv MORIIO_READ_MODE=1)" '"read_mode":true' "moriio.sh: MORIIO_READ_MODE=1 sets read_mode true"
_OPTIN_RM="$(python3 - "$DIR/models.yaml" <<'PY'
import sys, yaml
y = yaml.safe_load(open(sys.argv[1])) or {}
optin = [m for m, c in y.items()
         if isinstance(c, dict) and (c.get("env") or {}).get("MORIIO_READ_MODE") == "1"]
print("[" + ",".join(sorted(optin)) + "]")
PY
)"
_has "$_OPTIN_RM" "[GLM-5.3-Flash-FP8-gfx942,GLM-5.3-Flash-MXFP4-gfx942,Kimi-K3.1-Pro-gfx942,Kimi-K3.1-Pro-gfx942-dspark]" "models.yaml: the GLM-5.3-Flash and Kimi-K3.1 gfx942 cards are the ONLY read_mode opt-ins"
_has "$(cat "$SLURM" "$DIR/node.sh")" '${MORIIO_READ_MODE:+-e MORIIO_READ_MODE=' "the launcher forwards MORIIO_READ_MODE override"
_has "$C" '--decode-policy "${ROUTER_DECODE_POLICY:-round_robin}"' "moriio.sh: router decode policy defaults to round_robin"
_OPTIN_RP="$(python3 - "$DIR/models.yaml" <<'PY'
import sys, yaml
y = yaml.safe_load(open(sys.argv[1])) or {}
print("[" + ",".join(sorted(m for m, c in y.items()
      if isinstance(c, dict) and (c.get("env") or {}).get("ROUTER_PREFILL_POLICY"))) + "]")
PY
)"
_has "$_OPTIN_RP" "[GLM-5.3-Flash-FP8-gfx942,GLM-5.3-Flash-MXFP4-gfx942,Kimi-K3.1-Pro-gfx942,Kimi-K3.1-Pro-gfx942-dspark]" "models.yaml: the GLM-5.3-Flash and Kimi-K3.1 gfx942 cards are the ONLY router-policy opt-ins"

# GLM-5.3-Flash runs MTP on BOTH legs (the transferred KV cache groups must match) with a
# FULL_AND_PIECEWISE decode graph; the speculative-config JSON must survive as ONE argv element.
echo ""
echo "=== GLM-5.3-Flash (gfx942): MTP on both legs, FAP decode, router policy opt-in ==="
_argv_role() { # role(0=prefill,1=decode) -> one argv element per line
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" DRY_RUN=1 NODE_RANK="$1" xP=1 yD=1 \
    CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori MODEL_NAME=GLM-5.3-Flash-FP8-gfx942 MODEL_PATH=/m/GLM53 \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT \
    PROXY_TYPE=vllm_router ROUTER_PORT=30000 bash "$DIR/vllm_disagg.sh" 2>/dev/null \
    | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f' | tr ' ' '\n'
}
_MTP='{"method":"mtp","num_speculative_tokens":1}'
GP="$(_argv_role 0)"; GD="$(_argv_role 1)"
_has "$(grep -A1 -x -- '--speculative-config' <<<"$GP")" "$_MTP" "GLM-5.3 prefill: --speculative-config MTP as one argv element"
_has "$(grep -A1 -x -- '--speculative-config' <<<"$GD")" "$_MTP" "GLM-5.3 decode: --speculative-config MTP as one argv element"
_has "$GD" '"cudagraph_mode":"FULL_AND_PIECEWISE"' "GLM-5.3 decode: FULL_AND_PIECEWISE"
_has "$GP" '--enforce-eager' "GLM-5.3 prefill: eager"
_has "$(cat "$SLURM" "$DIR/node.sh")" '${ROUTER_PREFILL_POLICY:+-e ROUTER_PREFILL_POLICY=' "the launcher forwards ROUTER_PREFILL_POLICY override"
# Per-leg env overrides are forwarded even when set empty (${VAR+...}), so an empty submit-time value beats models.yaml.
_has "$(cat "$SLURM" "$DIR/node.sh")" '${PREFILL_EXTRA_ENV+-e PREFILL_EXTRA_ENV=' "the launcher forwards PREFILL_EXTRA_ENV override (set-but-empty too)"
_has "$(cat "$SLURM" "$DIR/node.sh")" '${DECODE_EXTRA_ENV+-e DECODE_EXTRA_ENV=' "the launcher forwards DECODE_EXTRA_ENV override (set-but-empty too)"
# Long-context runner exports the same CSV as the sweep, with the parser's [RUNNING] header.
_has "$(cat "$DIR/benchmark_long_context.sh")" 'parse_to_csv.py' "long-context runner writes perf.csv via parse_to_csv.py"
_has "$(cat "$DIR/benchmark_long_context.sh")" '[RUNNING] prompts ${n_prompts} isl ${isl} osl ${osl} con ${con}' "long-context [RUNNING] header matches the parser format"
# A cell that fails before its result block must not take the next cell's throughput.
_PCSV_DIR="$(mktemp -d)"
printf '%s\n' 'Running the benchserving script for iter: 1' \
  '[RUNNING] prompts 2 isl 262144 osl 1024 con 1 (warmups=1, timeout 1800s)' 'request failed' \
  '[RUNNING] prompts 16 isl 262144 osl 1024 con 8 (warmups=1, timeout 1800s)' \
  '============ Serving Benchmark Result ============' 'Total token throughput (tok/s):          5000.00' \
  > "$_PCSV_DIR/log"
python3 "$DIR/parse_to_csv.py" "$_PCSV_DIR/log" -o "$_PCSV_DIR/out.csv" >/dev/null 2>&1
_PCSV="$(cat "$_PCSV_DIR/out.csv" 2>/dev/null)"
_has "$_PCSV" "8,262144,1024,5000.00" "parse_to_csv: the result is filed under its own cell (con 8)"
_hasnot "$_PCSV" "1,262144,1024,5000" "parse_to_csv: a failed cell's header does not claim the next result"
_has "$_PCSV" "1,262144,1024,0.00" "parse_to_csv: the failed cell stays visible, with no throughput"
rm -rf "$_PCSV_DIR"
_has "$(cat "$SLURM" "$DIR/node.sh")" '${ROUTER_DECODE_POLICY:+-e ROUTER_DECODE_POLICY=' "the launcher forwards ROUTER_DECODE_POLICY override"

# Kimi-K3.1 runs moriio + TP8 with DCP8 on BOTH legs (DCP must match across legs) and, on the
# DSpark card, the same draft on both legs; JSON flags must survive as ONE argv element.
echo ""
echo "=== Kimi-K3.1-Pro (gfx942): TP8 + DCP8 both legs, DSpark draft both legs ==="
_argv_k31() { # model role(0=prefill,1=decode) -> one argv element per line
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" DRY_RUN=1 NODE_RANK="$2" xP=1 yD=1 \
    CONNECTOR=moriio WIDE_EP=0 MODEL_NAME="$1" MODEL_PATH=/m/Kimi-K3.1-Pro \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT \
    PROXY_TYPE=vllm_router ROUTER_PORT=30000 bash "$DIR/vllm_disagg.sh" 2>/dev/null \
    | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f' | tr ' ' '\n'
}
_DSPARK='{"method":"dspark","model":"/m/Kimi-K3.1-Pro-DSpark-preview","num_speculative_tokens":7,"draft_sample_method":"probabilistic","rejection_sample_method":"block","kv_cache_dtype":"auto"}'
for _m in Kimi-K3.1-Pro-gfx942 Kimi-K3.1-Pro-gfx942-dspark; do
  for _r in 0 1; do
    _l=prefill; [[ $_r == 1 ]] && _l=decode
    K="$(_argv_k31 "$_m" "$_r")"
    _eq "$(grep -A1 -x -- '--tensor-parallel-size' <<<"$K" | tail -1)" 8 "$_m $_l: TP8"
    _eq "$(grep -A1 -x -- '--decode-context-parallel-size' <<<"$K" | tail -1)" 8 "$_m $_l: DCP8"
    _count "$K" "--tensor-parallel-size" 1 "$_m $_l: exactly one --tensor-parallel-size"
    _count "$K" "--compilation-config" 1 "$_m $_l: exactly one --compilation-config"
    _has "$(grep -A1 -x -- '--quantization-config' <<<"$K")" '{"moe":{"weight":"int4_per_group_32"}}' "$_m $_l: --quantization-config as one argv element"
    _has "$K" '"read_mode":true' "$_m $_l: MoRIIO read_mode"
    if [[ $_m == *-dspark ]]; then
      _has "$(grep -A1 -x -- '--speculative-config' <<<"$K")" "$_DSPARK" "$_m $_l: DSpark draft at \${MODEL_PATH}-DSpark-preview"
    else
      _hasnot "$K" '--speculative-config' "$_m $_l: no speculative decoding"
    fi
  done
done

# The slurm probes <root>/$MODEL_WEIGHTS_NAME (default MODEL_NAME). Run its real probe block
# with srun stubbed to "find" only the directory FOUND on every node.
echo ""
echo "=== MODEL_PATH probe (cluster.sh): MODEL_WEIGHTS_NAME (default MODEL_NAME) ==="
# The launcher resolves the weights with cluster_resolve_model_path (scripts/common/cluster.sh):
# its default candidates and the two functions, taken from cluster.sh, with srun standing in for
# the nodes (every node has FOUND, and nothing else).
_CLUSTER_SH="$DIR/../common/cluster.sh"
_PROBE_SH="$(mktemp)"; trap 'rm -f "$_PROBE_SH"' EXIT
cat > "$_PROBE_SH" <<'SH'
srun() { local i; for i in $(seq "${SLURM_NNODES:-1}"); do
  if [[ "$*" == *"_p='${FOUND}'"* ]]; then echo "n$i: + Found ${FOUND} fp=cfg real=${FOUND}"
  else echo "n$i: - not staged"; fi; done; }
dispatch_gather() { shift; srun "$@"; }   # the dispatcher's gather: every node, its output
SH
grep -E '^export (NVME_ROOT|SHARED_MOUNT|MODEL_DIR_CANDIDATES|MODEL_WEIGHTS_NAME|REQUIRE_LOCAL_WEIGHTS)=' "$_CLUSTER_SH" >> "$_PROBE_SH"
sed -n '/^cluster_check_model_path()/,/^}/p; /^cluster_resolve_model_path()/,/^}/p' "$_CLUSTER_SH" >> "$_PROBE_SH"
echo 'cluster_resolve_model_path >/dev/null 2>&1 && echo "RESOLVED=$MODEL_PATH" || echo "RESOLVED="' >> "$_PROBE_SH"
_probe() { # found_dir model_name [weights_name] -> resolved MODEL_PATH ("" if fatal)
  env -i PATH="$PATH" SLURM_NNODES=2 FOUND="$1" MODEL_NAME="$2" ${3:+MODEL_WEIGHTS_NAME="$3"} \
    bash "$_PROBE_SH" 2>/dev/null | sed -n 's/^RESOLVED=//p'
}
_NV=/mnt/m2m_nobackup/models_blog; _SH=/shared_inference/models_blog
_eq "$(_probe "$_NV/GLM-5.1-FP8" GLM-5.1-FP8)" "$_NV/GLM-5.1-FP8" "probe: unset MODEL_WEIGHTS_NAME resolves MODEL_NAME (NVMe)"
_eq "$(_probe "$_NV/GLM-5.3-Flash-FP8" GLM-5.3-Flash-FP8-gfx942 GLM-5.3-Flash-FP8)" "$_NV/GLM-5.3-Flash-FP8" "probe: GLM-5.3 gfx942 resolves the GLM-5.3-Flash-FP8 dir on NVMe"
_eq "$(_probe "$_SH/GLM-5.3-Flash-FP8" GLM-5.3-Flash-FP8-gfx942 GLM-5.3-Flash-FP8)" "$_SH/GLM-5.3-Flash-FP8" "probe: GLM-5.3 gfx942 falls back to the shared-FS dir"
_eq "$(_probe "$_NV/GLM-5.3-Flash-FP8" GLM-5.3-Flash-FP8-gfx942)" "" "probe: without MODEL_WEIGHTS_NAME the gfx942 key finds no weights"
_eq "$(_probe "$_NV/Kimi-K3.1-Pro" Kimi-K3.1-Pro-gfx942-dspark Kimi-K3.1-Pro)" "$_NV/Kimi-K3.1-Pro" "probe: Kimi-K3.1 dspark card resolves the Kimi-K3.1-Pro dir on NVMe"
_eq "$(_probe "$_SH/Kimi-K3.1-Pro" Kimi-K3.1-Pro-gfx942 Kimi-K3.1-Pro)" "$_SH/Kimi-K3.1-Pro" "probe: Kimi-K3.1 card falls back to the shared-FS dir"
_eq "$(_probe "$_NV/Kimi-K3.1-Pro" Kimi-K3.1-Pro-gfx942)" "" "probe: without MODEL_WEIGHTS_NAME the gfx942 key finds no weights"
_CARDS_WN="$(python3 - "$DIR/models.json" <<'PY'
import json, sys
print(sorted({(c["env_vars"]["MODEL_NAME"], c["env_vars"]["MODEL_WEIGHTS_NAME"])
              for c in json.load(open(sys.argv[1])) if "MODEL_WEIGHTS_NAME" in c.get("env_vars", {})}))
PY
)"
_eq "$_CARDS_WN" "[('GLM-5.3-Flash-FP8-gfx942', 'GLM-5.3-Flash-FP8'), ('GLM-5.3-Flash-MXFP4-gfx942', 'GLM-5.3-Flash-MXFP4'), ('Kimi-K3-MXFP4-MI355X', 'Kimi-K3-MXFP4'), ('Kimi-K3.1-Pro-gfx942', 'Kimi-K3.1-Pro'), ('Kimi-K3.1-Pro-gfx942-dspark', 'Kimi-K3.1-Pro')]" "models.json: only the arch-suffixed recipes over a shared checkpoint (GLM-5.3, Kimi-K3-MXFP4-MI355X, Kimi-K3.1) set MODEL_WEIGHTS_NAME"
_CARDS_MISS="$(python3 - "$DIR/models.json" <<'PY'
import json, sys
print(len([c for c in json.load(open(sys.argv[1]))
           if c["env_vars"].get("MODEL_NAME") in ("GLM-5.3-Flash-FP8-gfx942", "GLM-5.3-Flash-MXFP4-gfx942")
           and "MODEL_WEIGHTS_NAME" not in c["env_vars"]]))
PY
)"
_eq "$_CARDS_MISS" "0" "models.json: every GLM-5.3 gfx942 card sets MODEL_WEIGHTS_NAME"
_CARDS_MISS="$(python3 - "$DIR/models.json" <<'PY'
import json, sys
print(len([c for c in json.load(open(sys.argv[1]))
           if c["env_vars"].get("MODEL_NAME", "").startswith("Kimi-K3.1-Pro-gfx942") and "MODEL_WEIGHTS_NAME" not in c["env_vars"]]))
PY
)"
_eq "$_CARDS_MISS" "0" "models.json: every Kimi-K3.1 card sets MODEL_WEIGHTS_NAME"

# GLM-5.3-Flash-MXFP4: same argv as the FP8 card; the MXFP4 switches come from models.yaml env:, and
# VLLM_ROCM_MXFP4_MOE_FP8BLOCK reaches the prefill leg only (PREFILL_EXTRA_ENV, exported per leg).
echo ""
echo "=== GLM-5.3-Flash-MXFP4 (gfx942): per-leg env, argv identical to the FP8 card ==="
_out_role() { # model role(0=prefill,1=decode) -> full dry-run output
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" DRY_RUN=1 NODE_RANK="$2" xP=1 yD=1 \
    CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori MODEL_NAME="$1" MODEL_PATH=/m/GLM53 \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT \
    PROXY_TYPE=vllm_router ROUTER_PORT=30000 bash "$DIR/vllm_disagg.sh" 2>/dev/null
}
_argv_of() { awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f' | tr ' ' '\n'; }
MP="$(_out_role GLM-5.3-Flash-MXFP4-gfx942 0)"; MD="$(_out_role GLM-5.3-Flash-MXFP4-gfx942 1)"
FP="$(_out_role GLM-5.3-Flash-FP8-gfx942 0)"; FD="$(_out_role GLM-5.3-Flash-FP8-gfx942 1)"
_has "$MP" "===LEGENV log_prefix=prefill VLLM_ROCM_MXFP4_MOE_FP8BLOCK=1===" "GLM-5.3 MXFP4 prefill: MoE experts as exact FP8 blocks (per-leg env)"
_hasnot "$MD" "===LEGENV" "GLM-5.3 MXFP4 decode: no per-leg env (4-bit experts)"
_hasnot "$FP$FD" "===LEGENV" "GLM-5.3 FP8: no per-leg env"
_eq "$(_argv_of <<<"$MP")" "$(_argv_of <<<"$FP")" "GLM-5.3 MXFP4 prefill argv == FP8 prefill argv"
_eq "$(_argv_of <<<"$MD")" "$(_argv_of <<<"$FD")" "GLM-5.3 MXFP4 decode argv == FP8 decode argv"
_has "$C" 'PREFILL_EXTRA_ENV:-' "moriio.sh: per-leg env is opt-in (empty default)"
# Run the hook itself: a child started inside the launcher function sees only its leg's list (no glob
# expansion); the caller (router/benchmark on the same node) sees none of it.
_LEGHOOK="$(awk '/# Per-leg env, opt-in/{f=1} f; /===LEGENV/{exit}' "$DIR/connectors/moriio.sh")"
_leg() { (cd "$DIR" && env -i PATH="$PATH" PREFILL_EXTRA_ENV='LA=1 LB=*' DECODE_EXTRA_ENV='LC=2' log_prefix="$1" \
  bash -c "f() { $_LEGHOOK
  bash -c 'echo \"child LA=\${LA-} LB=\${LB-} LC=\${LC-}\"'
}; f; echo \"caller LA=\${LA-} LB=\${LB-} LC=\${LC-}\"" | tr '\n' ' '); }
_eq "$(_leg prefill)" "child LA=1 LB=* LC= caller LA= LB= LC= " "per-leg env: prefill child gets PREFILL_EXTRA_ENV only (no glob), caller gets nothing"
_eq "$(_leg decode)" "child LA= LB= LC=2 caller LA= LB= LC= " "per-leg env: decode child gets DECODE_EXTRA_ENV only, caller gets nothing"
_OPTIN_LEG="$(python3 - "$DIR/models.yaml" <<'PY'
import sys, yaml
y = yaml.safe_load(open(sys.argv[1])) or {}
print("[" + ",".join(sorted(m for m, c in y.items() if isinstance(c, dict)
      and ({"PREFILL_EXTRA_ENV", "DECODE_EXTRA_ENV"} & set(c.get("env") or {})))) + "]")
PY
)"
_has "$_OPTIN_LEG" "[GLM-5.3-Flash-MXFP4-gfx942]" "models.yaml: GLM-5.3-Flash-MXFP4-gfx942 is the ONLY per-leg env opt-in"
_eq "$(_probe "$_NV/GLM-5.3-Flash-MXFP4" GLM-5.3-Flash-MXFP4-gfx942 GLM-5.3-Flash-MXFP4)" "$_NV/GLM-5.3-Flash-MXFP4" "probe: GLM-5.3 MXFP4 gfx942 resolves the GLM-5.3-Flash-MXFP4 dir"

echo ""
echo "=== moriio + wideEP (Kimi-K3-MXFP4-MI355X, native MXFP4, 2P/2D TP1xDP16) ==="
M5="$(_argv_rank moriio 1 mori Kimi-K3-MXFP4-MI355X 0 2 2)"
_hasadj "$M5" "-tp" "1" "MI355X: -tp 1 (EP_TP_SIZE=1)"
_hasadj "$M5" "--data-parallel-size" "16" "MI355X: dp_size=16"
_hasadj "$M5" "--data-parallel-size-local" "8" "MI355X: dp_local=8"
_hasnot "$M5" "--quantization-config" "MI355X: no int4 requant (native MXFP4 on gfx950)"
_hasnot "$M5" "moriio_pod_hosts" "MI355X: no pod-hosts at EP_TP_SIZE=1"
_hasadj "$M5" "--max-num-batched-tokens" "4096" "MI355X: max-num-batched-tokens 4096"
_has    "$M5" "kimi_k3" "MI355X: kimi_k3 reasoning parser"
_count  "$M5" "--compilation-config" 1 "MI355X: exactly one --compilation-config"
M5D="$(_argv_rank moriio 1 mori Kimi-K3-MXFP4-MI355X 2 2 2)"
_has    "$M5D" '"cudagraph_mode":"PIECEWISE"' "MI355X decode: cudagraph PIECEWISE"
_has    "$M5D" "mori_low_latency" "MI355X decode: all2all = mori_low_latency"
_has "$(cat "$SLURM" "$NODE")" 'CONNECTOR_ENV_ARGS+=" -e MORI_GPU_ARCHS=${MAD_GPU_ARCH}"' "slurm: MoRI JIT arch follows the detected GPU"

echo ""
echo "=== GPU-arch gate (cluster_require_gpu_arch) ==="
# Runs on the batch node whether madengine or plain sbatch submitted the job, so
# this is where the two agree on which GPUs a recipe may use. MAD_GPU_ARCH stands in for the
# probe. Strict mode, because run_multinode.slurm sources cluster.sh under it.
_gate() { # detected allowed [extra env]
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" MAD_GPU_ARCH="$1" ${3:+$3} bash -c \
    'set -euo pipefail; . "$0" >/dev/null; cluster_require_gpu_arch M "$1"' \
    "$DIR/../common/cluster.sh" "$2" >/dev/null 2>&1
}
_gate gfx942 gfx942 && { echo "  PASS  gfx942 recipe on gfx942 runs"; pass=$((pass+1)); } || { echo "  FAIL  gfx942 recipe on gfx942 refused"; fail=$((fail+1)); }
_gate gfx950 gfx942 && { echo "  FAIL  gfx942 recipe on gfx950 was allowed"; fail=$((fail+1)); } || { echo "  PASS  gfx942 recipe on gfx950 refused"; pass=$((pass+1)); }
_gate gfx950 "gfx942,gfx950" && { echo "  PASS  multi-arch recipe on gfx950 runs"; pass=$((pass+1)); } || { echo "  FAIL  multi-arch recipe on gfx950 refused"; fail=$((fail+1)); }
_gate gfx950 "" && { echo "  PASS  unrestricted recipe runs anywhere"; pass=$((pass+1)); } || { echo "  FAIL  unrestricted recipe refused"; fail=$((fail+1)); }
_gate gfx950 gfx942 GPU_ARCH_CHECK=0 && { echo "  PASS  GPU_ARCH_CHECK=0 bypasses"; pass=$((pass+1)); } || { echo "  FAIL  GPU_ARCH_CHECK=0 did not bypass"; fail=$((fail+1)); }
_has "$(cat "$SLURM" "$NODE")" 'cluster_require_gpu_arch "${MODEL_NAME}" "${GPU_ARCHS}"' "slurm gates on the recipe's GPU_ARCHS"
_has "$(cat "$SLURM" "$NODE")" '${PERF_GPU_ARCH:+-e PERF_GPU_ARCH=' "slurm forwards the detected arch for the perf CSV"
if python3 "$DIR/../common/check_gpu_arch_declarations.py" "$DIR/../.." >/dev/null; then
  echo "  PASS  card skip_gpu_arch agrees with recipe GPU_ARCHS"; pass=$((pass+1))
else
  echo "  FAIL  card skip_gpu_arch disagrees with recipe GPU_ARCHS:"; fail=$((fail+1))
  python3 "$DIR/../common/check_gpu_arch_declarations.py" "$DIR/../.." | sed 's/^/        /'
fi

echo ""
echo "=== GLM-5.1 1P/1D runs TP8 within each pool, as its card says ==="
# The cards passed at 1P/1D with each pool TP8 x one DP rank. When wideEP moved from
# TP_SIZE to EP_TP_SIZE (default 1) they silently became TP1 x 8 DP ranks, and decode
# crashed in MoRI EP setup with every GPU holding the full non-expert weights. The card
# now carries EP_TP_SIZE; this reads the card itself, so a card edit shows up here.
_glm_card_env() { # card name -> KEY=VALUE lines of its env_vars
  python3 -c 'import json,sys
for m in json.load(open(sys.argv[1])):
    if m["name"] == sys.argv[2]:
        for k, v in m["env_vars"].items():
            if k != "DOCKER_IMAGE_NAME": print("%s=%s" % (k, v))' "$DIR/models.json" "$1"
}
for _card in pyt_vllm_disagg_mori_glm-5.1-fp8 pyt_vllm_disagg_mori_glm-5.1-fp8_niah; do
  mapfile -t _genv < <(_glm_card_env "$_card")
  for _rank in 0 1; do
    G="$(env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" "${_genv[@]}" \
        DRY_RUN=1 NODE_RANK="$_rank" MODEL_PATH=/m/GLM MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 \
        GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
        bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f')"
    _hasadj "$G" "--tensor-parallel-size" "8" "$_card rank $_rank: TP8"
    _hasadj "$G" "--data-parallel-size" "1" "$_card rank $_rank: one DP rank per pool"
    _hasnot "$G" "-tp 1" "$_card rank $_rank: not TP1"
  done
  # The pod-host list EP_TP_SIZE>1 adds is the one peer host, which is where rank 0 went anyway.
  _has "$G" '"moriio_pod_hosts":"10.0.0.1"' "$_card decode: pod hosts = the prefill master only"
done
_has "$(python3 -c 'import sys, yaml; print("KV_BLOCK_SIZE=%s" % yaml.safe_load(open(sys.argv[1]))["GLM-5.1-FP8"]["env"]["KV_BLOCK_SIZE"])' "$DIR/models.yaml")" 'KV_BLOCK_SIZE=1' "GLM recipe unchanged (block 1)"

echo ""
echo "=== rixl passes the resolved GPU_MEMORY_UTILIZATION (as moriio does) ==="
# rixl/TP used to pass no --gpu-memory-utilization, so vLLM used its
# built-in 0.92 and RCCL had no room for its first all-reduce.
Rt="$(_argv rixl 0 '' amd-Llama-3.3-70B-Instruct-FP8-KV /m/Llama)"
_hasadj "$Rt" "--gpu-memory-utilization" "0.8" "rixl TP: launcher fallback reaches vllm serve"
Rd="$(_argv rixl 1 deepep DeepSeek-V3 /m/DSV3)"
_hasadj "$Rd" "--gpu-memory-utilization" "0.8" "rixl deepep: launcher fallback reaches vllm serve"
Ro="$(env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=1 yD=1 CONNECTOR=rixl WIDE_EP=0 EP_BACKEND='' \
    MODEL_NAME=amd-Llama-3.3-70B-Instruct-FP8-KV MODEL_PATH=/m/Llama MASTER_ADDR=10.0.0.1 \
    IPADDRS=10.0.0.1,10.0.0.2 GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router \
    ROUTER_PORT=30000 GPU_MEMORY_UTILIZATION=0.7 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f')"
_hasadj "$Ro" "--gpu-memory-utilization" "0.7" "rixl TP: a submit-time GPU_MEMORY_UTILIZATION wins"
_count "$Ro" "--gpu-memory-utilization" 1 "rixl TP: the flag appears once"

echo "=== llama-70B TP: RCCL's MSCCL path is off (its scratch buffers filled the GPU) ==="
# The same export vllm_disagg.sh runs before vllm serve, taken from the script itself.
_YENV="$(awk '/_yaml_env="\$\(python3 - <<.PY.$/{f=1;next} f&&/^PY$/{exit} f' "$DIR/vllm_disagg.sh")"
_yexp() { MODELS_YAML="$DIR/models.yaml" MODEL_NAME="$1" python3 -c "$_YENV"; }
_has    "$(_yexp amd-Llama-3.3-70B-Instruct-FP8-KV)" "export RCCL_MSCCL_ENABLE=0" "llama-70B exports RCCL_MSCCL_ENABLE=0"
_hasnot "$(_yexp Qwen3-32B)" "RCCL_MSCCL_ENABLE" "scoped to llama-70B (Qwen3-32B unchanged)"
_hasnot "$(RCCL_MSCCL_ENABLE=1 MODELS_YAML="$DIR/models.yaml" MODEL_NAME=amd-Llama-3.3-70B-Instruct-FP8-KV python3 -c "$_YENV")" "RCCL_MSCCL_ENABLE" "a submit-time RCCL_MSCCL_ENABLE still wins"

echo "=== rixl deepep honours the recipe's KV knobs (as moriio does) ==="
# DeepSeek-V3 on rixl/deepep used to run with a hardcoded --block-size 1 and GPU-faulted.
Kd="$(_argv rixl 1 deepep DeepSeek-V3 /m/DSV3)"
_hasadj "$Kd" "--block-size" "16" "rixl deepep DeepSeek-V3: KV_BLOCK_SIZE=16 from models.yaml"
_hasadj "$Kd" "--kv-cache-memory-bytes" "20000000000" "rixl deepep DeepSeek-V3: KV_CACHE_MEMORY_BYTES from models.yaml"
_hasadj "$Kd" "--kv-cache-dtype" "fp8" "rixl deepep DeepSeek-V3: KV_CACHE_DTYPE from models.yaml"
_count "$Kd" "--block-size" 1 "rixl deepep: --block-size appears once"
Km="$(_argv moriio 1 mori DeepSeek-V3 /m/DSV3)"
_hasadj "$Km" "--block-size" "16" "moriio DeepSeek-V3: same block size (reference)"

echo "=== rixl deepep honours the recipe's AITER and cudagraph knobs (as moriio does) ==="
# With block 16 fixed, rixl/deepep decode still GPU-faulted: setup_env hardcoded
# VLLM_ROCM_USE_AITER_MLA=1 over the recipe's 0, so it ran ROCM_AITER_MLA (moriio: TRITON_MLA).
# _dryrun_emit prints the server's AITER env as "===ENV K=V" lines after the argv.
_raw_at() { # rank connector wide_ep ep_backend model model_path [VAR=value ...]
  local r="$1" c="$2" w="$3" e="$4" m="$5" p="$6"; shift 6
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK="$r" xP=1 yD=1 CONNECTOR="$c" WIDE_EP="$w" EP_BACKEND="$e" \
    MODEL_NAME="$m" MODEL_PATH="$p" MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 "$@" \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null
}
KdD="$(_raw_at 1 rixl 1 deepep DeepSeek-V3 /m/DSV3)"
KdP="$(_raw_at 0 rixl 1 deepep DeepSeek-V3 /m/DSV3)"
KmD="$(_raw_at 1 moriio 1 mori DeepSeek-V3 /m/DSV3)"
_has    "$KdD" "===ENV VLLM_ROCM_USE_AITER_MLA=0" "rixl deepep DeepSeek-V3 decode: AITER MLA off from models.yaml"
_has    "$KdP" "===ENV VLLM_ROCM_USE_AITER_MLA=0" "rixl deepep DeepSeek-V3 prefill: AITER MLA off from models.yaml"
_has    "$KmD" "===ENV VLLM_ROCM_USE_AITER_MLA=0" "moriio DeepSeek-V3 decode: AITER MLA off (reference)"
_has    "$KdD" "===ENV VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0" "rixl deepep: shared-experts fusion stays off"
_has    "$KdD" '"cudagraph_mode":"PIECEWISE"' "rixl deepep DeepSeek-V3 decode: cudagraph PIECEWISE from models.yaml"
_hasnot "$KdD" "FULL_DECODE_ONLY" "rixl deepep DeepSeek-V3 decode: no FULL_DECODE_ONLY"
_count  "$KdD" "--compilation-config" 1 "rixl deepep decode: exactly one --compilation-config"
_count  "$KdD" "--cudagraph-capture-sizes" 1 "rixl deepep decode: exactly one --cudagraph-capture-sizes"
_has    "$KdP" "--enforce-eager" "rixl deepep prefill: still eager"
_hasnot "$KdP" "--compilation-config" "rixl deepep prefill: no --compilation-config"
# A submit-time value still wins over the recipe (the recipe env yields to it).
KdO="$(_raw_at 1 rixl 1 deepep DeepSeek-V3 /m/DSV3 VLLM_ROCM_USE_AITER_MLA=1 DECODE_CUDAGRAPH_MODE=FULL_DECODE_ONLY)"
_has    "$KdO" "===ENV VLLM_ROCM_USE_AITER_MLA=1" "rixl deepep: a submit-time VLLM_ROCM_USE_AITER_MLA wins"
_has    "$KdO" '"cudagraph_mode":"FULL_DECODE_ONLY"' "rixl deepep: a submit-time DECODE_CUDAGRAPH_MODE wins"

echo "=== benchmark clients request the name the servers register ==="
# Kimi-K3-MXFP4's recipe serves "kimi-k3"; NIAH asked for MODEL_PATH and every request 404'd.
_has "$(_raw_at 0 moriio 1 mori Kimi-K3-MXFP4 /m/K3)" "===ENV SERVED_MODEL_NAME=kimi-k3" "Kimi-K3-MXFP4: served name from the recipe's --served-model-name"
_has "$(_raw_at 0 moriio 1 mori DeepSeek-V3 /m/DSV3)" "===ENV SERVED_MODEL_NAME=/m/DSV3" "DeepSeek-V3: no --served-model-name, so MODEL_PATH (vLLM's default)"
_has "$(_raw_at 0 moriio 0 '' amd-Llama-3.3-70B-Instruct-FP8-KV /m/Llama)" "===ENV SERVED_MODEL_NAME=/m/Llama" "Llama TP: unchanged, MODEL_PATH"
_has "$(grep -F 'NIAH_MODEL=' "$DIR/benchmark_niah.sh")" 'NIAH_MODEL="${NIAH_MODEL:-${SERVED_MODEL_NAME:-${MODEL_PATH}}}"' "NIAH requests SERVED_MODEL_NAME unless NIAH_MODEL is set"

echo "=== the start-up watch fails fast on a worker's CUDA OOM ==="
# One decode worker's OOM left the engine hung until vLLM's 3600s engine-ready timeout.
_FRE="$(grep -E "^_FATAL_SERVER_LOG_RE=" "$DIR/vllm_disagg.sh" | sed -E "s/^_FATAL_SERVER_LOG_RE='(.*)'$/\1/")"
_oom='(Worker_DP3_TP1_EP7 pid=4147) ERROR 09-30 00:44:26 torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.00 GiB.'
grep -Eq -- "$_FRE" <<<"$_oom" && { echo "  PASS  a worker's torch.OutOfMemoryError is fatal"; pass=$((pass+1)); } || { echo "  FAIL  a worker's torch.OutOfMemoryError is fatal"; fail=$((fail+1)); }
grep -Eq -- "$_FRE" <<<"INFO 09-30 00:17:10 [gpu_worker.py:491] Initial free memory 172.74 GiB" && { echo "  FAIL  an ordinary memory INFO line is not fatal"; fail=$((fail+1)); } || { echo "  PASS  an ordinary memory INFO line is not fatal"; pass=$((pass+1)); }

for _l in '(Worker pid=2581) ERROR 10-18 06:41:28 [multiproc_executor.py:898] WorkerProc failed to start.' \
          '(EngineCore_DP12 pid=430) Exception: WorkerProc initialization failed due to an exception in a background process. See stack trace for root cause.'; do
    grep -Eq -- "$_FRE" <<<"$_l" && { echo "  PASS  fatal: ${_l:0:60}..."; pass=$((pass+1)); } || { echo "  FAIL  fatal: ${_l:0:60}..."; fail=$((fail+1)); }
done

echo "=== the start-up watch notices a server that died on another node ==="
# C3 (2 decode nodes): a worker died on decode NODE3 while the wait watched decode NODE2,
# and the job sat 70 min in start-up.
_WT="$(mktemp -d)"; mkdir -p "$_WT/7"
_WFUNCS="$(sed -n '/^_FATAL_SERVER_LOG_RE=/p' "$DIR/vllm_disagg.sh"; sed -n '/^_print_log_tail() {/,/^}/p;/^_wait_log_signal_or_fail() {/,/^}/p' "$DIR/vllm_disagg.sh")"
printf 'INFO loading\n' > "$_WT/7/decode_NODE2.log"; printf 'INFO up\nApplication startup complete.\n' > "$_WT/7/prefill_NODE0.log"
printf '(Worker pid=2581) ERROR WorkerProc failed to start.\nValueError: Free memory on device cuda:4 (140.65/191.98 GiB) on startup is less than desired\n' > "$_WT/7/decode_NODE3.log"
_t0=$(date +%s)
_WO="$(env -i ${MADFAB} PATH="$PATH" JOB_ABORT_FILE="$_WT/7/ABORTED" bash -c "$_WFUNCS
_job_fail() { echo \"JOBFAIL: \$1\"; exit 3; }
_wait_log_signal_or_fail $_WT/7/decode_NODE2.log 'decode master' 'Application startup complete.' 60 1" 2>&1)"
_wt=$(( $(date +%s) - _t0 ))
_has "$_WO" "JOBFAIL: decode master failed to start after 0s: a server died (see the log tail above): $_WT/7/decode_NODE3.log" \
     "a worker dead on decode NODE3 fails the wait on decode NODE2 at once"
_has "$_WO" "Free memory on device cuda:4" "the dead server's own error is printed"
_has "took<5s=$([ "$_wt" -lt 5 ] && echo yes || echo no)" "took<5s=yes" "no waiting for the timeout"
rm -f "$_WT/7/decode_NODE3.log"; printf 'Application startup complete.\n' >> "$_WT/7/decode_NODE2.log"
_WO="$(env -i ${MADFAB} PATH="$PATH" JOB_ABORT_FILE="$_WT/7/ABORTED" bash -c "$_WFUNCS
_job_fail() { echo \"JOBFAIL: \$1\"; exit 3; }
_wait_log_signal_or_fail $_WT/7/decode_NODE2.log 'decode master' 'Application startup complete.' 60 1" 2>&1)"
_has "$_WO" "Ready: decode master" "healthy servers: the wait returns ready"
rm -rf "$_WT"

echo ""
echo "=== MoRIIO transfer tuning reaches the connector config, only when set ==="
# The connector ignores VLLM_MORIIO_QP_PER_TRANSFER / _NUM_WORKERS / _POST_BATCH_SIZE as
# environment variables ("deprecated and ignored"); they must be in kv_connector_extra_config.
_argv_tune() { # rank [VAR=value ...] -> argv of the DeepSeek-V3 wideEP moriio server
  local r="$1"; shift
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK="$r" xP=1 yD=1 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
    MODEL_NAME=DeepSeek-V3 MODEL_PATH=/m/DSV3 MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 "$@" \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}
T0="$(_argv_tune 0)"
_hasnot "$T0" '"qp_per_transfer"' "unset: no qp_per_transfer key (connector default 1, as every validated run)"
_hasnot "$T0" '"num_workers"' "unset: no num_workers key"
_hasnot "$T0" '"post_batch_size"' "unset: no post_batch_size key"
T1="$(_argv_tune 1 VLLM_MORIIO_QP_PER_TRANSFER=2 VLLM_MORIIO_NUM_WORKERS=4 VLLM_MORIIO_POST_BATCH_SIZE=-1)"
_has "$T1" '"qp_per_transfer":2' "set: qp_per_transfer is an integer in kv_connector_extra_config (decode)"
_has "$T1" '"num_workers":4' "set: num_workers in kv_connector_extra_config"
_has "$T1" '"post_batch_size":-1' "set: post_batch_size accepts -1"
_has "$(_argv_tune 0 VLLM_MORIIO_QP_PER_TRANSFER=2)" '"qp_per_transfer":2' "set: prefill gets it too"
_hasnot "$(cat "$DIR/connectors/moriio.env")" "VLLM_MORIIO_QP_PER_TRANSFER=" "moriio.env no longer sets a value the connector ignores"
# Only the DeepSeek-V4 recipes set them: their validated tuning (4 QPs, 4 workers, unbatched posts).
# Every other recipe's runs were validated on the connector's defaults.
_MORIIO_TUNED="$(python3 - "$DIR/models.yaml" <<'PY'
import sys, yaml
r = yaml.safe_load(open(sys.argv[1]))
print(" ".join(sorted(m for m, v in r.items() if isinstance(v, dict)
                      and any(k.startswith("VLLM_MORIIO_") for k in (v.get("env") or {})))))
PY
)"
_has "[${_MORIIO_TUNED}]" "[DeepSeek-V4-Flash-FP8 DeepSeek-V4-Pro-FP8]" "only the DeepSeek-V4 recipes set the VLLM_MORIIO_* tuning (their validated values)"
_has "$(cat "$DIR/run_xPyD_models.slurm" "$DIR/node.sh")" '${VLLM_MORIIO_POST_BATCH_SIZE:+-e VLLM_MORIIO_POST_BATCH_SIZE=' "slurm forwards VLLM_MORIIO_POST_BATCH_SIZE"

echo ""
echo "=== every multi-node card tells madengine where its results are ==="
# For a multi-node job madengine records results only from the card's multiple_results CSV
# (or performance: lines, which these launchers do not print); without it a run records nothing.
# The launchers publish perf_<MODEL_NAME>.csv into the job directory.
for _cat in "$DIR/models.json" "$DIR/../sglang_disagg/models.json" "$DIR/../vllm_multinode/models.json"; do
  _bad="$(python3 - "$_cat" <<'PY'
import json, os, sys, yaml
cat = sys.argv[1]
def model_name(c):
    env = c.get("env_vars", {})
    if env.get("MODEL_NAME"):
        return env["MODEL_NAME"]
    # A card may take MODEL_NAME from its layered mad-config (madengine applies model.env).
    if env.get("MAD_CONFIG"):
        y = yaml.safe_load(open(os.path.join(os.path.dirname(cat), env["MAD_CONFIG"]))) or {}
        return ((y.get("model") or {}).get("env") or {}).get("MODEL_NAME")
bad = [c["name"] for c in json.load(open(cat))
       if c.get("multiple_results") != "perf_%s.csv" % model_name(c)]
print(" ".join(bad) or "none")
PY
)"
  _has "$_bad" "none" "$(basename "$(dirname "$_cat")")/models.json: every card declares multiple_results=perf_<MODEL_NAME>.csv"
done
# launcher_verdict (common/launcher/launcher_lib.sh, behaviour in launcher_lib_assert.sh)
# publishes the run's perf.csv as perf_<MODEL_NAME>.csv through cluster_job_verdict.
_has "$(cat "$DIR/../common/launcher/launcher_lib.sh")" \
    'cluster_job_verdict "${LAUNCHER_RC:-1}" "${LOG_PATH}/${SLURM_JOB_ID}/perf.csv" \' \
    "launcher_verdict publishes the run's perf.csv"
_has "$(cat "$DIR/../common/launcher/launcher_lib.sh")" '"$(pwd)/perf_${MODEL_NAME}.csv" "$require"' \
    "as perf_<MODEL_NAME>.csv in the job directory"
# Each launcher publishes through cluster_job_verdict (cluster.sh); its behaviour is
# checked in common/tests/launcher_verdict_assert.sh.
for _l in run_xPyD_models.slurm ../sglang_disagg/run_xPyD_models.slurm ../vllm_multinode/run_multinode.slurm; do
  _has "$(cat "$DIR/$_l")" 'launcher_verdict' \
      "$(basename "$(dirname "$DIR/$_l")") launcher gives the verdict through launcher_verdict"
done

echo ""
echo "=== a bad VLLM_MORIIO_* value stops the run (not a server with no connector) ==="
_bad_out="$(env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" DRY_RUN=1 NODE_RANK=0 xP=1 yD=1 \
    CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori MODEL_NAME=DeepSeek-V3 MODEL_PATH=/m/M \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT \
    PROXY_TYPE=vllm_router ROUTER_PORT=30000 VLLM_MORIIO_NUM_WORKERS=four \
    bash "$DIR/vllm_disagg.sh" 2>&1)"; _bad_rc=$?
_has    "$_bad_out" "is not an integer" "VLLM_MORIIO_NUM_WORKERS=four -> says why"
_hasnot "$_bad_out" "===DRYRUN" "VLLM_MORIIO_NUM_WORKERS=four -> no server command"
if [[ "$_bad_rc" != "0" ]]; then echo "  PASS  VLLM_MORIIO_NUM_WORKERS=four -> non-zero exit"; pass=$((pass+1));
else echo "  FAIL  VLLM_MORIIO_NUM_WORKERS=four -> exit 0"; fail=$((fail+1)); fi

echo "=== moriio + wideEP 2P2D (multi-node layout, MORIIO_MULTINODE=1): peer hosts in kv_connector_extra_config ==="
# The layout the DeepSeek-V4 recipes ask for; other models opt in (their images may predate vLLM #65098).
P0="$(_ARGV_EXTRA=MORIIO_MULTINODE=1 _argv_node moriio 1 mori DeepSeek-V3 /m/DSV3 2 2 0)"
P1="$(_ARGV_EXTRA=MORIIO_MULTINODE=1 _argv_node moriio 1 mori DeepSeek-V3 /m/DSV3 2 2 1)"
D2="$(_ARGV_EXTRA=MORIIO_MULTINODE=1 _argv_node moriio 1 mori DeepSeek-V3 /m/DSV3 2 2 2)"
_hasnot "$(_argv_node moriio 1 mori DeepSeek-V3 /m/DSV3 2 2 0)" "remote_hosts" "DSV3 2P2D by default: master-node ranks, no peer hosts"
B1="$(_argv moriio 1 mori DeepSeek-V3 /m/DSV3)"
_has    "$P0" '"remote_hosts":["10.0.0.3","10.0.0.4"]' "prefill master: remote_hosts = decode nodes"
_has    "$P0" '"remote_dp_size_local":8' "prefill master: remote_dp_size_local = GPUs per node"
_has    "$P1" "--headless" "prefill child: headless"
_has    "$P1" '"proxy_ip":""' "prefill child: does not register with the router"
_has    "$P1" '"remote_hosts":["10.0.0.3","10.0.0.4"]' "prefill child: remote_hosts = decode nodes"
_has    "$D2" '"remote_hosts":["10.0.0.1","10.0.0.2"]' "decode master: remote_hosts = prefill nodes"
_hasnot "$B1" "remote_hosts" "1P1D wideEP: no remote_hosts"
_has "$(cat "$SLURM" "$DIR/node.sh" 2>/dev/null)" '${MORI_PROXY_PING_PORT:+-e MORI_PROXY_PING_PORT=' "slurm forwards MORI_PROXY_PING_PORT"

echo ""
echo "=== wideEP master gets --enable-scale-out when asked (cache_aware token keys); child and ENABLE_SCALE_OUT=0 do not ==="
_argv_so() { # node_rank enable_scale_out
  env -i ${MADFAB} PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" ENABLE_SCALE_OUT="$2" \
    DRY_RUN=1 NODE_RANK="$1" xP=2 yD=2 CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori \
    MODEL_NAME=DeepSeek-V3 MODEL_PATH=/m/DSV3 MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}
_has    "$(_argv_so 0 1)" "--enable-scale-out" "prefill master: --enable-scale-out with ENABLE_SCALE_OUT=1"
_has    "$(_argv_so 2 1)" "--enable-scale-out" "decode master: --enable-scale-out with ENABLE_SCALE_OUT=1"
_hasnot "$(_argv_so 1 1)" "--enable-scale-out" "prefill child (headless): no --enable-scale-out"
_hasnot "$(_argv_so 0 0)" "--enable-scale-out" "ENABLE_SCALE_OUT=0: no --enable-scale-out"

echo ""
echo "=== router policy: moriio prefill defaults to cache_aware, decode/global to round_robin; knobs reach the router ==="
MS="$(cat "$DIR/connectors/moriio.sh")"
_has "$MS" '--prefill-policy "${_prefill_policy}"' "moriio: router prefill policy comes from _moriio_prefill_policy"
_pp() { # env assignments... -> prefill policy chosen by moriio.sh
  env -i PATH="$PATH" "$@" bash -c "source '$DIR/connectors/offloading.inc.sh'; $(awk '/^_moriio_prefill_policy\(\)/,/^}/' "$DIR/connectors/moriio.sh"); _moriio_prefill_policy"
}
_has "$(_pp KV_OFFLOAD=none)" "round_robin" "prefill policy: round_robin without prefix caching (no offload)"
_has "$(_pp KV_OFFLOAD=cpu)" "cache_aware" "prefill policy: cache_aware with KV offload"
_has "$(_pp KV_OFFLOAD=none ENABLE_PREFIX_CACHING=1)" "cache_aware" "prefill policy: cache_aware with ENABLE_PREFIX_CACHING=1"
_has "$(_pp KV_OFFLOAD=none BENCHMARK_SCRIPT=agentic)" "cache_aware" "prefill policy: cache_aware for the agentic benchmark"
_has "$(_pp KV_OFFLOAD=cpu ROUTER_PREFILL_POLICY=round_robin)" "round_robin" "prefill policy: ROUTER_PREFILL_POLICY overrides"
_has "$MS" '--decode-policy "${ROUTER_DECODE_POLICY:-round_robin}"' "moriio: decode policy defaults to round_robin"
_has "$MS" '--policy "${ROUTER_POLICY:-round_robin}"' "moriio: global policy defaults to round_robin"
RS="$(cat "$DIR/connectors/rixl.sh")"
_has "$RS" '--prefill-policy "${ROUTER_PREFILL_POLICY:-round_robin}"' "rixl: prefill policy overridable via ROUTER_PREFILL_POLICY"
_hasnot "$RS" '--prefill-policy round_robin' "rixl: router policy no longer hardcoded"
_has "$(cat "$SLURM" "$DIR/node.sh" 2>/dev/null)" '${ROUTER_PREFILL_POLICY:+-e ROUTER_PREFILL_POLICY=' "slurm forwards ROUTER_PREFILL_POLICY"

echo ""
echo "======================================================"
echo "  argv_assert: ${pass} passed, ${fail} failed"
echo "======================================================"
[[ "$fail" == "0" ]]
