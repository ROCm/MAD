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
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SLURM="$DIR/run_xPyD_models.slurm"
pass=0; fail=0

# emit argv for a cell
_argv() { # connector wide_ep ep_backend model model_path
  env -i PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=1 yD=1 CONNECTOR="$1" WIDE_EP="$2" EP_BACKEND="$3" \
    MODEL_NAME="$4" MODEL_PATH="$5" MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}

# emit argv for a cell with a KV_OFFLOAD tier set
_argv_off() { # connector wide_ep ep_backend model model_path kv_offload [backend] [disk_path]
  env -i PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK=0 xP=1 yD=1 CONNECTOR="$1" WIDE_EP="$2" EP_BACKEND="$3" \
    MODEL_NAME="$4" MODEL_PATH="$5" KV_OFFLOAD="$6" ${7:+OFFLOAD_BACKEND="$7"} ${8:+OFFLOAD_DISK_PATH="$8"} \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}

# emit argv for one node of a multi-node (2P2D) cell
_argv_node() { # connector wide_ep ep_backend model model_path xP yD node_rank
  env -i PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" \
    DRY_RUN=1 NODE_RANK="$8" xP="$6" yD="$7" CONNECTOR="$1" WIDE_EP="$2" EP_BACKEND="$3" \
    MODEL_NAME="$4" MODEL_PATH="$5" MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 \
    GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT PROXY_TYPE=vllm_router ROUTER_PORT=30000 \
    bash "$DIR/vllm_disagg.sh" 2>/dev/null | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f'
}
_has()   { grep -qF -- "$2" <<<"$1" && { printf "  PASS  %s\n" "$3"; pass=$((pass+1)); } || { printf "  FAIL  %s (missing: %s)\n" "$3" "$2"; fail=$((fail+1)); }; }
_hasnot(){ grep -qF -- "$2" <<<"$1" && { printf "  FAIL  %s (unexpected: %s)\n" "$3" "$2"; fail=$((fail+1)); } || { printf "  PASS  %s\n" "$3"; pass=$((pass+1)); }; }
_count() { local n; n="$(grep -cF -- "$2" <<<"$1")"; [[ "$n" == "$3" ]] && { printf "  PASS  %s (=%s)\n" "$4" "$n"; pass=$((pass+1)); } || { printf "  FAIL  %s (got %s want %s)\n" "$4" "$n" "$3"; fail=$((fail+1)); }; }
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
S="$(cat "$SLURM")"
_has "$S" 'CONNECTOR_ENV_FILE="${SCRIPT_DIR}/connectors/${CONNECTOR}.env"' "slurm sources connector .env"
_has "$S" '${CONNECTOR_ENV_ARGS}' "slurm forwards CONNECTOR_ENV_ARGS in docker run"
for cf in moriio rixl; do
  F="$DIR/connectors/${cf}.env"
  if [[ -f "$F" ]]; then
    E="$(cat "$F")"
    _has "$E" "PYTORCH_ALLOC_CONF=expandable_segments:False" "${cf}.env: PYTORCH_ALLOC_CONF"
    _has "$E" "PYTORCH_HIP_ALLOC_CONF=expandable_segments:False" "${cf}.env: PYTORCH_HIP_ALLOC_CONF"
    _has "$E" "HSA_ENABLE_IPC_MODE_LEGACY=0" "${cf}.env: IPC_MODE_LEGACY=0"
    _has "$E" "MORI_GPU_ARCHS=gfx942" "${cf}.env: MORI_GPU_ARCHS"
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
_has "$(cat "$SLURM")" '${SHAPE_WARMUP:+-e SHAPE_WARMUP=' "slurm forwards SHAPE_WARMUP override"
_has "$(cat "$SLURM")" '${USE_INDUCTOR_GRAPH_PARTITION:+-e USE_INDUCTOR_GRAPH_PARTITION=' "slurm forwards IGP override"

# MoRIIO READ mode must stay opt-in: the kv-transfer-config is built for every moriio model,
# so the default JSON has to be unchanged. The GLM-5.3-Flash and Kimi-K3.1 gfx942 cards opt in via their models.yaml env:.
echo ""
echo "=== MoRIIO read_mode is opt-in, not default-on ==="
C="$(cat "$DIR/connectors/moriio.sh")"
_has "$C" '${MORIIO_READ_MODE:-0}' "moriio.sh: read_mode gate defaults OFF"
_kv() { env "$@" bash -c 'source "$1"; KV_PORT=1 MASTER_ADDR=h PROXY_PORT=1 PROXY_PING_PORT=1 SERVE_PORT=1 LOCAL_PING_PORT=1 HANDSHAKE_PORT=1 NOTIFY_PORT=1 _moriio_build_kv_transfer_config kv_producer' _ "$DIR/connectors/moriio.sh"; }
_has "$(_kv)" '"read_mode":false' "moriio.sh: default kv-transfer-config has read_mode false"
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
_has "$(cat "$SLURM")" '${MORIIO_READ_MODE:+-e MORIIO_READ_MODE=' "slurm forwards MORIIO_READ_MODE override"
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
  env -i PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" DRY_RUN=1 NODE_RANK="$1" xP=1 yD=1 \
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
_has "$(cat "$SLURM")" '${ROUTER_PREFILL_POLICY:+-e ROUTER_PREFILL_POLICY=' "slurm forwards ROUTER_PREFILL_POLICY override"
# Per-leg env overrides are forwarded even when set empty (${VAR+...}), so an empty submit-time value beats models.yaml.
_has "$(cat "$SLURM")" '${PREFILL_EXTRA_ENV+-e PREFILL_EXTRA_ENV=' "slurm forwards PREFILL_EXTRA_ENV override (set-but-empty too)"
_has "$(cat "$SLURM")" '${DECODE_EXTRA_ENV+-e DECODE_EXTRA_ENV=' "slurm forwards DECODE_EXTRA_ENV override (set-but-empty too)"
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
_hasnot "$_PCSV" "1,262144,1024," "parse_to_csv: a failed cell's header does not claim the next result"
rm -rf "$_PCSV_DIR"
_has "$(cat "$SLURM")" '${ROUTER_DECODE_POLICY:+-e ROUTER_DECODE_POLICY=' "slurm forwards ROUTER_DECODE_POLICY override"

# Kimi-K3.1 runs moriio + TP8 with DCP8 on BOTH legs (DCP must match across legs) and, on the
# DSpark card, the same draft on both legs; JSON flags must survive as ONE argv element.
echo ""
echo "=== Kimi-K3.1-Pro (gfx942): TP8 + DCP8 both legs, DSpark draft both legs ==="
_argv_k31() { # model role(0=prefill,1=decode) -> one argv element per line
  env -i PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" DRY_RUN=1 NODE_RANK="$2" xP=1 yD=1 \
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

# MiniMax-M3(.1) NVFP4 on gfx950 runs moriio + TP4; both legs keep the checkpoint NVFP4 experts on the
# AITER NVFP4 MoE backend (W4A16: --quantization-config.moe.activation null), with no online weight
# re-quantization (no other --quantization-config).
echo ""
echo "=== MiniMax-M3.1-Flash / M3 NVFP4 (gfx950): TP4 both legs, native NVFP4 experts ==="
_argv_mm() { # model role(0=prefill,1=decode) -> one argv element per line
  env -i PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" DRY_RUN=1 NODE_RANK="$2" xP=1 yD=1 \
    CONNECTOR=moriio WIDE_EP=0 MODEL_NAME="$1" MODEL_PATH=/m/MiniMax \
    MASTER_ADDR=10.0.0.1 IPADDRS=10.0.0.1,10.0.0.2 GPUS_PER_NODE=8 SLURM_JOB_ID=ASSERT \
    PROXY_TYPE=vllm_router ROUTER_PORT=30000 bash "$DIR/vllm_disagg.sh" 2>/dev/null \
    | awk '/^===DRYRUN/{f=1;next} /^===END===/{f=0} f' | tr ' ' '\n'
}
for _m in MiniMax-M3.1-Flash-NVFP4-gfx950 MiniMax-M3-NVFP4-gfx950; do
  for _r in 0 1; do
    _l=prefill; [[ $_r == 1 ]] && _l=decode
    K="$(_argv_mm "$_m" "$_r")"
    _eq "$(grep -A1 -x -- '--tensor-parallel-size' <<<"$K" | tail -1)" 4 "$_m $_l: TP4"
    _count "$K" "--tensor-parallel-size" 1 "$_m $_l: exactly one --tensor-parallel-size"
    _eq "$(grep -A1 -x -- '--quantization-config.moe.activation' <<<"$K" | tail -1)" null "$_m $_l: W4A16 NVFP4 experts (moe.activation null)"
    _count "$K" "--quantization-config" 1 "$_m $_l: no other --quantization-config (no online re-quantization)"
    _eq "$(grep -A1 -x -- '--block-size' <<<"$K" | tail -1)" 128 "$_m $_l: block size 128"
    if [[ $_m == MiniMax-M3-NVFP4-gfx950 ]]; then
      _eq "$(grep -A1 -x -- '--kv-cache-dtype' <<<"$K" | tail -1)" fp8 "$_m $_l: fp8 KV cache (TRITON_ATTN)"
    else
      _eq "$(grep -A1 -x -- '--kv-cache-dtype' <<<"$K" | tail -1)" nvfp4 "$_m $_l: NVFP4 KV cache"
      _has "$K" '--attention-config' "$_m $_l: NVFP4 indexer cache"
    fi
    if [[ $_r == 0 ]]; then
      _eq "$(grep -A1 -x -- '--max-num-batched-tokens' <<<"$K" | tail -1)" 16384 "$_m $_l: 16384-token prefill chunks (SP prefill)"
    fi
    _has "$K" '--disable-hybrid-kv-cache-manager' "$_m $_l: hybrid KV cache manager off"
    _eq "$(grep -A1 -x -- '--reasoning-parser' <<<"$K" | tail -1)" minimax_m3 "$_m $_l: minimax_m3 reasoning parser"
    if [[ $_m == MiniMax-M3-NVFP4-gfx950 ]]; then
      _eq "$(grep -A1 -x -- '--attention-backend' <<<"$K" | tail -1)" TRITON_ATTN "$_m $_l: Triton attention"
    fi
  done
done

# The slurm probes <root>/$MODEL_WEIGHTS_NAME (default MODEL_NAME). Run its real probe block
# with srun stubbed to "find" only the directory FOUND on every node.
echo ""
echo "=== slurm MODEL_PATH probe: MODEL_WEIGHTS_NAME (default MODEL_NAME) ==="
_PROBE_SH="$(mktemp)"; trap 'rm -f "$_PROBE_SH"' EXIT
cat > "$_PROBE_SH" <<'SH'
scontrol() { printf 'n1\nn2\n'; }
srun() { [[ "$*" == *"[ -d '${FOUND}' ]"* ]]; }
SH
awk '/^MODEL_WEIGHTS_NAME=/{f=1} f; /^echo "Final MODEL_PATH/{exit}' "$SLURM" >> "$_PROBE_SH"
echo 'echo "RESOLVED=$MODEL_PATH"' >> "$_PROBE_SH"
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
_eq "$_CARDS_WN" "[('GLM-5.3-Flash-FP8-gfx942', 'GLM-5.3-Flash-FP8'), ('GLM-5.3-Flash-MXFP4-gfx942', 'GLM-5.3-Flash-MXFP4'), ('Kimi-K3.1-Pro-gfx942', 'Kimi-K3.1-Pro'), ('Kimi-K3.1-Pro-gfx942-dspark', 'Kimi-K3.1-Pro'), ('MiniMax-M3-NVFP4-gfx950', 'MiniMax-M3-NVFP4'), ('MiniMax-M3.1-Flash-NVFP4-gfx950', 'MiniMax-M3.1-Flash')]" "models.json: only the GLM-5.3, Kimi-K3.1 and MiniMax NVFP4 cards set MODEL_WEIGHTS_NAME"
_CARDS_MISS="$(python3 - "$DIR/models.json" <<'PY'
import json, sys
print(len([c for c in json.load(open(sys.argv[1]))
           if c["env_vars"]["MODEL_NAME"] in ("GLM-5.3-Flash-FP8-gfx942", "GLM-5.3-Flash-MXFP4-gfx942")
           and "MODEL_WEIGHTS_NAME" not in c["env_vars"]]))
PY
)"
_eq "$_CARDS_MISS" "0" "models.json: every GLM-5.3 gfx942 card sets MODEL_WEIGHTS_NAME"
_CARDS_MISS="$(python3 - "$DIR/models.json" <<'PY'
import json, sys
print(len([c for c in json.load(open(sys.argv[1]))
           if c["env_vars"]["MODEL_NAME"].startswith("Kimi-K3.1-Pro-gfx942") and "MODEL_WEIGHTS_NAME" not in c["env_vars"]]))
PY
)"
_eq "$_CARDS_MISS" "0" "models.json: every Kimi-K3.1 card sets MODEL_WEIGHTS_NAME"

# GLM-5.3-Flash-MXFP4: same argv as the FP8 card; the MXFP4 switches come from models.yaml env:, and
# VLLM_ROCM_MXFP4_MOE_FP8BLOCK reaches the prefill leg only (PREFILL_EXTRA_ENV, exported per leg).
echo ""
echo "=== GLM-5.3-Flash-MXFP4 (gfx942): per-leg env, argv identical to the FP8 card ==="
_out_role() { # model role(0=prefill,1=decode) -> full dry-run output
  env -i PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" DRY_RUN=1 NODE_RANK="$2" xP=1 yD=1 \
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
echo "=== moriio + wideEP 2P2D (multi-node): peer hosts in kv_connector_extra_config ==="
P0="$(_argv_node moriio 1 mori DeepSeek-V3 /m/DSV3 2 2 0)"
P1="$(_argv_node moriio 1 mori DeepSeek-V3 /m/DSV3 2 2 1)"
D2="$(_argv_node moriio 1 mori DeepSeek-V3 /m/DSV3 2 2 2)"
B1="$(_argv moriio 1 mori DeepSeek-V3 /m/DSV3)"
_has    "$P0" '"remote_hosts":["10.0.0.3","10.0.0.4"]' "prefill master: remote_hosts = decode nodes"
_has    "$P0" '"remote_dp_size_local":8' "prefill master: remote_dp_size_local = GPUs per node"
_has    "$P1" "--headless" "prefill child: headless"
_has    "$P1" '"proxy_ip":""' "prefill child: does not register with the router"
_has    "$P1" '"remote_hosts":["10.0.0.3","10.0.0.4"]' "prefill child: remote_hosts = decode nodes"
_has    "$D2" '"remote_hosts":["10.0.0.1","10.0.0.2"]' "decode master: remote_hosts = prefill nodes"
_hasnot "$B1" "remote_hosts" "1P1D wideEP: no remote_hosts"
_has "$(cat "$SLURM")" '${MORI_PROXY_PING_PORT:+-e MORI_PROXY_PING_PORT=' "slurm forwards MORI_PROXY_PING_PORT"

echo ""
echo "=== wideEP master gets --enable-scale-out when asked (cache_aware token keys); child and ENABLE_SCALE_OUT=0 do not ==="
_argv_so() { # node_rank enable_scale_out
  env -i PATH="$PATH" HOME="$HOME" NIXL_COOKBOOK_PATH="$DIR" ENABLE_SCALE_OUT="$2" \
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
_has "$(cat "$SLURM")" '${ROUTER_PREFILL_POLICY:+-e ROUTER_PREFILL_POLICY=' "slurm forwards ROUTER_PREFILL_POLICY"

echo ""
echo "======================================================"
echo "  argv_assert: ${pass} passed, ${fail} failed"
echo "======================================================"
[[ "$fail" == "0" ]]
