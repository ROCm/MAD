#!/bin/bash
# =============================================================================
# benchmark_long_context.sh - long-context / steady-state serving benchmark
# (per-shape warmup).
# =============================================================================
# Difference vs benchmark_xPyD.sh (the general harness):
#   - PER-SHAPE warmup: each (ISL/OSL, concurrency) cell runs --num-warmups warmup
#     requests of the SAME shape first (discarded), so the measured result is
#     steady-state and not contaminated by first-hit JIT/cudagraph/kernel-autotune
#     or connector-handshake costs. (The general harness does one tiny isl=32
#     warmup at the start, which does not prime the large-context paths.)
#   - c=1 FIRST: concurrency=1 is the primary latency metric, so it is
#     measured first (and cleanly warmed) before higher concurrencies.
#   - Metrics surfaced: total throughput/GPU, TTFT, ITL/TPOT.
#
# Env (same names as benchmark_xPyD.sh, plus WARMUPS):
#   BENCHMARK_CON            concurrency list           (default "1 4 8")
#   BENCHMARK_COMBINATIONS   ISL/OSL list               (default "1024/1024")
#   WARMUPS                  --num-warmups per cell      (default 2)
#   NUM_PROMPTS_FACTOR       measured prompts = factor*con (default BENCHMARK_PROMPTS_PER_CON,
#                            else 4), at least BENCHMARK_MIN_PROMPTS (default 16)
#   STEP_TIMEOUT             base timeout (s), scaled by tokens (default 2400)
# =============================================================================
# This script's own directory: where parse_to_csv.py (and ../common) live. The
# disagg launcher mounts it as NIXL_COOKBOOK_PATH, but the colocated launcher
# (vllm_multinode) runs it from the same directory without setting that, and
# "$NIXL_COOKBOOK_PATH/parse_to_csv.py" became "/parse_to_csv.py": a sweep whose
# every cell succeeded published no perf.csv.
_BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

timestamp=$(date "+%Y%m%d_%H%M%S")
BENCHMARK_PORT="${BENCHMARK_PORT:-2584}"
GPUS_TOTAL="${GPUS_TOTAL:-$(( (${xP:-1} > ${yD:-1} ? ${xP:-1} : ${yD:-1}) * ${GPUS_PER_NODE:?GPUS_PER_NODE must be set: set by the launcher from the run platform (compat/hardware.yaml platforms)} ))}"
LOG="/run_logs/${SLURM_JOB_ID}/benchmark_long_context_${SLURM_JOB_ID}_${timestamp}_xP${xP}_yD${yD}_${MODEL_NAME}"

CON="${BENCHMARK_CON:-1 4 8}"
IFS=' ' read -ra COMBINATIONS <<< "${BENCHMARK_COMBINATIONS:-1024/1024}"
WARMUPS="${WARMUPS:-2}"
# The sweep's prompt knobs apply here too, so one setting sizes every cell of a run;
# NUM_PROMPTS_FACTOR, this harness's own name, still wins. Defaults unchanged (4, 16).
NUM_PROMPTS_FACTOR="${NUM_PROMPTS_FACTOR:-${BENCHMARK_PROMPTS_PER_CON:-4}}"
MIN_PROMPTS="${BENCHMARK_MIN_PROMPTS:-16}"

echo "==== Long-context benchmark (per-shape warmup=${WARMUPS}, EP GPUs=${GPUS_TOTAL}) ${LOG} ====" \
    | tee -a "${LOG}_CONCURRENCY.log" >/dev/null
echo "Port ${BENCHMARK_PORT}  combos='${BENCHMARK_COMBINATIONS}'  con='${CON}'" \
    | tee -a "${LOG}_CONCURRENCY.log" >/dev/null

sleep 10

for combo in "${COMBINATIONS[@]}"; do
    IFS="/" read -r isl osl <<< "$combo"
    # Concurrency order follows BENCHMARK_CON as given; the default "1 4 8" lists
    # c=1 first so the primary latency metric is measured first (and cleanly warmed).
    # Measured prompts per cell = NUM_PROMPTS_FACTOR * con, at least MIN_PROMPTS
    # (defaults 4 and 16; benchmark_xPyD.sh defaults to con*2).
    for con in $CON; do
        n_prompts=$(( con * NUM_PROMPTS_FACTOR ))
        [ "$n_prompts" -lt "$MIN_PROMPTS" ] && n_prompts=$MIN_PROMPTS
        _base_timeout="${STEP_TIMEOUT:-2400}"
        _total_tok=$(( isl + osl ))
        _scaled_timeout=$(( _base_timeout * _total_tok / 2048 ))
        [ "$_scaled_timeout" -lt "$_base_timeout" ] && _scaled_timeout=$_base_timeout

        echo "[RUNNING] prompts ${n_prompts} isl ${isl} osl ${osl} con ${con} (warmups=${WARMUPS}, timeout ${_scaled_timeout}s)" \
            | tee -a "${LOG}_CONCURRENCY.log" >/dev/null
        timeout "$_scaled_timeout" vllm bench serve \
            --model "$MODEL_PATH" \
            --served-model-name "${SERVED_MODEL_NAME:-$MODEL_PATH}" \
            --backend vllm \
            --host 127.0.0.1 \
            --port "$BENCHMARK_PORT" \
            --dataset-name random \
            --random-input-len "$isl" \
            --random-output-len "$osl" \
            --random-prefix-len 0 \
            --num-prompts "$n_prompts" \
            --num-warmups "$WARMUPS" \
            --request-rate inf \
            --ignore-eos \
            --max-concurrency "$con" \
            2>&1 | tee -a "${LOG}_CONCURRENCY.log" >/dev/null
        rc=${PIPESTATUS[0]}
        if [ "$rc" -eq 124 ]; then
            echo "[STALL] isl=$isl osl=$osl con=$con timed out after ${_scaled_timeout}s" \
                | tee -a "${LOG}_CONCURRENCY.log" "${LOG}_STALLS.log" >/dev/null
        fi
        sleep 10
    done
done
echo "==== Long-context benchmark complete ====" | tee -a "${LOG}_CONCURRENCY.log" >/dev/null

# Publish the results as the sweep does. This harness wrote only its log, so a long_context
# run always ended "no perf CSV" in run_xPyD_models.slurm and failed, however it went. The
# parser reads this harness's "[RUNNING] isl=... con=..." cells; a cell that stalled or
# printed no result is a FAILURE row.
python3 "$_BENCH_DIR/parse_to_csv.py" "${LOG}_CONCURRENCY.log" -o "${LOG}_CONCURRENCY.csv" \
    --perf-csv "/run_logs/${SLURM_JOB_ID}/perf.csv" \
    --model-name "${MODEL_NAME}" \
    --kv-logs /run_logs/${SLURM_JOB_ID}/decode_NODE*.log \
    2>&1 | tee -a "${LOG}_CONCURRENCY.log" >/dev/null
