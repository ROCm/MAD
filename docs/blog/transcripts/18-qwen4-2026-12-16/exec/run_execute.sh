#!/bin/bash
# Qwen4 execute phase: two accuracy runs (base, AITER), then mad-tune-search and
# mad-optimize in execute mode. Each madengine run goes through mad-run.sh (GPU lock).
set -u
cd /home/ysha/Public/MAD
M=.claude/skills/mad-common/mad-run.sh
T=pyt_vllm_qwen4-35b-a3b_fp8
D=docs/blog/transcripts/18-qwen4-2026-12-16/exec
CTX_BASE='{"docker_gpus":"0","docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub"}}'
CTX_AITER='{"docker_gpus":"0","docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub","VLLM_ROCM_USE_AITER":"1"}}'

run() {  # run <id> <context>
  bash $M start "$1" -- madengine run --tags "$T:benchmark=accuracy" --live-output -o "perf_$1.csv" --additional-context "$2"
  until bash $M wait "$1" | grep -q '^MAD_RUN_STATUS=\(succeeded\|failed\)'; do sleep 5; done
  echo "$1 done $(date +%H:%M:%S)"
}

run q4acc-base "$CTX_BASE"
run q4acc-aiter "$CTX_AITER"

echo "e1 start $(date +%H:%M:%S)"
claude -p --output-format json --allowedTools=Workflow --permission-mode bypassPermissions \
  < "$D/e1-tune-search-execute.txt" > "$D/e1-tune-search-execute.json"
echo "e1 exit=$? $(date +%H:%M:%S)"

echo "e2 start $(date +%H:%M:%S)"
claude -p --output-format json --allowedTools=Workflow --permission-mode bypassPermissions \
  < "$D/e2-optimize-execute.txt" > "$D/e2-optimize-execute.json"
echo "e2 exit=$? $(date +%H:%M:%S)"
echo ALLDONE
