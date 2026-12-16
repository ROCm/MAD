cd /home/ysha/Public/MAD
M=.claude/skills/mad-common/mad-run.sh
T=pyt_vllm_qwen4-35b-a3b_fp8
run() { id=$1; ctx=$2; bash $M start $id -- madengine run --tags $T --live-output -o perf_$id.csv --additional-context "$ctx"; while ! bash $M wait $id | grep -q -E 'succeeded|failed'; do :; done; }
run q4g-base-r2 '{"docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub","HF_HUB_OFFLINE":"1"},"docker_gpus":"0"}'
run q4g-aiter-r1 '{"docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub","HF_HUB_OFFLINE":"1","VLLM_ROCM_USE_AITER":"1"},"docker_gpus":"0"}'
run q4g-base-r3 '{"docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub","HF_HUB_OFFLINE":"1"},"docker_gpus":"0"}'
run q4g-aiter-r2 '{"docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub","HF_HUB_OFFLINE":"1","VLLM_ROCM_USE_AITER":"1"},"docker_gpus":"0"}'
echo ALLDONE
