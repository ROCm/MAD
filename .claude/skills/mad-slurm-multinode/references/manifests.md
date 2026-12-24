# Manifest anatomy and per-run adaptation

Keywords: run_manifest json, built_images local_image, docker_env_vars,
deployment_config slurm partition account qos reservation nodelist exclude,
distributed nnodes nproc_per_node launcher torchrun, multiple_results,
docker_mounts, ${VAR} expansion, MAD_SECRETS_HFTOKEN

A run manifest is a build+run description madengine executes with
`madengine run --manifest-file <file>`. The templates in `assets/manifests/`
are sanitized — fill them per run and write the result into `<WORKDIR>/rundir/`.
A filled, cluster-private manifest stays in the rundir, not back in the skill.

## Top-level keys

- `built_images` — the image(s) to run. `docker_image` is the local tag.
  `local_image: true` means the image is treated as locally provided: at run
  time madengine ensures it per node (load from `MAD_DOCKER_BUILDS` tar, else
  build from `dockerfile`, else `docker pull`) — see launch-and-results.md
  ("Where the image comes from"). `dockerfile` is the path used for that build.
- `built_models` — model/run metadata: `scripts` (run.sh path, resolved under
  `MODEL_DIR`), `args` (`--model_repo ...`), `multiple_results` (the per-model
  perf CSV name to look for), `additional_docker_run_options` (privileged,
  shm-size, device mounts, ulimits).
- `context` — `docker_env_vars` (env inside the container),
  `docker_mounts` (bind mounts, keyed `{container_path: host_path}`; madengine
  renders each entry as `-v <host_path>:<container_path>`), `docker_build_arg`,
  `docker_gpus`.
- `deployment_config` — `slurm` block, `distributed` block, `env_vars`
  (env on the SLURM job / host side).

## Verify assets resolve under MODEL_DIR

The `built_images.*.dockerfile` and `built_models.*.scripts` (the `run.sh`)
paths are relative to `$MODEL_DIR` — the cloned `MAD` checkout. After
cloning or switching its branch, both resolve there
(`[ -f "$MODEL_DIR/<dockerfile>" ] && [ -f "$MODEL_DIR/<scripts>" ]`). A missing
path stops the run with a report (a wrong branch, uninitialized submodules, or a
different layout) rather than a silent search; the next step is to ask the user
for the correct branch.

## Secrets (HF token)

The HF token comes from `mad.env`, not the manifest. `mad.env` exports
`MAD_SECRETS_HFTOKEN=$(cat ~/.huggingface/token)`, and madengine forwards every
`MAD_SECRETS_*` from the sourced host env into the container's env
(`core/context.py` reads `MAD_SECRETS*` from `os.environ`; host-env values take
priority over manifest entries). A manifest that also sets
`"MAD_SECRETS_HFTOKEN": "${MAD_SECRETS_HFTOKEN}"` triggers an HF 401: madengine
renders that entry single-quoted in `docker run`, so the container receives the
literal string instead of the token. The templates carry no token key, and
keeping it that way is the fix.

## Fill checklist (every run)

Cluster-private — request from the user, keep out of the skill:
- `deployment_config.slurm.partition`
- `deployment_config.slurm.account` (omit the key if the cluster has no accounts)
- `deployment_config.slurm.qos`
- `deployment_config.slurm.reservation` (AINIC reserved campaigns) — **NOTE**: madengine
  2.0.0.post53 silently drops this field from the generated sbatch script. After submit, fix
  with `scontrol update jobid=<JID> Reservation=<name>`. Alternatively, `export
  SBATCH_RESERVATION=<name>` in the shell before `madengine run`.
- `deployment_config.slurm.nodelist` and/or `exclude` (specific node names)

Cluster-shape — confirm on the node (see cluster-types.md):
- `NCCL_IB_HCA` (in BOTH env blocks) — the mlx5/rdma device list
- `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` / `slurm.network_interface` — the
  same iface value in all three places (`context.docker_env_vars`, `slurm`, and
  `deployment_config.env_vars`); a mismatch splits control-plane routing.
- `NCCL_IB_GID_INDEX`
- `RDMAV_DRIVERS` / `IBV_DRIVERS` (+ `RCCL_AINIC_ROCE=1` on AINIC, delete on CX7)
- `MAD_SYSTEM_GPU_ARCHITECTURE` / `BUILD_GPU_TARGETS`

Run-shape — the user's run choice:
- `slurm.nodes` equals `distributed.nnodes` equals the cardinality of
  `nodelist` (if used). A mismatch -> sbatch/torchrun disagree on world size.
- `slurm.time` walltime, `gpus_per_node`, `nproc_per_node`.
- `docker_image` tag (the RCCL/build tag you intend to test).

Paths — from `mad.env` via `${VAR}` expansion where possible
(`${HF_HOME}`, `${MAD_DATAHOME}`, ...), explicit `<FILL_...>` otherwise.
madengine expands `${VAR}` from the sourced host env, so keep mad.env and the
manifest consistent. Any workload-specific data paths are explicit
`<FILL_DATA_ROOT>/...` in the workload manifest itself, not exported
from mad.env (which stays cluster/cache-only).

## Placeholder convention in templates

JSON has no comments, so placeholders carry inline guidance:
- `"<FILL_... see references/cluster-types.md>"` — a transport/cluster value;
  replace the whole string with the archetype value from the matrix in
  [cluster-types.md](cluster-types.md). The templates are cluster-agnostic, so
  the per-archetype values live only in that matrix, not inline in the manifest.
- `"RCCL_AINIC_ROCE": "<FILL_RCCL_AINIC_ROCE ...>"` — set per archetype
  (AINIC: `"1"`); delete the key entirely on an archetype that does not need it.
- `${VAR}` — leave as-is; madengine expands from the sourced env.

Re-validate after editing with the static checker (GPU-free, includes JSON
validity plus the fill checklist above):
`bash "$SKILL_DIR/scripts/validate_manifest.sh" <manifest>.json` (source
`mad.env` first so it can also resolve the dockerfile/run.sh under `$MODEL_DIR`).

## docker_mounts direction

`docker_mounts` is keyed `{container_path: host_path}` and madengine renders
each entry as `-v <host_path>:<container_path>` (`execution/container_runner.py`
emits `-v {value}:{key}`; `orchestration/run_orchestrator.py` reads the dict as
`{container_path: host_path}`). The key is the path inside the container; the
value is the path on the host. Swapping the two sides points Docker at a
non-existent host path, which Docker then creates as an empty directory, and the
workload fails with a missing-path error (for example a `MODEL_PATH is missing`
error). When a host data path and its container mount point
differ, the host path belongs on the value side.

## Per-workload notes

- **Primus Megatron, shared shape.** Every Primus Megatron template is one
  `primus_train` model, `primus_train/megatron_<GPU>_<config>`: one Primus config
  and one precision per model, discovered by `scripts/primus_train/get_models_json.py`
  from the `scripts/Primus` submodule. The templates ship `<GPU>` = `MI355X`; on
  another GPU replace it in three places — `name`/`model`, `args`
  (`--config_path examples/megatron/configs/<GPU>/...`) and
  `deployment_config.distributed.primus.config_path` — and keep the two paths
  identical (madengine exports the latter as `PRIMUS_CONFIG_PATH`, which `run.sh`
  prefers over `--config_path`; without it the run looks for `exp_pretrain.yaml`).
  For another precision pick the matching config (`llama3.1_8B-FP8-pretrain`,
  `-MXFP8-`, `-MXFP4-`, ...). `scripts` = `scripts/primus_train/run.sh`,
  `launcher: primus` (no torchrun wrap: `primus-cli direct` runs torchrun inside
  the container), image = the `rccl_overlay` Dockerfile on `rocm/primus:v26.10`
  with the submodule's Primus baked in, `dockercontext` = `.`.
  `multiple_results` = `primus_perf_output.csv`, one row per metric
  (`tokens_per_second`, `tflops`, `model_flops_utilization`) with `mode`,
  `precision`, `batch_size`, `global_batch_size`, `seq_len`, `device`,
  `num_gpus`. Deployment knobs: `PRIMUS_TRAIN_ITERS`, `PRIMUS_DISABLE_PROFILE=1`,
  `PRIMUS_EXTRA_ARGS` (any Primus CLI arguments, applied last, after `PRIMUS_CLI_EXTRA`), `RCCL_LOG_DIR`
  (one RCCL log per rank). Per-model arguments a config needs to run as
  benchmarked (Kimi recompute, GPT-OSS memory fallback, Scout tokenizer, proxy
  shapes) come from `scripts/primus_train/model_overrides.py`; the run log prints
  them as `[primus_train] model overrides: ...`. SLURM runs need a madengine with
  the slash-in-model-name fix (develop `2b0a7ff`), because the model name now
  contains `primus_train/`.
- **Primus Llama-3.1-8B / 70B** (`..._llama3.1_{8B,70B}-BF16-pretrain`). 70B is
  heavier — give it more walltime / more nodes. The old 70B FP8 proxy (40 layers,
  gfx942 only) is `megatron_MI300X_llama3.1_70B-FP8-pretrain-proxy`.
- **Primus GPT-OSS-120B** (`..._gpt_oss_120B-BF16-pretrain`). Verified working at
  2 nodes (TP1 x PP2 x VP2 x EP8 = 16 GPU parallelism) with `timeout: 14400`
  (4h) — the CLI default (7200s/2h) times out on this model; keep the explicit
  14400. At 16 GPUs or on gfx942, `model_overrides.py` drops MBS to 2 (BF16) / 1
  (FP8) and recomputes 9 layers: at 16 GPUs DP is 8 and the distributed optimizer
  no longer fits. MI300X/MI325X models reuse the MI355X config.
- **Primus Kimi-K2-Thinking** (`..._kimi_k2_thinking-BF16-pretrain`): 1T-total /
  27B-active MLA + MoE (61 layers, 384 experts), BF16 only, EP=192 across
  24 nodes, TP=1, MBS=1, full recompute, seq 4096. It does not fit in less.
  Validated end-to-end: all 50 iterations, `torchrun` exit 0, ~236 tok/s/GPU. **Mock data, 50 iterations, no checkpoint** — a throughput
  benchmark, not a training run (see [gotchas.md](gotchas.md#primus_megatron-training)).
  Its YAMLs are injected by the `rccl_overlay` Dockerfile from
  `docker/kimi_k2_configs/`, so it exists only on that image. Keep the
  `log_error_patterns` override (torchrun prints a `Traceback` at worker cleanup
  that would otherwise be scored as a failure). For a fast 3-layer CI/sanity pass
  use the `...-pretrain-proxy` model instead (see
  [gotchas.md](gotchas.md#primus_megatron-training)).
  Reference: 2 nodes / 16 GPU MI355X, BF16, MBS=1 -> ~6487 tok/s/GPU,
  ~96.5 TFLOP/s/GPU (run-to-run spread < 0.02%).
  Known open issue: no `tokens/s/GPU` line reaches the log for this model.
  `extract_primus_perf.py` then derives tok/s/GPU from the iteration time and
  global batch size, so the CSV is no longer empty, but cross-check it against
  the iteration timestamps. The cause is **not** the logging cadence:
  Primus already defaults to `log_interval: 1` / `log_throughput: true`
  (`primus/configs/modules/megatron/pre_trainer.yaml`), the shipped Kimi
  experiment YAML only restates that default, and the 24-node run above was
  measured with it in place and still printed no throughput. Root cause is
  still open — do not "fix" it by touching `log_interval`.
- **Primus Llama-4-Scout-17B-16E** (`..._llama4_17B16E-BF16-pretrain`). MoE,
  BF16 only, seq 4096, MBS=1; the shipped config runs EP=8 intra-node with
  TP=1/PP=1, so scaleout is pure data parallelism and the global batch is
  renormalised to one micro-batch per rank. `model_overrides.py` sets the
  non-gated `unsloth/Llama-4-Scout-17B-16E` tokenizer mirror and the `alltoall`
  dispatcher. Both used to be env knobs; set them through `PRIMUS_EXTRA_ARGS`
  now:
  - `--moe_token_dispatcher_type allgather --moe_shared_expert_overlap false`
    routes the MoE dispatch around a RCCL build that hangs in `ALLTOALL_BASE`
    (shared-expert overlap is alltoall-only).
  - `--tokenizer_model meta-llama/Llama-4-Scout-17B-16E` once the account has the
    Llama-4 license grant.
  Reference point: 2 nodes / 16 GPU gfx950, BF16, `alltoall` → ~2734 tok/s/GPU,
  ~275 TFLOP/s/GPU on `rocm/primus:v26.3` with RCCL develop `f1be5f14` (the
  earlier `c67fbe4956` hung in the MoE all-to-all). Reproduced on the old
  template: 2749.5 tok/s/GPU, 276.8 TFLOP/s/GPU, 48/48 parsed iterations, 0 RCCL
  errors. On `v26.5` the run printed no throughput at all (see
  [gotchas.md](gotchas.md#primus_megatron-training)); `v26.10` is not re-measured
  yet.
- **sglang_disagg** (`sglang-disagg-deepseek-r1-overlay`): disaggregated
  prefill/decode serving of DeepSeek-R1 on SGLang.
  `launcher: sglang-disagg`, `scripts/sglang_disagg/run.sh` entrypoint,
  `nproc_per_node: 8`, typically 4 nodes (e.g. xP=2 prefill, yD=2 decode; the
  proxy/load-balancer rides rank 0). Extra knobs: `xP`, `yD`, `RUN_MORI` (MoE
  expert-parallel all-to-all via MoRI — keep `1` for multi-node), `DP_MODE`,
  `KV_TRANSFER_BACKEND` (`nixl` or `mooncake`), `GPUS_PER_NODE`, the `MORI_*`
  transport vars (mirror the `NCCL_IB_*` data-plane values), and the benchmark
  sweep (`BENCHMARK_COMBINATIONS`, `BENCHMARK_CONCURRENCY_LEVELS`,
  `BENCHMARK_FAIL_FAST`). `run.sh` self-discovers the rank-ordered node IP list
  in-container (SLURM nodelist, else a rank-0 TCP rendezvous on the forwarded
  `MASTER_ADDR`), so do NOT set `IPADDRS` / `--ipaddrs`: madengine does not
  forward `SGLANG_NODE_IPS`, and a stale hand-filled list breaks role addressing
  (tune `IP_SYNC_TIMEOUT`, default 1800s, for image-load skew instead). The image
  is a single full-overlay build
  (`docker/sglang_disagg_inference_full_overlay.ubuntu.amd.Dockerfile`): base
  SGLang + RCCL + MoRI + NIXL/Mooncake KV-transfer + Mooncake pip in one
  Dockerfile (no base-image chaining). That build bakes in rdma-core
  `RDMA_CORE_VERSION` (default `63.0`), which is what makes queue-pair creation
  work on Broadcom Thor2 `bnxt_re` and removes the need for host `libibverbs`
  bind-mounts; pass an empty `--build-arg RDMA_CORE_VERSION=` to keep the base
  image's instead. The full overlay
  re-adds the `rocm_smi` `DT_NEEDED`
  (`patchelf --add-needed librocm_smi64.so.<N>`) so a newer RCCL on the rocm720
  base does not break `import torch` (see [gotchas.md](gotchas.md#sglang_disagg)).
  Perf lands in `perf_sglang-disagg-DeepSeek-R1.csv`, collected on rank 0 only.
- **sglang_disagg GPT-OSS-120B** (`sglang-disagg-gpt-oss-120b-overlay`): same
  disaggregated prefill/decode shape as DeepSeek-R1, but TP-only
  (`RUN_MORI=0`, `DP_MODE=0` — this model's MoE fits on a single 8-GPU TP=8
  replica per prefill/decode node, no cross-node EP needed), `mooncake`
  KV-transfer. Verified working at 4 nodes (xP=2, yD=2) on gfx942 (MI300X)
  with `base_docker: lmsysorg/sglang:v0.5.14-rocm720-mi30x`. This exact
  combo (GPT-OSS native mxfp4 checkpoint + gfx942) needs **all three** of:
  1. the Dockerfile's `mxfp_supported()` gfx942 patch (already baked into
     `docker/sglang_disagg_inference_full_overlay.ubuntu.amd.Dockerfile`,
     no manifest action needed — just rebuild the image against it);
  2. `--moe-runner-backend triton` (already baked into
     `scripts/sglang_disagg/models.yaml`'s `GPT-OSS-120B.base_flags`, no
     manifest action needed);
  3. `"SGLANG_USE_AITER": "0"` in **both** `context.docker_env_vars` and
     `deployment_config.env_vars` (set in the template) — sglang's
     `Mxfp4MoEMethod.apply()` ignores the CLI `--moe-runner-backend` and
     always builds an aiter-specific quant-info object when
     `SGLANG_USE_AITER` is truthy, crashing the triton runner with
     `AttributeError: 'AiterMoeQuantInfo' object has no attribute
     'use_mxfp8'`. This does not disable `--attention-backend aiter`
     (attention backend selection is CLI-driven, independent of this env
     var).
  `multiple_results` = `perf_sglang-disagg-GPT-OSS-120B.csv`.
- **sglang_disagg Kimi-K2-Instruct** (`sglang-disagg-kimi-k2-instruct-overlay`):
  1T MLA + MoE, native FP8. Use
  `assets/manifests/sglang_disagg_kimi-k2-instruct.template.json`. Same 4-node xP=2/yD=2,
  `RUN_MORI=1`, `DP_MODE=1` (Kimi-K2-Instruct is on the
  `MORI_DP_MODE1_ALLOWED_MODELS` allowlist), TP=EP=DP=16 per server. The FP8 MoE
  runner has the DeepEP-style pre-permute registered, so it gets the full MoRI
  expert all-to-all plus CUDA graphs. Kimi-specific bits are already in the
  scripts: `--tool-call-parser kimi_k2` and `--dist-timeout 3600` in
  `models.yaml`, and `SGLANG_ROCM_FUSED_DECODE_MLA=0` forced by the launcher for
  any `*Kimi-K2*` model — matching upstream, which defaults the flag off and sets
  it to `0` in its own Kimi-K2 ROCm CI recipes. (The launcher forces it rather
  than only setting it when unset: the `rocm/sgl-dev` bases bake
  `SGLANG_ROCM_FUSED_DECODE_MLA=1` into the image `Config.Env`, so an unset-test
  never fires there. `SGLANG_KEEP_FUSED_DECODE_MLA=1` is the deliberate opt-in.)

  Also launcher-side: `ROUTER_READY_TIMEOUT_SECONDS` defaults to `10800` for
  `*Kimi-K2*` instead of the usual `4000`. Time-to-first-ready scales with
  checkpoint size, and at ~1 TB the weight load alone measured 15m15s on an idle
  NFS and 24m48s on a busy one — the slow case overran the 4000s default at
  4003s and `run.sh` tore down servers that were still initialising.

  Validated at 4 nodes / 32 GPUs on gfx942 (MI300X) + Mellanox CX7: 8/8 benchmark
  points, perf CSV 56/56 `SUCCESS`, 0 `no transport available for peer`. Budget
  for the weights: a ~1T-parameter checkpoint (959 GB on disk as staged from
  `moonshotai/Kimi-K2-Instruct-0905`; ~1.1 TB for the full repo).
  `multiple_results` = `perf_sglang-disagg-Kimi-K2-Instruct.csv`.

  **Not yet working on gfx950 (MI355X) / Broadcom Thor2 bnxt_re.** Attempted
  end to end at 4 nodes with real staged weights: the build succeeds, weight
  loading completes on both prefill servers (`Multi-thread loading shards:
  100% Completed`), and DP=16/EP=16/TP=16 distributed init proceeds — but the
  process then aborts with `Fatal Python error: Aborted` /
  `mori/src/application/context/context.cpp:332:
  Context::DefaultPolicyResolve: Assertion 'false && "no transport available
  for peer"' failed`. This is MoRI's own cross-node expert-parallel
  all-to-all failing to resolve an RDMA transport between peers — a
  different code path from Llama-4-Scout's `mori` usage above, which is
  TP-only and never exercises MoRI's EP a2a. Same `IB_DEVICES` /
  `MORI_RDMA_DEVICES` / GID index that work for Scout's KV-transfer-only
  `mori` path do not get MoRI's EP a2a talking on this fabric. Not resolved
  here — needs MoRI-level RDMA topology debugging on Broadcom Thor2, which
  is beyond what a manifest config change can fix.
- **sglang_disagg Llama-4-Scout-17B-16E-Instruct**
  (`sglang-disagg-llama-4-scout-overlay`): 17Bx16E MoE, bf16, same 4-node
  xP=2/yD=2 shape. TP-only (`DP_MODE=0`) with `RUN_MORI=1` and `mori`
  KV-transfer. The three flags that matter are already in
  `scripts/sglang_disagg/models.yaml`, no manifest action needed:
  `--attention-backend triton` and `--moe-runner-backend triton` (the AITER MoE
  kernels segfault during Llama-4 warmup on gfx950 and are unnecessary on
  gfx942), and `--disable-custom-all-reduce` (the custom all-reduce kernel
  SIGSEGVs in the warmup embedding all-reduce; plain RCCL all-reduce is used
  instead). Verified at 4 nodes on gfx942 (MI300X) / Mellanox CX7, and
  independently reproduced end-to-end at 4 nodes on gfx950 (MI355X) / Broadcom
  Thor2 bnxt_re with this exact arch-agnostic registration (no gfx950-specific
  kernel guards) — full 8-point benchmark sweep, all points returned real
  completions, e.g. ISL/OSL 1024/1024 @ concurrency 64: 9622 tok/s total, TTFT
  11497 ms. **Use `KV_TRANSFER_BACKEND=mori` (`RUN_MORI=1`), not `nixl`** — on
  this cluster `nixl` never hung with an error, it just never completed a
  request end-to-end (readiness probes retried indefinitely, no crash, no
  timeout); switching to `mori` with everything else unchanged fixed it
  immediately. This registration is arch-agnostic: gfx950 needs further kernel
  workarounds for some models, but none were needed to reach this result here.
  Weights default to the non-gated `unsloth/Llama-4-Scout-17B-16E-Instruct`
  mirror.
  `multiple_results` = `perf_sglang-disagg-Llama-4-Scout-17B-16E-Instruct.csv`.
- **MLPerf Training Llama-3.1-8B** (`pyt_mlperf_training_llama-3.1-8b`): the
  MLCommons `small_llm_pretraining/nemo` benchmark on the NeMo/Megatron/TE stack.
  `launcher: torchrun`, `scripts/pyt_mlperf_training/run.sh`, `nproc_per_node: 8`,
  `multiple_results` = `perf_pyt_mlperf_training_llama-3.1-8b.csv`. Two templates:
  `mlperf_training_llama-3.1-8b.template.json` (2 nodes, 100 steps, the perf run)
  and `..._smoke.template.json` (1 node, 8 steps — run this first, it proves the
  image and the data mounts in ~10 minutes instead of failing a 2-node
  allocation; being single-node it carries no RDMA transport vars, so scaling it
  past one node means adding them back — see below). Knobs beyond the transport
  vars:
  `MLPERF_EXECUTION_MODE=torchrun_in_alloc` (keep it — see
  [gotchas.md](gotchas.md#pyt_mlperf_training-mlperf-llama-31)),
  `MLPERF_TRAINING_REF` (the pinned `mlcommons/training` commit `run.sh` checks
  out in-container), `MLPERF_GBS`/`MLPERF_MBS`/`MLPERF_MAX_STEPS`/
  `MLPERF_WARMUP_STEPS`, and `MLPERF_PEAK_BF16_TFLOPS` (per-GPU dense BF16 peak;
  without it `mfu_pct` is computed against an MI325X peak). Four data mounts are
  required — `/preproc_data`, `/tokenizer`, `/continual`, `/npy_index` — all on
  shared FS, and `<FILL_DATA_ROOT>` must be traversable by squashed root (see
  gotchas). `base_docker` is deliberately a **py3.12** ROCm image: NeMo 2.7.3
  cannot be installed on py3.13. `skip_gpus_directive: true` in the template
  reflects the Broadcom-Thor2 cluster it was brought up on — drop the key on a
  cluster whose partitions advertise GPU GRES normally.
- **MLPerf Inference Llama-3.1-8B** (`pyt_mlperf_inference_llama-3.1-8b`): the
  MLCommons reference llama3.1-8b harness (loadgen + vLLM SUT) summarising
  CNN-DailyMail. `launcher: vllm`, `scripts/pyt_mlperf_inference/run.sh`,
  `multiple_results` = `perf_pyt_mlperf_inference_llama-3.1-8b.csv`. **Single
  node, and unlike every other workload here it needs no transport vars at all**
  — one container, one vLLM process, no inter-node traffic. Two templates:
  `mlperf_inference_llama-3.1-8b.template.json` (Offline, edge 5000 samples,
  TP=8, performance + accuracy, ~50 min) and `..._smoke.template.json`
  (200 samples, accuracy only, TP=1, ~6 min — run this first). Knobs:
  `MLPERF_INF_OFFLINE_TARGET_QPS` (**required for a VALID performance result**,
  see [gotchas.md](gotchas.md#pyt_mlperf_inference-mlperf-llama-31-inference)),
  `MLPERF_INF_TOTAL_SAMPLE_COUNT` + `MLPERF_INF_LG_MODEL_NAME` (keep the pair in
  step: `llama3_1-8b-edge` with 5000 vs `llama3_1-8b` with 13368, since the name
  selects the ROUGE targets), `MLPERF_INF_TENSOR_PARALLEL_SIZE`,
  `MLPERF_INF_RUN_PERFORMANCE` / `MLPERF_INF_RUN_ACCURACY`, `MLPERF_INF_SCENARIO`
  (leave `Offline`; Server is untested). Two mounts: `/model` (the HF checkpoint)
  and `/dataset`. `built_models.url` **must stay empty**, or madengine clones
  mlcommons/inference into the container and dies in `git submodule update`.

## Scaling a manifest (e.g. 2-node -> 4-node)

Change `slurm.nodes`, `distributed.nnodes`, and the `nodelist` cardinality
together. Everything else (env, mounts, image) stays the same. Real examples
exist at 2 and 4 nodes for primus and sglang_disagg.

Scaling a *single-node* template past one node is the one case that needs more
than the node count: the RDMA transport block is absent by design, so copy
`NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`, `NCCL_NET`, `NCCL_IB_DISABLE`,
`RDMAV_DRIVERS`, `IBV_DRIVERS` (and `RCCL_AINIC_ROCE` where the archetype needs
it) from the multi-node template of the same workload into **both** env blocks.
`validate_manifest.sh` only partly backs this up, so do not read a green run as
proof the transport is right. `NCCL_IB_HCA` is the one var it hard-fails on —
missing, placeholder, or present in a single env block — and it waives even that
only while every node-count source it can read (`slurm.nodes`,
`distributed.nnodes`, `nodelist` cardinality) says one node. For the rest it can
check symmetry between the two blocks and two outright contradictions
(`NCCL_IB_DISABLE=1` or `NCCL_NET=Socket` alongside an HCA list), because which
vars a given fabric needs is archetype-specific. Copying `NCCL_IB_HCA` alone
therefore validates with a WARN rather than a FAIL: confirm in the NCCL log that
the run actually used `NET/IB` (see [cluster-types.md](cluster-types.md)), since
a fallback to the socket transport still finishes and still reports a number.
