# Performance Validation of Primus on AMD Instinct Accelerators

## Primus

Primus is a unified training framework designed to enable efficient training of large-scale foundation models on AMD GPUs. It supports multiple backends including **Megatron**, **TorchTitan**, and **MaxText**, with full CLI support for container-based and bare-metal execution.

We recommend running directly within the Primus repository for best performance and full feature access. For setup instructions, CLI usage, and detailed documentation:

- **Primus Repo**: [github.com/AMD-AGI/Primus](https://github.com/AMD-AGI/Primus/blob/main/README.md)
- **Primus Documentation**: [rocm.docs.amd.com/projects/primus](https://rocm.docs.amd.com/projects/primus/en/latest)

The sections below explain how to run Primus training through the MAD/madengine workflow for automated benchmarking and CI integration.

---

## Training Flow Diagram

The following diagram illustrates the end-to-end flow of how a Primus model is trained using madengine, from user CLI commands through the internal container invocation chain.

### User Workflow (madengine CLI)

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'fontFamily': 'Arial, Helvetica, sans-serif', 'fontSize': '13px'}, 'flowchart': {'nodeSpacing': 40, 'rankSpacing': 60, 'padding': 17, 'curve': 'linear'}}}%%
flowchart TD
    A["<b>Download MAD Repo</b><br/><i>git clone https://github.com/ROCm/MAD</i>"] --> B[<b>Install madengine</b><br/><i>pip install madengine</i>]
    A --> C[<b>Initialize Primus Submodule</b><br/><i>git submodule update --init --recursive</i>]
    A --> D[<b>Docker Login</b><br/><i>Registry access</i>]
    B --> F[<b>Build Docker Image</b><br/><i>madengine build --tags</i>]
    B --> E["<b>Discover Configs</b><br/><i>madengine discover --tags</i>"]
    C --> F
    D --> F
    F --> G[<b>Run Training</b><br/><i>madengine run --tags</i>]

    style A fill:#1a1a2e,stroke:#ff69b4,color:#fff
    style B fill:#1a1a2e,stroke:#4a9eff,color:#fff
    style C fill:#1a1a2e,stroke:#4a9eff,color:#fff
    style D fill:#1a1a2e,stroke:#4a9eff,color:#fff
    style E fill:#1a1a2e,stroke:#9b59b6,color:#fff
    style F fill:#1a1a2e,stroke:#e67e22,color:#fff
    style G fill:#1a1a2e,stroke:#2ecc71,color:#fff
```

---

# Training Procedure

The following set of instructions depends on the [madengine](https://github.com/ROCm/madengine) library to simplify model training and benchmarking with Primus.

## 1. Prerequisites

Install `madengine` and ensure you are running commands from the MAD repository root directory (where `models.json` is located).

```bash
pip install git+https://github.com/ROCm/madengine.git
```

Log in to Docker for image registry access:

```bash
docker login
```

> **Note:** If this is your first time running with the Primus submodule, initialize it from the
> MAD repository root (`git submodule update` refuses to run anywhere else):
>
> ```bash
> cd /path/to/MAD
> git submodule update --init --recursive scripts/Primus
> ```

---

## 2. Single Node Training

Training with madengine is a two-step process: build the Docker image, then run the model.

First, navigate to the MAD repository root:

```bash
cd /path/to/MAD/
```

### Step 1: Build the Docker image

Build the Docker image with the model config file of choice:

**Megatron backend:**
```bash
madengine build --tags primus_train/megatron_MI300X_llama3.1_8B-BF16-pretrain --additional-context '{"gpu_vendor": "AMD", "guest_os": "UBUNTU"}'
```

**TorchTitan backend:**
```bash
madengine build --tags primus_train/torchtitan_MI300X_llama3.1_8B-BF16-pretrain --additional-context '{"gpu_vendor": "AMD", "guest_os": "UBUNTU"}'
```

The base Docker image is defined in `docker/primus.ubuntu.amd.Dockerfile`. To use a different base image (e.g., a newer Primus release), edit the `BASE_DOCKER` argument at the top of that file:

```dockerfile
ARG BASE_DOCKER=rocm/primus:v26.11
```

> **Note:** `MAD_SYSTEM_GPU_ARCHITECTURE` is automatically detected at runtime via `rocminfo`. You do not need to provide it during the build step.

### Step 2: Run the model

Run the model with the built image:

**Megatron backend:**
```bash
madengine run --tags primus_train/megatron_MI300X_llama3.1_8B-BF16-pretrain --live-output
```

**TorchTitan backend:**
```bash
madengine run --tags primus_train/torchtitan_MI300X_llama3.1_8B-BF16-pretrain --live-output
```

> **Note:** `--live-output` is optional. It streams the training logs to your terminal in real time.

The tag follows the naming convention `primus_train/<backend>_<GPU_ARCH>_<MODEL_CONFIG>`, where:
- `<backend>` is the Primus launcher: `megatron`, `torchtitan`, `megatron_bridge`, `automodel`,
  `diffusion`, `recommendation`, `vision`, or `worldmirror`
- `<GPU_ARCH>` is the target accelerator (`MI300X`, `MI325X`, `MI355X`, or `MI455X`)
- `<MODEL_CONFIG>` matches the YAML filename under `examples/<backend>/configs/<GPU_ARCH>/`. When two configs
  in different subfolders share a file name, the subfolder is prefixed (`dynamic_stage1-posttrain`).

Tags are discovered from the Primus submodule at run time by
`scripts/primus_train/get_models_json.py`, which globs
`examples/<launcher>/configs/<GPU_ARCH>/**/*.yaml`. A config in that layout is
runnable even if it is not listed below. SpecForge configs live at
`examples/specforge/configs/*.yaml` with no architecture directory, so they are
not discovered. The JAX-based launchers (`maxtext`,
`maxdiffusion`) are excluded from this discovery and are instead run via the dedicated
`jax-maxtext` and `jax-maxdiffusion` benchmarks.

### Performance Environment (owned by Primus)

`scripts/primus_train/run.sh` does not copy architecture-specific performance env.
It maps `MAD_SYSTEM_GPU_PRODUCT_NAME` / `MAD_SYSTEM_GPU_ARCHITECTURE` to
`PRIMUS_GPU_MODEL` and launches `primus-cli direct` (`runner/primus-cli` on
v26.6, repo-root `primus-cli` on v26.7+), which sources
`runner/helpers/envs/base_env.sh` plus `runner/helpers/envs/<GPU_MODEL>.sh`.
Per-config overrides use a top-level `env:` block in the experiment YAML
(applied by Primus `TrainRuntime`).

| Variable | Where Primus sets it | Value |
| --- | --- | --- |
| `HSA_NO_SCRATCH_RECLAIM` | `base_env.sh` | `1` |
| `NCCL_PXN_DISABLE` | `base_env.sh` | `1` |
| `PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32` | `base_env.sh` | `0` |
| `RCCL_WARP_SPEED_AUTO` | `MI355X.sh` / `MI350X.sh` (gfx950) | `0` |
| `NVTE_USE_CAST_TRANSPOSE_TRITON` | `base_env.sh`; MI355X MXFP4 YAML `env:` sets `0` | `1` |

`${VAR:-…}` defaults in the GPU files let `docker_env_vars` or a host export take
precedence. A YAML `env:` value is different: Primus `TrainRuntime` assigns it to
`os.environ` unconditionally after the shell environment is loaded, so it overrides both.

### Passing Environment Variables to the Container

To pass environment variables into the running container — secrets, or an override of the
Primus defaults above — use the `docker_env_vars` field in `--additional-context`. Note that a model
card `env` / `env_vars` block is **not** read by madengine on the local Docker path:

```bash
madengine run --tags primus_train/megatron_MI300X_llama3.1_8B-BF16-pretrain --live-output --additional-context '{"docker_env_vars": {"MAD_SECRETS_HFTOKEN": "<your_hf_token>", "HSA_NO_SCRATCH_RECLAIM": "1"}}'
```

> **Note:** `MAD_SECRETS_HFTOKEN` is only required when training with real data (i.e., `mock_data: false` in the config). The default configs use mock data and do not require a token. Inside the container, this is automatically mapped to `HF_TOKEN`.

---

## 3. Multi-node Training

> **Not yet supported.** Multi-node training via madengine is not yet available. Multi-node support is planned for a future release.

---

## 4. Model Discovery / Supported Configs

To discover all supported model configurations, use the model discover feature:

```bash
# List all Primus model configs
madengine discover --tags primus

# List all MI300X model configs
madengine discover --tags MI300X

# List all Megatron configs
madengine discover --tags megatron

# List all TorchTitan configs
madengine discover --tags torchtitan
```

---

## 5. Supported Models

Tables below are generated from the pinned Primus submodule (`release/v26.11`) and list every
config `madengine discover` will report. The `Model` column is derived from the config filename
(with precision appended when the config has one); the `Tag` column is what you pass to
`madengine build` / `madengine run`.

> **Changed in v26.11**
> - New Vision launcher (`examples/vision/`): seven MI355X post-training configs for VGGT and
>   WorldMirror stage 1/2. The `dynamic/` and `pinned/` stage configs share file names, so their tags
>   carry the subfolder: `vision_MI355X_dynamic_stage1-posttrain`, `vision_MI355X_pinned_stage1-posttrain`,
>   and likewise for `stage2-posttrain`.
> - AutoModel MI355X grows from 13 to 24 configs: FLUX.1-schnell at sq256 (BF16/FP8, plus synthetic and
>   bs64 synthetic variants), FLUX.3-Klein-base synthetic, and Wan2.1 T2V 14B and Wan2.2 T2V A14B at
>   480p29f (BF16/FP8).
> - Megatron adds Muse-Spark-Open 816B-A42B BF16 pretrain on MI300X and MI355X plus a BF16 SFT config on
>   MI355X, and five Muse-Spark 816B-A42B 1/4-GPU proxy configs and DeepSeek-V3 MXFP8 on MI455X.
> - Megatron MI300X adds 13 Hylo configs (constructor, enhanced-ILD, ILD-eval and 4MLA12GDN SFT variants).
> - Megatron adds ZAYA1-8B 4-node and 8-node BF16/FP8 pretrain configs on MI325X and MI355X. Multi-node runs
>   are not supported through madengine yet (see section 3), so these tags are listed but not runnable here.
> - Megatron MI355X adds Mega-Ulysses context-parallel configs (DeepSeek-V3 4-layer CP8, Kimi-K2 4-layer
>   CP8, Qwen3-30B-A3B CP4) and a GPT-OSS 120B FP8 tensorwise 64-GPU benchmark config.
> - MaxText adds DeepEP configs on MI355X (DeepSeek-V2-16B, Gemma4-26B, Mixtral 8x7B/8x22B,
>   Qwen3-30B-A3B, several with balanced-routing variants) and Qwen3-235B-A22B DeepEP 2/4-node
>   configs on MI325X.
> - No configs were deleted.
>
> **Changed in v26.10**
> - The NeMo-AutoModel launcher was renamed to AutoModel (`examples/automodel/`). The
>   `nemo_automodel_MI355X_*` tags are now `automodel_MI355X_*`. AutoModel adds FLUX.1-dev/schnell,
>   Ideogram-4, and Wan2.2 FP8 and synthetic-data configs on MI355X.
> - Megatron MI355X adds Inkling-Large and Inkling-Small (BF16/FP8, plus reduced-layer variants),
>   MiniMax-M3.1-Flash (BF16/FP8, plus an 8-layer BF16 variant), and three Wan2.1 T2V 1.3B Pusa
>   diffusion configs.
> - Megatron MI455X adds seven BF16 pretrain configs: DeepSeek-V3, GPT-OSS 20B/120B, Kimi-K3.1-Pro
>   4-layer, Llama3.1 8B, MiniMax-M3, and MiniMax-M3.1-Flash.
> - Diffusion adds five `benchmark_*-posttrain` configs (FLUX-dev, HunyuanVideo, Mochi-1, SDXL,
>   Wan2.1 I2V) on each of MI300X, MI325X, and MI355X.
> - New Recommendation launcher (DLRMv4 on synthetic data) with BF16 configs on MI300X, MI325X, and
>   MI355X, plus an FP8 config on MI355X.
>
> **Changed in v26.9**
> - Megatron adds ZAYA1-8B FP8 (`zaya1_8B-FP8-pretrain`) on MI300X and MI355X, ZAYA1-8B BF16 and
>   FP8 on MI325X, and GLM-5.3-Flash (`glm5_3_flash-BF16-pretrain`) on MI355X.
> - Megatron adds FP8 variants of the three MI455X LoRA SFT 1-GPU proxy configs.
> - MoE-Package configs moved to `examples/megatron/guides/moe_package/configs/`, outside the
>   discovery glob; the `moe_package_MI355X_*` tags no longer resolve.
> - New WorldMirror launcher (HunyuanWorld-Mirror post-training) with four MI355X configs.
>
> **Changed in v26.8**
> - Hylo configs were renamed back to Zebra. Megatron `hylo_llama_*` tags are now
>   `zebra_llama_*`. Megatron-Bridge `hylo_mamba_*_hybrid_sft_posttrain` tags are now
>   `zebra_mamba_*_hybrid_sft_posttrain`.
> - Megatron adds ZAYA1-8B (`zaya1_8B-BF16-pretrain`) on MI300X and MI355X, and MiniMax-M3
>   (`minimax_m3-BF16-pretrain`, `minimax_m3-FP8-pretrain`, `minimax_m3_8layer-BF16-pretrain`)
>   on MI355X.
> - Megatron adds four gfx1250 LoRA SFT configs under MI455X.
>
> **Changed in v26.7**
> - Megatron MI355X adds Deepseek v4 flash 4-layer SFT, Llama3.1 8B LoRA SFT, and MXFP4
>   Qwen2.5 72B / Qwen3 30B-A3B pretrain configs.
> - MaxText now has a full MI325X config set (previously Megatron/TorchTitan only).
>
> **Changed in v26.6**
> - Zebra-Llama (`zebra_llama_1B/3B/8B`) configs were removed upstream; those tags no longer resolve.
> - TorchTitan `deepseek_v3_16b-pretrain` split into `-BF16-pretrain` and `-FP8-pretrain`.
> - MaxText configs renamed from `<model>-pretrain` to explicit `<model>-bf16-pretrain` /
>   `<model>-fp8-pretrain` (`-nanoo_fp8-pretrain` on MI300X).
> - New Megatron families: GDN, KDA, Hylo hybrids (`hylo_llama_*`), and Kimi-K3.
> - Two new launchers: MaxDiffusion and NeMo-AutoModel.

---

### Megatron Backend

You can also check the Primus repository directly for the latest supported configs:

- [MI300X configs](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/megatron/configs/MI300X)
- [MI325X configs](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/megatron/configs/MI325X)
- [MI355X configs](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/megatron/configs/MI355X)
- [MI455X configs](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/megatron/configs/MI455X)

#### MI300X Configs (104)

| Model | Tag |
| --- | --- |
| Deepseek v2 BF16 | `primus_train/megatron_MI300X_deepseek_v2-BF16-pretrain` |
| Deepseek v2 FP8 | `primus_train/megatron_MI300X_deepseek_v2-FP8-pretrain` |
| Deepseek v2 lite BF16 | `primus_train/megatron_MI300X_deepseek_v2_lite-BF16-pretrain` |
| Deepseek v2 lite FP8 | `primus_train/megatron_MI300X_deepseek_v2_lite-FP8-pretrain` |
| Deepseek v3 BF16 | `primus_train/megatron_MI300X_deepseek_v3-BF16-pretrain` |
| Deepseek v3 FP8 | `primus_train/megatron_MI300X_deepseek_v3-FP8-pretrain` |
| Flux 12b ddp energon schnell resample local spec FP8 | `primus_train/megatron_MI300X_flux_12b_ddp_energon_schnell_resample_local_spec_fp8` |
| Flux 12b ddp energon schnell resample te spec | `primus_train/megatron_MI300X_flux_12b_ddp_energon_schnell_resample_te_spec` |
| Flux 12b ddp energon schnell resample te spec FP8 | `primus_train/megatron_MI300X_flux_12b_ddp_energon_schnell_resample_te_spec_fp8` |
| Flux 12b fsdp2 energon schnell resample local spec | `primus_train/megatron_MI300X_flux_12b_fsdp2_energon_schnell_resample_local_spec` |
| Flux 12b fsdp2 energon schnell resample local spec FP8 | `primus_train/megatron_MI300X_flux_12b_fsdp2_energon_schnell_resample_local_spec_fp8` |
| Flux 535m | `primus_train/megatron_MI300X_flux_535m_pretrain` |
| Flux 535m pretrain FP8 | `primus_train/megatron_MI300X_flux_535m_pretrain_fp8` |
| Flux 535m with guidance embed | `primus_train/megatron_MI300X_flux_535m_with_guidance_embed` |
| Gdn 1B-100B BF16 | `primus_train/megatron_MI300X_gdn_1B_BF16-100B-pretrain` |
| Gdn 1B-exp7-fsdp-overlap BF16 | `primus_train/megatron_MI300X_gdn_1B_BF16-exp7-fsdp-overlap` |
| Gdn 1B BF16 | `primus_train/megatron_MI300X_gdn_1B_BF16-pretrain` |
| Gdn 300M BF16 | `primus_train/megatron_MI300X_gdn_300M_BF16-pretrain` |
| Gpt oss 20B BF16 | `primus_train/megatron_MI300X_gpt_oss_20B-BF16-pretrain` |
| Gpt oss 20B FP8 | `primus_train/megatron_MI300X_gpt_oss_20B-FP8-pretrain` |
| Grok1 BF16 | `primus_train/megatron_MI300X_grok1-BF16-pretrain` |
| Grok1 FP8 | `primus_train/megatron_MI300X_grok1-FP8-pretrain` |
| Grok2 BF16 | `primus_train/megatron_MI300X_grok2-BF16-pretrain` |
| Grok2 FP8 | `primus_train/megatron_MI300X_grok2-FP8-pretrain` |
| Hylo 1B-constructor | `primus_train/megatron_MI300X_hylo_1B-constructor` |
| Hylo 4MLA12GDN 1B-8K-sft-packed | `primus_train/megatron_MI300X_hylo_4MLA12GDN_1B-8K-sft-packed` |
| Hylo 4MLA12GDN 1B-8K-sft | `primus_train/megatron_MI300X_hylo_4MLA12GDN_1B-8K-sft` |
| Hylo gdn 1B-enhanced-ild-packed | `primus_train/megatron_MI300X_hylo_gdn_1B-enhanced-ild-packed` |
| Hylo gdn 1B-enhanced-ild | `primus_train/megatron_MI300X_hylo_gdn_1B-enhanced-ild` |
| Hylo m2 1B-constructor | `primus_train/megatron_MI300X_hylo_m2_1B-constructor` |
| Hylo m2 1B-enhanced-ild-packed | `primus_train/megatron_MI300X_hylo_m2_1B-enhanced-ild-packed` |
| Hylo m2 1B-enhanced-ild | `primus_train/megatron_MI300X_hylo_m2_1B-enhanced-ild` |
| Hylo m2 1B-ild-eval | `primus_train/megatron_MI300X_hylo_m2_1B-ild-eval` |
| Hylo mla 1B-constructor | `primus_train/megatron_MI300X_hylo_mla_1B-constructor` |
| Hylo mla 1B-enhanced-ild-packed | `primus_train/megatron_MI300X_hylo_mla_1B-enhanced-ild-packed` |
| Hylo mla 1B-enhanced-ild | `primus_train/megatron_MI300X_hylo_mla_1B-enhanced-ild` |
| Hylo mla 1B-ild-eval | `primus_train/megatron_MI300X_hylo_mla_1B-ild-eval` |
| Kda 1B BF16 | `primus_train/megatron_MI300X_kda_1B_BF16-pretrain` |
| Kda 300M BF16 | `primus_train/megatron_MI300X_kda_300M_BF16-pretrain` |
| Llama2 13B BF16 | `primus_train/megatron_MI300X_llama2_13B-BF16-pretrain` |
| Llama2 13B FP8 | `primus_train/megatron_MI300X_llama2_13B-FP8-pretrain` |
| Llama2 70B BF16 | `primus_train/megatron_MI300X_llama2_70B-BF16-pretrain` |
| Llama2 70B FP8 | `primus_train/megatron_MI300X_llama2_70B-FP8-pretrain` |
| Llama2 7B BF16 | `primus_train/megatron_MI300X_llama2_7B-BF16-pretrain` |
| Llama2 7B FP8 | `primus_train/megatron_MI300X_llama2_7B-FP8-pretrain` |
| Llama3.1 405B BF16 | `primus_train/megatron_MI300X_llama3.1_405B-BF16-pretrain` |
| Llama3.1 405B FP8 | `primus_train/megatron_MI300X_llama3.1_405B-FP8-pretrain` |
| Llama3.1 70B BF16 | `primus_train/megatron_MI300X_llama3.1_70B-BF16-pretrain` |
| Llama3.1 70B FP8 | `primus_train/megatron_MI300X_llama3.1_70B-FP8-pretrain` |
| Llama3.1 8B BF16 | `primus_train/megatron_MI300X_llama3.1_8B-BF16-pretrain` |
| Llama3.1 8B FP8 | `primus_train/megatron_MI300X_llama3.1_8B-FP8-pretrain` |
| Llama3.2 1B BF16 | `primus_train/megatron_MI300X_llama3.2_1B-BF16-pretrain` |
| Llama3.2 1B FP8 | `primus_train/megatron_MI300X_llama3.2_1B-FP8-pretrain` |
| Llama3.2 3B BF16 | `primus_train/megatron_MI300X_llama3.2_3B-BF16-pretrain` |
| Llama3.2 3B FP8 | `primus_train/megatron_MI300X_llama3.2_3B-FP8-pretrain` |
| Llama3.3 70B BF16 | `primus_train/megatron_MI300X_llama3.3_70B-BF16-pretrain` |
| Llama3.3 70B FP8 | `primus_train/megatron_MI300X_llama3.3_70B-FP8-pretrain` |
| Llama3 70B BF16 | `primus_train/megatron_MI300X_llama3_70B-BF16-pretrain` |
| Llama3 70B FP8 | `primus_train/megatron_MI300X_llama3_70B-FP8-pretrain` |
| Llama3 8B BF16 | `primus_train/megatron_MI300X_llama3_8B-BF16-pretrain` |
| Llama3 8B FP8 | `primus_train/megatron_MI300X_llama3_8B-FP8-pretrain` |
| Llama4 17B128E BF16 | `primus_train/megatron_MI300X_llama4_17B128E-BF16-pretrain` |
| Llama4 17B128E FP8 | `primus_train/megatron_MI300X_llama4_17B128E-FP8-pretrain` |
| Llama4 17B16E BF16 | `primus_train/megatron_MI300X_llama4_17B16E-BF16-pretrain` |
| Llama4 17B16E FP8 | `primus_train/megatron_MI300X_llama4_17B16E-FP8-pretrain` |
| Mamba 370M | `primus_train/megatron_MI300X_mamba_370M-pretrain` |
| Mixtral 8x22B v0.1 BF16 | `primus_train/megatron_MI300X_mixtral_8x22B_v0.1-BF16-pretrain` |
| Mixtral 8x22B v0.1 FP8 | `primus_train/megatron_MI300X_mixtral_8x22B_v0.1-FP8-pretrain` |
| Mixtral 8x7B v0.1 BF16 | `primus_train/megatron_MI300X_mixtral_8x7B_v0.1-BF16-pretrain` |
| Mixtral 8x7B v0.1 FP8 | `primus_train/megatron_MI300X_mixtral_8x7B_v0.1-FP8-pretrain` |
| Muse Spark Open 816B A42B BF16 | `primus_train/megatron_MI300X_muse_Spark_Open_816B_A42B-BF16-pretrain` |
| Qwen2.5 14B BF16 | `primus_train/megatron_MI300X_qwen2.5_14B-BF16-pretrain` |
| Qwen2.5 14B FP8 | `primus_train/megatron_MI300X_qwen2.5_14B-FP8-pretrain` |
| Qwen2.5 32B BF16 | `primus_train/megatron_MI300X_qwen2.5_32B-BF16-pretrain` |
| Qwen2.5 32B FP8 | `primus_train/megatron_MI300X_qwen2.5_32B-FP8-pretrain` |
| Qwen2.5 3B BF16 | `primus_train/megatron_MI300X_qwen2.5_3B-BF16-pretrain` |
| Qwen2.5 3B FP8 | `primus_train/megatron_MI300X_qwen2.5_3B-FP8-pretrain` |
| Qwen2.5 72B BF16 | `primus_train/megatron_MI300X_qwen2.5_72B-BF16-pretrain` |
| Qwen2.5 72B FP8 | `primus_train/megatron_MI300X_qwen2.5_72B-FP8-pretrain` |
| Qwen2.5 7B BF16 | `primus_train/megatron_MI300X_qwen2.5_7B-BF16-pretrain` |
| Qwen2.5 7B FP8 | `primus_train/megatron_MI300X_qwen2.5_7B-FP8-pretrain` |
| Qwen3 14B BF16 | `primus_train/megatron_MI300X_qwen3_14B-BF16-pretrain` |
| Qwen3 14B FP8 | `primus_train/megatron_MI300X_qwen3_14B-FP8-pretrain` |
| Qwen3 235B A22B BF16 | `primus_train/megatron_MI300X_qwen3_235B_A22B-BF16-pretrain` |
| Qwen3 235B A22B FP8 | `primus_train/megatron_MI300X_qwen3_235B_A22B-FP8-pretrain` |
| Qwen3 30B A3B BF16 | `primus_train/megatron_MI300X_qwen3_30B_A3B-BF16-pretrain` |
| Qwen3 30B A3B FP8 | `primus_train/megatron_MI300X_qwen3_30B_A3B-FP8-pretrain` |
| Qwen3 32B BF16 | `primus_train/megatron_MI300X_qwen3_32B-BF16-pretrain` |
| Qwen3 32B FP8 | `primus_train/megatron_MI300X_qwen3_32B-FP8-pretrain` |
| Qwen3 4B BF16 | `primus_train/megatron_MI300X_qwen3_4B-BF16-pretrain` |
| Qwen3 4B FP8 | `primus_train/megatron_MI300X_qwen3_4B-FP8-pretrain` |
| Qwen3 5 35B A3B BF16 | `primus_train/megatron_MI300X_qwen3_5_35B_A3B-BF16-pretrain` |
| Qwen3 5 35B A3B FP8 | `primus_train/megatron_MI300X_qwen3_5_35B_A3B-FP8-pretrain` |
| Qwen3 8B BF16 | `primus_train/megatron_MI300X_qwen3_8B-BF16-pretrain` |
| Qwen3 8B FP8 | `primus_train/megatron_MI300X_qwen3_8B-FP8-pretrain` |
| Zaya1 8B BF16 | `primus_train/megatron_MI300X_zaya1_8B-BF16-pretrain` |
| Zaya1 8B FP8 | `primus_train/megatron_MI300X_zaya1_8B-FP8-pretrain` |
| Zebra llama gdn 1B BF16 | `primus_train/megatron_MI300X_zebra_llama_gdn_1B_BF16-pretrain` |
| Zebra llama gdn 300M BF16 | `primus_train/megatron_MI300X_zebra_llama_gdn_300M_BF16-pretrain` |
| Zebra llama kda 1B BF16 | `primus_train/megatron_MI300X_zebra_llama_kda_1B_BF16-pretrain` |
| Zebra llama mamba 1B BF16 | `primus_train/megatron_MI300X_zebra_llama_mamba_1B_BF16-pretrain` |
| Zebra llama mamba 300M BF16 | `primus_train/megatron_MI300X_zebra_llama_mamba_300M_BF16-pretrain` |
| Zebra llama mamba 3B BF16 | `primus_train/megatron_MI300X_zebra_llama_mamba_3B_BF16-pretrain` |
| Zebra llama mamba 8B BF16 | `primus_train/megatron_MI300X_zebra_llama_mamba_8B_BF16-pretrain` |

#### MI325X Configs (74)

| Model | Tag |
| --- | --- |
| Deepseek v2 BF16 | `primus_train/megatron_MI325X_deepseek_v2-BF16-pretrain` |
| Deepseek v2 FP8 | `primus_train/megatron_MI325X_deepseek_v2-FP8-pretrain` |
| Deepseek v2 lite BF16 | `primus_train/megatron_MI325X_deepseek_v2_lite-BF16-pretrain` |
| Deepseek v2 lite FP8 | `primus_train/megatron_MI325X_deepseek_v2_lite-FP8-pretrain` |
| Deepseek v3 BF16 | `primus_train/megatron_MI325X_deepseek_v3-BF16-pretrain` |
| Deepseek v3 FP8 | `primus_train/megatron_MI325X_deepseek_v3-FP8-pretrain` |
| Gpt oss 20B BF16 | `primus_train/megatron_MI325X_gpt_oss_20B-BF16-pretrain` |
| Gpt oss 20B FP8 | `primus_train/megatron_MI325X_gpt_oss_20B-FP8-pretrain` |
| Grok1 BF16 | `primus_train/megatron_MI325X_grok1-BF16-pretrain` |
| Grok1 FP8 | `primus_train/megatron_MI325X_grok1-FP8-pretrain` |
| Grok2 BF16 | `primus_train/megatron_MI325X_grok2-BF16-pretrain` |
| Grok2 FP8 | `primus_train/megatron_MI325X_grok2-FP8-pretrain` |
| Llama2 13B BF16 | `primus_train/megatron_MI325X_llama2_13B-BF16-pretrain` |
| Llama2 13B FP8 | `primus_train/megatron_MI325X_llama2_13B-FP8-pretrain` |
| Llama2 70B BF16 | `primus_train/megatron_MI325X_llama2_70B-BF16-pretrain` |
| Llama2 70B FP8 | `primus_train/megatron_MI325X_llama2_70B-FP8-pretrain` |
| Llama2 7B BF16 | `primus_train/megatron_MI325X_llama2_7B-BF16-pretrain` |
| Llama2 7B FP8 | `primus_train/megatron_MI325X_llama2_7B-FP8-pretrain` |
| Llama3.1 405B BF16 | `primus_train/megatron_MI325X_llama3.1_405B-BF16-pretrain` |
| Llama3.1 405B FP8 | `primus_train/megatron_MI325X_llama3.1_405B-FP8-pretrain` |
| Llama3.1 70B BF16 | `primus_train/megatron_MI325X_llama3.1_70B-BF16-pretrain` |
| Llama3.1 70B FP8 | `primus_train/megatron_MI325X_llama3.1_70B-FP8-pretrain` |
| Llama3.1 8B BF16 | `primus_train/megatron_MI325X_llama3.1_8B-BF16-pretrain` |
| Llama3.1 8B FP8 | `primus_train/megatron_MI325X_llama3.1_8B-FP8-pretrain` |
| Llama3.2 1B BF16 | `primus_train/megatron_MI325X_llama3.2_1B-BF16-pretrain` |
| Llama3.2 1B FP8 | `primus_train/megatron_MI325X_llama3.2_1B-FP8-pretrain` |
| Llama3.2 3B BF16 | `primus_train/megatron_MI325X_llama3.2_3B-BF16-pretrain` |
| Llama3.2 3B FP8 | `primus_train/megatron_MI325X_llama3.2_3B-FP8-pretrain` |
| Llama3.3 70B BF16 | `primus_train/megatron_MI325X_llama3.3_70B-BF16-pretrain` |
| Llama3.3 70B FP8 | `primus_train/megatron_MI325X_llama3.3_70B-FP8-pretrain` |
| Llama3 70B BF16 | `primus_train/megatron_MI325X_llama3_70B-BF16-pretrain` |
| Llama3 70B FP8 | `primus_train/megatron_MI325X_llama3_70B-FP8-pretrain` |
| Llama3 8B BF16 | `primus_train/megatron_MI325X_llama3_8B-BF16-pretrain` |
| Llama3 8B FP8 | `primus_train/megatron_MI325X_llama3_8B-FP8-pretrain` |
| Llama4 17B128E BF16 | `primus_train/megatron_MI325X_llama4_17B128E-BF16-pretrain` |
| Llama4 17B128E FP8 | `primus_train/megatron_MI325X_llama4_17B128E-FP8-pretrain` |
| Llama4 17B16E BF16 | `primus_train/megatron_MI325X_llama4_17B16E-BF16-pretrain` |
| Llama4 17B16E FP8 | `primus_train/megatron_MI325X_llama4_17B16E-FP8-pretrain` |
| Mamba 370M | `primus_train/megatron_MI325X_mamba_370M-pretrain` |
| Mixtral 8x22B v0.1 BF16 | `primus_train/megatron_MI325X_mixtral_8x22B_v0.1-BF16-pretrain` |
| Mixtral 8x22B v0.1 FP8 | `primus_train/megatron_MI325X_mixtral_8x22B_v0.1-FP8-pretrain` |
| Mixtral 8x7B v0.1 BF16 | `primus_train/megatron_MI325X_mixtral_8x7B_v0.1-BF16-pretrain` |
| Mixtral 8x7B v0.1 FP8 | `primus_train/megatron_MI325X_mixtral_8x7B_v0.1-FP8-pretrain` |
| Qwen2.5 14B BF16 | `primus_train/megatron_MI325X_qwen2.5_14B-BF16-pretrain` |
| Qwen2.5 14B FP8 | `primus_train/megatron_MI325X_qwen2.5_14B-FP8-pretrain` |
| Qwen2.5 32B BF16 | `primus_train/megatron_MI325X_qwen2.5_32B-BF16-pretrain` |
| Qwen2.5 32B FP8 | `primus_train/megatron_MI325X_qwen2.5_32B-FP8-pretrain` |
| Qwen2.5 3B BF16 | `primus_train/megatron_MI325X_qwen2.5_3B-BF16-pretrain` |
| Qwen2.5 3B FP8 | `primus_train/megatron_MI325X_qwen2.5_3B-FP8-pretrain` |
| Qwen2.5 72B BF16 | `primus_train/megatron_MI325X_qwen2.5_72B-BF16-pretrain` |
| Qwen2.5 72B FP8 | `primus_train/megatron_MI325X_qwen2.5_72B-FP8-pretrain` |
| Qwen2.5 7B BF16 | `primus_train/megatron_MI325X_qwen2.5_7B-BF16-pretrain` |
| Qwen2.5 7B FP8 | `primus_train/megatron_MI325X_qwen2.5_7B-FP8-pretrain` |
| Qwen3 14B BF16 | `primus_train/megatron_MI325X_qwen3_14B-BF16-pretrain` |
| Qwen3 14B FP8 | `primus_train/megatron_MI325X_qwen3_14B-FP8-pretrain` |
| Qwen3 235B A22B BF16 | `primus_train/megatron_MI325X_qwen3_235B_A22B-BF16-pretrain` |
| Qwen3 235B A22B FP8 | `primus_train/megatron_MI325X_qwen3_235B_A22B-FP8-pretrain` |
| Qwen3 30B A3B BF16 | `primus_train/megatron_MI325X_qwen3_30B_A3B-BF16-pretrain` |
| Qwen3 30B A3B FP8 | `primus_train/megatron_MI325X_qwen3_30B_A3B-FP8-pretrain` |
| Qwen3 32B BF16 | `primus_train/megatron_MI325X_qwen3_32B-BF16-pretrain` |
| Qwen3 32B FP8 | `primus_train/megatron_MI325X_qwen3_32B-FP8-pretrain` |
| Qwen3 4B BF16 | `primus_train/megatron_MI325X_qwen3_4B-BF16-pretrain` |
| Qwen3 4B FP8 | `primus_train/megatron_MI325X_qwen3_4B-FP8-pretrain` |
| Qwen3 8B BF16 | `primus_train/megatron_MI325X_qwen3_8B-BF16-pretrain` |
| Qwen3 8B FP8 | `primus_train/megatron_MI325X_qwen3_8B-FP8-pretrain` |
| Zaya1 8B-4nodes BF16 | `primus_train/megatron_MI325X_zaya1_8B-BF16-4nodes-pretrain` |
| Zaya1 8B-8nodes BF16 | `primus_train/megatron_MI325X_zaya1_8B-BF16-8nodes-pretrain` |
| Zaya1 8B BF16 | `primus_train/megatron_MI325X_zaya1_8B-BF16-pretrain` |
| Zaya1 8B-4nodes FP8 | `primus_train/megatron_MI325X_zaya1_8B-FP8-4nodes-pretrain` |
| Zaya1 8B-8nodes FP8 | `primus_train/megatron_MI325X_zaya1_8B-FP8-8nodes-pretrain` |
| Zaya1 8B FP8 | `primus_train/megatron_MI325X_zaya1_8B-FP8-pretrain` |
| Zebra llama mamba 1B BF16 | `primus_train/megatron_MI325X_zebra_llama_mamba_1B_BF16-pretrain` |
| Zebra llama mamba 3B BF16 | `primus_train/megatron_MI325X_zebra_llama_mamba_3B_BF16-pretrain` |
| Zebra llama mamba 8B BF16 | `primus_train/megatron_MI325X_zebra_llama_mamba_8B_BF16-pretrain` |

#### MI355X Configs (159)

| Model | Tag |
| --- | --- |
| Deepseek1.5B-odc-lbmini | `primus_train/megatron_MI355X_deepseek1.5B-odc-lbmini` |
| Deepseek v2 BF16 | `primus_train/megatron_MI355X_deepseek_v2-BF16-pretrain` |
| Deepseek v2 FP8 | `primus_train/megatron_MI355X_deepseek_v2-FP8-pretrain` |
| Deepseek v2 lite BF16 | `primus_train/megatron_MI355X_deepseek_v2_lite-BF16-pretrain` |
| Deepseek v2 lite-sft-packed-bridge aligned BF16 | `primus_train/megatron_MI355X_deepseek_v2_lite-BF16-sft-packed-bridge_aligned` |
| Deepseek v2 lite-sft-packed BF16 | `primus_train/megatron_MI355X_deepseek_v2_lite-BF16-sft-packed` |
| Deepseek v2 lite-sft BF16 | `primus_train/megatron_MI355X_deepseek_v2_lite-BF16-sft` |
| Deepseek v2 lite FP8 | `primus_train/megatron_MI355X_deepseek_v2_lite-FP8-pretrain` |
| Deepseek v3 BF16 | `primus_train/megatron_MI355X_deepseek_v3-BF16-pretrain` |
| Deepseek v3 FP8 | `primus_train/megatron_MI355X_deepseek_v3-FP8-pretrain` |
| Deepseek v3 4layer-cp8-mega-ulysses BF16 | `primus_train/megatron_MI355X_deepseek_v3_4layer-BF16-cp8-mega-ulysses-pretrain` |
| Deepseek v4 flash BF16 | `primus_train/megatron_MI355X_deepseek_v4_flash-BF16-pretrain` |
| Deepseek v4 flash FP8 | `primus_train/megatron_MI355X_deepseek_v4_flash-FP8-pretrain` |
| Deepseek v4 flash 4layer-sft BF16 | `primus_train/megatron_MI355X_deepseek_v4_flash_4layer-BF16-sft` |
| Flux 12b ddp energon schnell resample local spec FP8 | `primus_train/megatron_MI355X_flux_12b_ddp_energon_schnell_resample_local_spec_fp8` |
| Flux 12b ddp energon schnell resample local spec mlperf FP8 | `primus_train/megatron_MI355X_flux_12b_ddp_energon_schnell_resample_local_spec_fp8_mlperf` |
| Flux 12b ddp energon schnell resample local spec mxfp4 | `primus_train/megatron_MI355X_flux_12b_ddp_energon_schnell_resample_local_spec_mxfp4` |
| Flux 12b ddp energon schnell resample te spec | `primus_train/megatron_MI355X_flux_12b_ddp_energon_schnell_resample_te_spec` |
| Flux 12b ddp energon schnell resample te spec FP8 | `primus_train/megatron_MI355X_flux_12b_ddp_energon_schnell_resample_te_spec_fp8` |
| Flux 12b ddp energon schnell resample te spec mlperf FP8 | `primus_train/megatron_MI355X_flux_12b_ddp_energon_schnell_resample_te_spec_fp8_mlperf` |
| Flux 12b ddp energon schnell resample te spec mxfp4 | `primus_train/megatron_MI355X_flux_12b_ddp_energon_schnell_resample_te_spec_mxfp4` |
| Flux 12b fsdp2 energon schnell resample local spec | `primus_train/megatron_MI355X_flux_12b_fsdp2_energon_schnell_resample_local_spec` |
| Flux 12b fsdp2 energon schnell resample local spec FP8 | `primus_train/megatron_MI355X_flux_12b_fsdp2_energon_schnell_resample_local_spec_fp8` |
| Flux 535m | `primus_train/megatron_MI355X_flux_535m_pretrain` |
| Flux 535m pretrain FP8 | `primus_train/megatron_MI355X_flux_535m_pretrain_fp8` |
| Flux 535m with guidance embed | `primus_train/megatron_MI355X_flux_535m_with_guidance_embed` |
| Wan2.1 t2v 1.3b pretrain pusa local spec | `primus_train/megatron_MI355X_wan2.1_t2v_1.3b_pretrain_pusa_local_spec` |
| Wan2.1 t2v 1.3b pretrain pusa local spec mxfp4 bwd | `primus_train/megatron_MI355X_wan2.1_t2v_1.3b_pretrain_pusa_local_spec_mxfp4_bwd` |
| Wan2.1 t2v 1.3b pretrain pusa te spec | `primus_train/megatron_MI355X_wan2.1_t2v_1.3b_pretrain_pusa_te_spec` |
| Gdn 1B BF16 | `primus_train/megatron_MI355X_gdn_1B_BF16-pretrain` |
| Gdn 300M BF16 | `primus_train/megatron_MI355X_gdn_300M_BF16-pretrain` |
| Glm5 BF16 | `primus_train/megatron_MI355X_glm5-BF16-pretrain` |
| Glm5 FP8 | `primus_train/megatron_MI355X_glm5-FP8-pretrain` |
| Glm5 3 flash BF16 | `primus_train/megatron_MI355X_glm5_3_flash-BF16-pretrain` |
| Gpt oss 120B BF16 | `primus_train/megatron_MI355X_gpt_oss_120B-BF16-pretrain` |
| Gpt oss 120B FP8 | `primus_train/megatron_MI355X_gpt_oss_120B-FP8-pretrain` |
| Gpt oss 120B-tensorwise-64gpu-benchmark FP8 | `primus_train/megatron_MI355X_gpt_oss_120B-FP8-tensorwise-64gpu-benchmark` |
| Gpt oss 20B BF16 | `primus_train/megatron_MI355X_gpt_oss_20B-BF16-pretrain` |
| Gpt oss 20B-mlperf FP8 | `primus_train/megatron_MI355X_gpt_oss_20B-FP8-mlperf-pretrain` |
| Gpt oss 20B FP8 | `primus_train/megatron_MI355X_gpt_oss_20B-FP8-pretrain` |
| Grok1 BF16 | `primus_train/megatron_MI355X_grok1-BF16-pretrain` |
| Grok1 FP8 | `primus_train/megatron_MI355X_grok1-FP8-pretrain` |
| Grok2 BF16 | `primus_train/megatron_MI355X_grok2-BF16-pretrain` |
| Grok2 FP8 | `primus_train/megatron_MI355X_grok2-FP8-pretrain` |
| Inkling large BF16 | `primus_train/megatron_MI355X_inkling_large-BF16-pretrain` |
| Inkling large FP8 | `primus_train/megatron_MI355X_inkling_large-FP8-pretrain` |
| Inkling large 20L BF16 | `primus_train/megatron_MI355X_inkling_large_20L-BF16-pretrain` |
| Inkling large 6L-async-ckpt BF16 | `primus_train/megatron_MI355X_inkling_large_6L-BF16-async-ckpt-pretrain` |
| Inkling large 6L BF16 | `primus_train/megatron_MI355X_inkling_large_6L-BF16-pretrain` |
| Inkling large 6L FP8 | `primus_train/megatron_MI355X_inkling_large_6L-FP8-pretrain` |
| Inkling small BF16 | `primus_train/megatron_MI355X_inkling_small-BF16-pretrain` |
| Inkling small FP8 | `primus_train/megatron_MI355X_inkling_small-FP8-pretrain` |
| Inkling small 12L BF16 | `primus_train/megatron_MI355X_inkling_small_12L-BF16-pretrain` |
| Kda 1B BF16 | `primus_train/megatron_MI355X_kda_1B_BF16-pretrain` |
| Kda 300M BF16 | `primus_train/megatron_MI355X_kda_300M_BF16-pretrain` |
| Kimi k2 BF16 | `primus_train/megatron_MI355X_kimi_k2-BF16-pretrain` |
| Kimi k2 FP8 | `primus_train/megatron_MI355X_kimi_k2-FP8-pretrain` |
| Kimi k2 4layer-cp8-mega-ulysses BF16 | `primus_train/megatron_MI355X_kimi_k2_4layer-BF16-cp8-mega-ulysses-pretrain` |
| Kimi k3-8L-official BF16 | `primus_train/megatron_MI355X_kimi_k3-BF16-8L-official` |
| Kimi k3-curve BF16 | `primus_train/megatron_MI355X_kimi_k3-BF16-curve` |
| Lfm2 8B A1B BF16 | `primus_train/megatron_MI355X_lfm2_8B_A1B-BF16-pretrain` |
| Lfm2 8B A1B FP8 | `primus_train/megatron_MI355X_lfm2_8B_A1B-FP8-pretrain` |
| Lfm2 8B A1B-te-precision FP8 | `primus_train/megatron_MI355X_lfm2_8B_A1B-FP8-te-precision` |
| Llama2 13B BF16 | `primus_train/megatron_MI355X_llama2_13B-BF16-pretrain` |
| Llama2 13B FP8 | `primus_train/megatron_MI355X_llama2_13B-FP8-pretrain` |
| Llama2 70B BF16 | `primus_train/megatron_MI355X_llama2_70B-BF16-pretrain` |
| Llama2 70B-sft-packed-bridge aligned BF16 | `primus_train/megatron_MI355X_llama2_70B-BF16-sft-packed-bridge_aligned` |
| Llama2 70B-sft-packed-mlperf aligned BF16 | `primus_train/megatron_MI355X_llama2_70B-BF16-sft-packed-mlperf_aligned` |
| Llama2 70B FP8 | `primus_train/megatron_MI355X_llama2_70B-FP8-pretrain` |
| Llama2 70B-sft-packed-perf FP8 | `primus_train/megatron_MI355X_llama2_70B-FP8-sft-packed-perf` |
| Llama2 7B BF16 | `primus_train/megatron_MI355X_llama2_7B-BF16-pretrain` |
| Llama2 7B FP8 | `primus_train/megatron_MI355X_llama2_7B-FP8-pretrain` |
| Llama3.1 405B BF16 | `primus_train/megatron_MI355X_llama3.1_405B-BF16-pretrain` |
| Llama3.1 405B FP8 | `primus_train/megatron_MI355X_llama3.1_405B-FP8-pretrain` |
| Llama3.1 70B BF16 | `primus_train/megatron_MI355X_llama3.1_70B-BF16-pretrain` |
| Llama3.1 70B FP8 | `primus_train/megatron_MI355X_llama3.1_70B-FP8-pretrain` |
| Llama3.1 8B-lora-sft BF16 | `primus_train/megatron_MI355X_llama3.1_8B-BF16-lora-sft` |
| Llama3.1 8B BF16 | `primus_train/megatron_MI355X_llama3.1_8B-BF16-pretrain` |
| Llama3.1 8B FP8 | `primus_train/megatron_MI355X_llama3.1_8B-FP8-pretrain` |
| Llama3.1 8B MXFP4 | `primus_train/megatron_MI355X_llama3.1_8B-MXFP4-pretrain` |
| Llama3.1 8B MXFP8 | `primus_train/megatron_MI355X_llama3.1_8B-MXFP8-pretrain` |
| Llama3.2 1B BF16 | `primus_train/megatron_MI355X_llama3.2_1B-BF16-pretrain` |
| Llama3.2 1B FP8 | `primus_train/megatron_MI355X_llama3.2_1B-FP8-pretrain` |
| Llama3.2 3B BF16 | `primus_train/megatron_MI355X_llama3.2_3B-BF16-pretrain` |
| Llama3.2 3B FP8 | `primus_train/megatron_MI355X_llama3.2_3B-FP8-pretrain` |
| Llama3.3 70B BF16 | `primus_train/megatron_MI355X_llama3.3_70B-BF16-pretrain` |
| Llama3.3 70B FP8 | `primus_train/megatron_MI355X_llama3.3_70B-FP8-pretrain` |
| Llama3 70B BF16 | `primus_train/megatron_MI355X_llama3_70B-BF16-pretrain` |
| Llama3 70B FP8 | `primus_train/megatron_MI355X_llama3_70B-FP8-pretrain` |
| Llama3 8B-lora-sft BF16 | `primus_train/megatron_MI355X_llama3_8B-BF16-lora-sft` |
| Llama3 8B BF16 | `primus_train/megatron_MI355X_llama3_8B-BF16-pretrain` |
| Llama3 8B-sft-packed-bridge aligned BF16 | `primus_train/megatron_MI355X_llama3_8B-BF16-sft-packed-bridge_aligned` |
| Llama3 8B-sft-packed-squad BF16 | `primus_train/megatron_MI355X_llama3_8B-BF16-sft-packed-squad` |
| Llama3 8B-sft-packed BF16 | `primus_train/megatron_MI355X_llama3_8B-BF16-sft-packed` |
| Llama3 8B-sft BF16 | `primus_train/megatron_MI355X_llama3_8B-BF16-sft` |
| Llama3 8B FP8 | `primus_train/megatron_MI355X_llama3_8B-FP8-pretrain` |
| Llama4 17B128E BF16 | `primus_train/megatron_MI355X_llama4_17B128E-BF16-pretrain` |
| Llama4 17B128E FP8 | `primus_train/megatron_MI355X_llama4_17B128E-FP8-pretrain` |
| Llama4 17B16E BF16 | `primus_train/megatron_MI355X_llama4_17B16E-BF16-pretrain` |
| Llama4 17B16E FP8 | `primus_train/megatron_MI355X_llama4_17B16E-FP8-pretrain` |
| Mamba 370M | `primus_train/megatron_MI355X_mamba_370M-pretrain` |
| Minimax m2.5 BF16 | `primus_train/megatron_MI355X_minimax_m2.5-BF16-pretrain` |
| Minimax m2.5 FP8 | `primus_train/megatron_MI355X_minimax_m2.5-FP8-pretrain` |
| Minimax m3 BF16 | `primus_train/megatron_MI355X_minimax_m3-BF16-pretrain` |
| Minimax m3 FP8 | `primus_train/megatron_MI355X_minimax_m3-FP8-pretrain` |
| Minimax m3.1 flash BF16 | `primus_train/megatron_MI355X_minimax_m3.1_flash-BF16-pretrain` |
| Minimax m3.1 flash FP8 | `primus_train/megatron_MI355X_minimax_m3.1_flash-FP8-pretrain` |
| Minimax m3.1 flash 8layer BF16 | `primus_train/megatron_MI355X_minimax_m3.1_flash_8layer-BF16-pretrain` |
| Minimax m3 8layer BF16 | `primus_train/megatron_MI355X_minimax_m3_8layer-BF16-pretrain` |
| Mixtral 8x22B v0.1 BF16 | `primus_train/megatron_MI355X_mixtral_8x22B_v0.1-BF16-pretrain` |
| Mixtral 8x22B v0.1 FP8 | `primus_train/megatron_MI355X_mixtral_8x22B_v0.1-FP8-pretrain` |
| Mixtral 8x7B v0.1 BF16 | `primus_train/megatron_MI355X_mixtral_8x7B_v0.1-BF16-pretrain` |
| Mixtral 8x7B v0.1 FP8 | `primus_train/megatron_MI355X_mixtral_8x7B_v0.1-FP8-pretrain` |
| Muse Spark Open 816B A42B BF16 | `primus_train/megatron_MI355X_muse_Spark_Open_816B_A42B-BF16-pretrain` |
| Muse Spark Open 816B A42B-sft BF16 | `primus_train/megatron_MI355X_muse_Spark_Open_816B_A42B-BF16-sft` |
| Native hf to megatron sft.template | `primus_train/megatron_MI355X_native_hf_to_megatron_sft.template` |
| Qwen14B-odc-dn | `primus_train/megatron_MI355X_qwen14B-odc-dn` |
| Qwen2.5 14B BF16 | `primus_train/megatron_MI355X_qwen2.5_14B-BF16-pretrain` |
| Qwen2.5 14B FP8 | `primus_train/megatron_MI355X_qwen2.5_14B-FP8-pretrain` |
| Qwen2.5 32B BF16 | `primus_train/megatron_MI355X_qwen2.5_32B-BF16-pretrain` |
| Qwen2.5 32B FP8 | `primus_train/megatron_MI355X_qwen2.5_32B-FP8-pretrain` |
| Qwen2.5 3B BF16 | `primus_train/megatron_MI355X_qwen2.5_3B-BF16-pretrain` |
| Qwen2.5 3B FP8 | `primus_train/megatron_MI355X_qwen2.5_3B-FP8-pretrain` |
| Qwen2.5 72B BF16 | `primus_train/megatron_MI355X_qwen2.5_72B-BF16-pretrain` |
| Qwen2.5 72B FP8 | `primus_train/megatron_MI355X_qwen2.5_72B-FP8-pretrain` |
| Qwen2.5 72B MXFP4 | `primus_train/megatron_MI355X_qwen2.5_72B-MXFP4-pretrain` |
| Qwen2.5 7B BF16 | `primus_train/megatron_MI355X_qwen2.5_7B-BF16-pretrain` |
| Qwen2.5 7B FP8 | `primus_train/megatron_MI355X_qwen2.5_7B-FP8-pretrain` |
| Qwen3 14B BF16 | `primus_train/megatron_MI355X_qwen3_14B-BF16-pretrain` |
| Qwen3 14B FP8 | `primus_train/megatron_MI355X_qwen3_14B-FP8-pretrain` |
| Qwen3 235B A22B BF16 | `primus_train/megatron_MI355X_qwen3_235B_A22B-BF16-pretrain` |
| Qwen3 235B A22B-sft BF16 | `primus_train/megatron_MI355X_qwen3_235B_A22B-BF16-sft` |
| Qwen3 235B A22B FP8 | `primus_train/megatron_MI355X_qwen3_235B_A22B-FP8-pretrain` |
| Qwen3 235B A22B 4layer-sft BF16 | `primus_train/megatron_MI355X_qwen3_235B_A22B_4layer-BF16-sft` |
| Qwen3 30B A3B-cp4-mega-ulysses BF16 | `primus_train/megatron_MI355X_qwen3_30B_A3B-BF16-cp4-mega-ulysses-pretrain` |
| Qwen3 30B A3B BF16 | `primus_train/megatron_MI355X_qwen3_30B_A3B-BF16-pretrain` |
| Qwen3 30B A3B-sft-packed-bridge aligned BF16 | `primus_train/megatron_MI355X_qwen3_30B_A3B-BF16-sft-packed-bridge_aligned` |
| Qwen3 30B A3B-sft-packed BF16 | `primus_train/megatron_MI355X_qwen3_30B_A3B-BF16-sft-packed` |
| Qwen3 30B A3B FP8 | `primus_train/megatron_MI355X_qwen3_30B_A3B-FP8-pretrain` |
| Qwen3 30B A3B MXFP4 | `primus_train/megatron_MI355X_qwen3_30B_A3B-MXFP4-pretrain` |
| Qwen3 32B BF16 | `primus_train/megatron_MI355X_qwen3_32B-BF16-pretrain` |
| Qwen3 32B FP8 | `primus_train/megatron_MI355X_qwen3_32B-FP8-pretrain` |
| Qwen3 4B BF16 | `primus_train/megatron_MI355X_qwen3_4B-BF16-pretrain` |
| Qwen3 4B FP8 | `primus_train/megatron_MI355X_qwen3_4B-FP8-pretrain` |
| Qwen3 5 35B A3B BF16 | `primus_train/megatron_MI355X_qwen3_5_35B_A3B-BF16-pretrain` |
| Qwen3 5 35B A3B FP8 | `primus_train/megatron_MI355X_qwen3_5_35B_A3B-FP8-pretrain` |
| Qwen3 8B BF16 | `primus_train/megatron_MI355X_qwen3_8B-BF16-pretrain` |
| Qwen3 8B FP8 | `primus_train/megatron_MI355X_qwen3_8B-FP8-pretrain` |
| Zaya1 8B-4nodes BF16 | `primus_train/megatron_MI355X_zaya1_8B-BF16-4nodes-pretrain` |
| Zaya1 8B-8nodes BF16 | `primus_train/megatron_MI355X_zaya1_8B-BF16-8nodes-pretrain` |
| Zaya1 8B BF16 | `primus_train/megatron_MI355X_zaya1_8B-BF16-pretrain` |
| Zaya1 8B-4nodes FP8 | `primus_train/megatron_MI355X_zaya1_8B-FP8-4nodes-pretrain` |
| Zaya1 8B-8nodes FP8 | `primus_train/megatron_MI355X_zaya1_8B-FP8-8nodes-pretrain` |
| Zaya1 8B FP8 | `primus_train/megatron_MI355X_zaya1_8B-FP8-pretrain` |
| Zebra llama gdn 1B BF16 | `primus_train/megatron_MI355X_zebra_llama_gdn_1B_BF16-pretrain` |
| Zebra llama kda 1B BF16 | `primus_train/megatron_MI355X_zebra_llama_kda_1B_BF16-pretrain` |
| Zebra llama mamba 1B BF16 | `primus_train/megatron_MI355X_zebra_llama_mamba_1B_BF16-pretrain` |
| Zebra llama mamba 3B BF16 | `primus_train/megatron_MI355X_zebra_llama_mamba_3B_BF16-pretrain` |
| Zebra llama mamba 8B BF16 | `primus_train/megatron_MI355X_zebra_llama_mamba_8B_BF16-pretrain` |

#### MI455X Configs (20)

| Model | Tag |
| --- | --- |
| Deepseek v3 BF16 | `primus_train/megatron_MI455X_deepseek_v3-BF16-pretrain` |
| Deepseek v3 MXFP8 | `primus_train/megatron_MI455X_deepseek_v3-MXFP8-pretrain` |
| Gpt oss 120B BF16 | `primus_train/megatron_MI455X_gpt_oss_120B-BF16-pretrain` |
| Gpt oss 20B BF16 | `primus_train/megatron_MI455X_gpt_oss_20B-BF16-pretrain` |
| Kimi k3.1 pro 4L BF16 | `primus_train/megatron_MI455X_kimi_k3.1_pro_4L-BF16-pretrain` |
| Llama2 70B-lora-sft-1gpu-proxy BF16 | `primus_train/megatron_MI455X_llama2_70B-BF16-lora-sft-1gpu-proxy` |
| Llama2 70B-lora-sft-1gpu-proxy FP8 | `primus_train/megatron_MI455X_llama2_70B-FP8-lora-sft-1gpu-proxy` |
| Llama3.1 8B BF16 | `primus_train/megatron_MI455X_llama3.1_8B-BF16-pretrain` |
| Llama3.2 1B-lora-sft BF16 | `primus_train/megatron_MI455X_llama3.2_1B-BF16-lora-sft` |
| Minimax m3 BF16 | `primus_train/megatron_MI455X_minimax_m3-BF16-pretrain` |
| Minimax m3 1 flash BF16 | `primus_train/megatron_MI455X_minimax_m3_1_flash-BF16-pretrain` |
| Muse spark 816B A42B-pretrain-1gpu-proxy BF16 | `primus_train/megatron_MI455X_muse_spark_816B_A42B-BF16-pretrain-1gpu-proxy` |
| Muse spark 816B A42B-pretrain-4gpu-ep4-proxy BF16 | `primus_train/megatron_MI455X_muse_spark_816B_A42B-BF16-pretrain-4gpu-ep4-proxy` |
| Muse spark 816B A42B-pretrain-1gpu-proxy FP8 | `primus_train/megatron_MI455X_muse_spark_816B_A42B-FP8-pretrain-1gpu-proxy` |
| Muse spark 816B A42B-pretrain-1gpu-proxy MXFP8 | `primus_train/megatron_MI455X_muse_spark_816B_A42B-MXFP8-pretrain-1gpu-proxy` |
| Muse spark 816B A42B-te-precision-dense BF16 | `primus_train/megatron_MI455X_muse_spark_816B_A42B-te-precision-dense-bf16` |
| Qwen2.5 72B-lora-sft-1gpu-proxy BF16 | `primus_train/megatron_MI455X_qwen2.5_72B-BF16-lora-sft-1gpu-proxy` |
| Qwen2.5 72B-lora-sft-1gpu-proxy FP8 | `primus_train/megatron_MI455X_qwen2.5_72B-FP8-lora-sft-1gpu-proxy` |
| Qwen3 235B A22B-lora-sft-1gpu-proxy BF16 | `primus_train/megatron_MI455X_qwen3_235B_A22B-BF16-lora-sft-1gpu-proxy` |
| Qwen3 235B A22B-lora-sft-1gpu-proxy FP8 | `primus_train/megatron_MI455X_qwen3_235B_A22B-FP8-lora-sft-1gpu-proxy` |

---

### TorchTitan Backend

You can also check the Primus repository directly for the latest supported configs:

- [MI300X configs](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/torchtitan/configs/MI300X)
- [MI325X configs](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/torchtitan/configs/MI325X)
- [MI355X configs](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/torchtitan/configs/MI355X)

#### MI300X Configs (25)

| Model | Tag |
| --- | --- |
| Deepseek v3 16b BF16 | `primus_train/torchtitan_MI300X_deepseek_v3_16b-BF16-pretrain` |
| Deepseek v3 16b FP8 | `primus_train/torchtitan_MI300X_deepseek_v3_16b-FP8-pretrain` |
| Deepseek v3 236b BF16 | `primus_train/torchtitan_MI300X_deepseek_v3_236b-BF16-pretrain` |
| Deepseek v3 236b FP8 | `primus_train/torchtitan_MI300X_deepseek_v3_236b-FP8-pretrain` |
| Deepseek v3 671b | `primus_train/torchtitan_MI300X_deepseek_v3_671b-pretrain` |
| Gpt oss 120B BF16 | `primus_train/torchtitan_MI300X_gpt_oss_120B-BF16-pretrain` |
| Gpt oss 120B FP8 | `primus_train/torchtitan_MI300X_gpt_oss_120B-FP8-pretrain` |
| Gpt oss 20B BF16 | `primus_train/torchtitan_MI300X_gpt_oss_20B-BF16-pretrain` |
| Gpt oss 20B FP8 | `primus_train/torchtitan_MI300X_gpt_oss_20B-FP8-pretrain` |
| Llama3.1 405B BF16 | `primus_train/torchtitan_MI300X_llama3.1_405B-BF16-pretrain` |
| Llama3.1 405B FP8 | `primus_train/torchtitan_MI300X_llama3.1_405B-FP8-pretrain` |
| Llama3.1 70B BF16 | `primus_train/torchtitan_MI300X_llama3.1_70B-BF16-pretrain` |
| Llama3.1 70B FP8 | `primus_train/torchtitan_MI300X_llama3.1_70B-FP8-pretrain` |
| Llama3.1 8B BF16 | `primus_train/torchtitan_MI300X_llama3.1_8B-BF16-pretrain` |
| Llama3.1 8B FP8 | `primus_train/torchtitan_MI300X_llama3.1_8B-FP8-pretrain` |
| Llama4 17Bx128E BF16 | `primus_train/torchtitan_MI300X_llama4_17Bx128E-BF16-pretrain` |
| Llama4 17Bx128E FP8 | `primus_train/torchtitan_MI300X_llama4_17Bx128E-FP8-pretrain` |
| Llama4 17Bx16E BF16 | `primus_train/torchtitan_MI300X_llama4_17Bx16E-BF16-pretrain` |
| Llama4 17Bx16E FP8 | `primus_train/torchtitan_MI300X_llama4_17Bx16E-FP8-pretrain` |
| Qwen3 0.6B | `primus_train/torchtitan_MI300X_qwen3_0.6B-pretrain` |
| Qwen3 1.7B | `primus_train/torchtitan_MI300X_qwen3_1.7B-pretrain` |
| Qwen3 14B | `primus_train/torchtitan_MI300X_qwen3_14B-pretrain` |
| Qwen3 32B | `primus_train/torchtitan_MI300X_qwen3_32B-pretrain` |
| Qwen3 4B | `primus_train/torchtitan_MI300X_qwen3_4B-pretrain` |
| Qwen3 8B | `primus_train/torchtitan_MI300X_qwen3_8B-pretrain` |

#### MI325X Configs (25)

| Model | Tag |
| --- | --- |
| Deepseek v3 16b BF16 | `primus_train/torchtitan_MI325X_deepseek_v3_16b-BF16-pretrain` |
| Deepseek v3 16b FP8 | `primus_train/torchtitan_MI325X_deepseek_v3_16b-FP8-pretrain` |
| Deepseek v3 236b BF16 | `primus_train/torchtitan_MI325X_deepseek_v3_236b-BF16-pretrain` |
| Deepseek v3 236b FP8 | `primus_train/torchtitan_MI325X_deepseek_v3_236b-FP8-pretrain` |
| Deepseek v3 671b | `primus_train/torchtitan_MI325X_deepseek_v3_671b-pretrain` |
| Gpt oss 120B BF16 | `primus_train/torchtitan_MI325X_gpt_oss_120B-BF16-pretrain` |
| Gpt oss 120B FP8 | `primus_train/torchtitan_MI325X_gpt_oss_120B-FP8-pretrain` |
| Gpt oss 20B BF16 | `primus_train/torchtitan_MI325X_gpt_oss_20B-BF16-pretrain` |
| Gpt oss 20B FP8 | `primus_train/torchtitan_MI325X_gpt_oss_20B-FP8-pretrain` |
| Llama3.1 405B BF16 | `primus_train/torchtitan_MI325X_llama3.1_405B-BF16-pretrain` |
| Llama3.1 405B FP8 | `primus_train/torchtitan_MI325X_llama3.1_405B-FP8-pretrain` |
| Llama3.1 70B BF16 | `primus_train/torchtitan_MI325X_llama3.1_70B-BF16-pretrain` |
| Llama3.1 70B FP8 | `primus_train/torchtitan_MI325X_llama3.1_70B-FP8-pretrain` |
| Llama3.1 8B BF16 | `primus_train/torchtitan_MI325X_llama3.1_8B-BF16-pretrain` |
| Llama3.1 8B FP8 | `primus_train/torchtitan_MI325X_llama3.1_8B-FP8-pretrain` |
| Llama4 17Bx128E BF16 | `primus_train/torchtitan_MI325X_llama4_17Bx128E-BF16-pretrain` |
| Llama4 17Bx128E FP8 | `primus_train/torchtitan_MI325X_llama4_17Bx128E-FP8-pretrain` |
| Llama4 17Bx16E BF16 | `primus_train/torchtitan_MI325X_llama4_17Bx16E-BF16-pretrain` |
| Llama4 17Bx16E FP8 | `primus_train/torchtitan_MI325X_llama4_17Bx16E-FP8-pretrain` |
| Qwen3 0.6B | `primus_train/torchtitan_MI325X_qwen3_0.6B-pretrain` |
| Qwen3 1.7B | `primus_train/torchtitan_MI325X_qwen3_1.7B-pretrain` |
| Qwen3 14B | `primus_train/torchtitan_MI325X_qwen3_14B-pretrain` |
| Qwen3 32B | `primus_train/torchtitan_MI325X_qwen3_32B-pretrain` |
| Qwen3 4B | `primus_train/torchtitan_MI325X_qwen3_4B-pretrain` |
| Qwen3 8B | `primus_train/torchtitan_MI325X_qwen3_8B-pretrain` |

#### MI355X Configs (25)

| Model | Tag |
| --- | --- |
| Deepseek v3 16b BF16 | `primus_train/torchtitan_MI355X_deepseek_v3_16b-BF16-pretrain` |
| Deepseek v3 16b FP8 | `primus_train/torchtitan_MI355X_deepseek_v3_16b-FP8-pretrain` |
| Deepseek v3 236b BF16 | `primus_train/torchtitan_MI355X_deepseek_v3_236b-BF16-pretrain` |
| Deepseek v3 236b FP8 | `primus_train/torchtitan_MI355X_deepseek_v3_236b-FP8-pretrain` |
| Deepseek v3 671b | `primus_train/torchtitan_MI355X_deepseek_v3_671b-pretrain` |
| Gpt oss 120B BF16 | `primus_train/torchtitan_MI355X_gpt_oss_120B-BF16-pretrain` |
| Gpt oss 120B FP8 | `primus_train/torchtitan_MI355X_gpt_oss_120B-FP8-pretrain` |
| Gpt oss 20B BF16 | `primus_train/torchtitan_MI355X_gpt_oss_20B-BF16-pretrain` |
| Gpt oss 20B FP8 | `primus_train/torchtitan_MI355X_gpt_oss_20B-FP8-pretrain` |
| Llama3.1 405B BF16 | `primus_train/torchtitan_MI355X_llama3.1_405B-BF16-pretrain` |
| Llama3.1 405B FP8 | `primus_train/torchtitan_MI355X_llama3.1_405B-FP8-pretrain` |
| Llama3.1 70B BF16 | `primus_train/torchtitan_MI355X_llama3.1_70B-BF16-pretrain` |
| Llama3.1 70B FP8 | `primus_train/torchtitan_MI355X_llama3.1_70B-FP8-pretrain` |
| Llama3.1 8B BF16 | `primus_train/torchtitan_MI355X_llama3.1_8B-BF16-pretrain` |
| Llama3.1 8B FP8 | `primus_train/torchtitan_MI355X_llama3.1_8B-FP8-pretrain` |
| Llama4 17Bx128E BF16 | `primus_train/torchtitan_MI355X_llama4_17Bx128E-BF16-pretrain` |
| Llama4 17Bx128E FP8 | `primus_train/torchtitan_MI355X_llama4_17Bx128E-FP8-pretrain` |
| Llama4 17Bx16E BF16 | `primus_train/torchtitan_MI355X_llama4_17Bx16E-BF16-pretrain` |
| Llama4 17Bx16E FP8 | `primus_train/torchtitan_MI355X_llama4_17Bx16E-FP8-pretrain` |
| Qwen3 0.6B | `primus_train/torchtitan_MI355X_qwen3_0.6B-pretrain` |
| Qwen3 1.7B | `primus_train/torchtitan_MI355X_qwen3_1.7B-pretrain` |
| Qwen3 14B | `primus_train/torchtitan_MI355X_qwen3_14B-pretrain` |
| Qwen3 32B | `primus_train/torchtitan_MI355X_qwen3_32B-pretrain` |
| Qwen3 4B | `primus_train/torchtitan_MI355X_qwen3_4B-pretrain` |
| Qwen3 8B | `primus_train/torchtitan_MI355X_qwen3_8B-pretrain` |

---

### Other Backends

These launchers are not tabulated here. Megatron-Bridge, AutoModel, Diffusion, Recommendation, Vision and
WorldMirror are discovered and runnable through the same `primus_train/` tags; use `madengine discover --tags <backend>`
for the full list, or browse the configs in the Primus repository. MaxText and MaxDiffusion are the
exception: `primus_train` discovery skips them, and they run as `jax-maxtext/maxtext_<DEVICE>_<config>` and
`jax-maxdiffusion/maxdiffusion_<DEVICE>_<config>` instead. See [../jax_maxtext/README.md](../jax_maxtext/README.md).

| Backend | MI300X | MI325X | MI355X | Configs |
| --- | --- | --- | --- | --- |
| Megatron-Bridge | 9 | — | 9 | [`examples/megatron_bridge/configs`](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/megatron_bridge/configs) |
| MaxText ¹ | 25 | 27 | 47 | [`examples/maxtext/configs`](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/maxtext/configs) |
| MaxDiffusion ¹ | 3 | — | 3 | [`examples/maxdiffusion/configs`](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/maxdiffusion/configs) |
| AutoModel | — | — | 24 | [`examples/automodel/configs`](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/automodel/configs) |
| Diffusion | 5 | 5 | 11 | [`examples/diffusion/configs`](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/diffusion/configs) |
| Recommendation | 1 | 1 | 2 | [`examples/recommendation/configs`](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/recommendation/configs) |
| Vision | — | — | 7 | [`examples/vision/configs`](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/vision/configs) |
| WorldMirror | — | — | 4 | [`examples/worldmirror/configs`](https://github.com/AMD-AGI/Primus/tree/release/v26.11/examples/worldmirror/configs) |

¹ Not under `primus_train/`; run via the `jax-maxtext` / `jax-maxdiffusion` tags.

> **Note:** MaxDiffusion and MaxText are JAX backends, AutoModel requires the
> `third_party/Automodel` submodule, Recommendation installs its DLRMv4 dependencies at launch, and
> WorldMirror requires the
> `third_party/HunyuanWorld-Mirror-rocm` submodule plus real datasets (`HYPERSIM_DIR` and the other
> `*_DIR` paths in its README). Vision post-training configs also read their datasets from `*_DIR`
> variables such as `HYPERSIM_DIR`; see the Primus documentation for their prerequisites.
