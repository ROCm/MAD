# vLLM Disaggregated P/D Inference

Scripts to launch **disaggregated prefill/decode (P/D) inference** with vLLM on AMD GPUs over a
Slurm cluster. A **single launcher** (`vllm_disagg.sh`) drives every supported configuration through
two orthogonal axes — the KV-transfer **connector** and the **parallelism** mode — with per-model
flags supplied by a `models.yaml` catalog.

## Architecture at a glance

```
run_xPyD_models.slurm     # sbatch entry: picks nodes, plumbs env, launches the container per node
        │
        ▼
vllm_disagg.sh            # THE launcher: role branching, barrier, proxy, benchmark, cleanup
   ├── parallelism.sh     #   WIDE_EP=0 (TP)  vs  WIDE_EP=1 (wide expert-parallel)
   ├── connectors/rixl.sh #   NixlConnector   (TP, and DeepEP wideEP)
   ├── connectors/moriio.sh #  MoRIIOConnector (MoRI-EP wideEP, and MoRIIO+TP)
   └── models.yaml        #   per-model CLI flags + per-model env overrides
```

Three axes select behavior: the KV-transfer **CONNECTOR**, the **WIDE_EP** parallelism
mode, and (for wideEP only) the all-to-all **EP_BACKEND**, which is validated against the
connector. There are exactly **4 valid combos**; wideEP pairs each connector to its own
backend, so the two cross-pairs are rejected:

| # | `CONNECTOR` | `WIDE_EP` | `EP_BACKEND` | Valid? | What it is |
|---|-------------|-----------|--------------|--------|------------|
| 1 | `rixl`   | `0` (TP)     | —        | ✅ | NIXL + TP (dense, tensor-parallel) |
| 2 | `moriio` | `0` (TP)     | —        | ✅ | MoRIIO + TP (dense, tensor-parallel) |
| 3 | `moriio` | `1` (wideEP) | `mori`   | ✅ | MoRI-EP (wideEP DP+EP, mori all2all) |
| 4 | `rixl`   | `1` (wideEP) | `deepep` | ✅ | DeepEP (wideEP DP+EP, deepep all2all) |
| 5 | `moriio` | `1` (wideEP) | `deepep` | ❌ | cross-pair — aborts |
| 6 | `rixl`   | `1` (wideEP) | `mori`   | ❌ | cross-pair — aborts |

`EP_BACKEND` defaults to the connector's partner (moriio→mori, rixl→deepep), so you rarely
set it explicitly. Legacy flags map on: `RUN_MORI=1` → combo 3, `RUN_DEEPEP=1` → combo 4,
neither → combo 1.

## Supported models

Use these exact `MODEL_NAME` values (defined in `models.yaml` + the slurm allowlists).
The **Combos** column lists which of the 4 valid combos above each model may run in; the
slurm gate rejects any other pairing. Dense models are TP-only; the DeepSeek family,
`GLM-5.1-FP8` and the `GLM-5.3-Flash-*-gfx942` cards are **wideEP-only** (TP is rejected — their
recipes need the wideEP serve path).

| Model | Type | Combos (by #) | Notes |
|-------|------|---------------|-------|
| `amd-Llama-3.3-70B-Instruct-FP8-KV` | dense | 1, 2 (TP) | validated serving (moriio+TP) on the `dsv4` image; the shared image returns incorrect output |
| `Llama-3.1-405B-Instruct-FP8-KV` | dense | 1, 2 (TP) | |
| `Qwen3-32B` | dense | 1, 2 (TP) | validated serving (MoRIIO + TP) |
| `gpt-oss-120b` | MoE | 1, 2 (TP) | |
| `Qwen3-30B-A3B` | MoE | 1, 2 (TP) | needs a co-versioned AITER image (see Caveats) |
| `DeepSeek-V3` | MoE | 3, 4 (wideEP only) | validated serving (moriio+MoRI-EP) |
| `DeepSeek-V3-5layer` | MoE | 3, 4 (wideEP only) | smoke/dev variant |
| `DeepSeek-R1` | MoE | 3, 4 (wideEP only) | needs a co-versioned AITER image (see Caveats) |
| `DeepSeek-V4-Flash-FP8` | MoE | 3 (moriio wideEP) | own image (`dsv4` Dockerfile); MoRI-EP only; submit via `run_wideep.sh` |
| `DeepSeek-V4-Pro-FP8` | MoE | 3 (moriio wideEP) | own image (`dsv4` Dockerfile); MoRI-EP only; submit via `run_wideep.sh` |
| `GLM-5.1-FP8` | MoE + DSA | 3 (moriio wideEP only) | own image (`glmv5.1` Dockerfile); 2P/2D EP16 and 4P/4D EP32 validated on the current pins (NIAH ~93-97%) |
| `GLM-5.3-Flash-FP8-gfx942` | MoE + DSA + KDA | 3 (moriio wideEP only) | gfx942 (MI300X / MI325X); own image (`glmv53flash.gfx942` Dockerfile); 1P/1D EP8, MTP on both legs, FULL_AND_PIECEWISE decode; NIAH 256K / 512K / 750K |
| `GLM-5.3-Flash-MXFP4-gfx942` | MoE + DSA + KDA | 3 (moriio wideEP only) | same image and recipe as the FP8 card; MXFP4 experts as exact FP8 blocks on prefill, 4-bit on decode |
| `Kimi-K3.1-Pro-gfx942` | MoE + DSA + KDA | 2 (moriio TP only) | gfx942 (MI325X); own image (`kimik31pro.gfx942` Dockerfile); TP8 + DCP8 on every leg, MXFP4 experts as int4 per-group-32, prefill prefix-cache retention, sticky routing; run 2P/1D |
| `Kimi-K3.1-Pro-gfx942-dspark` | MoE + DSA + KDA | 2 (moriio TP only) | the K3.1 card plus DSpark speculative decoding on both legs (draft next to the checkpoint) |
| `MiniMax-M3.1-Flash-NVFP4-gfx950` | MoE + sparse attn (MSA) | 2 (moriio TP only) | gfx950 (MI355X); own image (`minimaxm3.gfx950` Dockerfile); **native NVFP4 experts on both legs** (vLLM NVFP4 MoE backend `AITER` = `aiter.ops.moe_nvfp4`, W4A16 via `--quantization-config.moe.activation null`), TP4 per worker, 1P/1D and 1P/2D; see [MiniMax NVFP4 on MI355X](#minimax-m3-nvfp4-on-mi355x-gfx950) |
| `MiniMax-M3-NVFP4-gfx950` | MoE + sparse attn (MSA) | 2 (moriio TP only) | same image; `nvidia/MiniMax-M3-NVFP4` (ModelOpt) on the same native NVFP4 path, Triton attention |

## Prerequisites

- A Slurm cluster with `xP + yD` nodes (minimum 2: `xP=1`, `yD=1`), 8 GPUs/node.
- A Docker image with vLLM + the KV connector(s) + NIC drivers. See **Building the Docker image**.
- Model weights present on all allocated nodes under `/mnt/m2m_nobackup/models_blog/` or
  `/shared_inference/models_blog/` (or set `MODEL_DIR`).
- A shared filesystem for logs.

## Building the Docker image

No public prebuilt image ships — build your own from the fullsource Dockerfile (MoRI +
AITER + vLLM + vllm-router + optional UCX/RIXL/rocSHMEM/DeepEP, from Git pins on an open
ROCm ci_base):

```bash
cd MAD
docker build -t <your-registry>/vllm-disagg:local \
  -f docker/vllm_disagg_inference.ubuntu.amd.Dockerfile .
```

That image serves all connectors for every model in the table above **except**
`GLM-5.1-FP8`, the `GLM-5.3-Flash-*-gfx942` cards, `Kimi-K3.1-Pro-gfx942[-dspark]`, and
`amd-Llama-3.3-70B-Instruct-FP8-KV`, which boots and benchmarks on it but answers incorrectly (see the `dsv4` image
below). `WITH_NIXL=1` (default)
builds every transport (moriio TP/wideEP + rixl NIXL TP + DeepEP wideEP); add
`--build-arg WITH_NIXL=0` for a lean MoRI-EP-only image (moriio + deepep-from-base,
faster build).

`GLM-5.1-FP8` needs its own per-model image, because its vLLM/AITER/MoRI pins differ
from the DeepSeek-V3/R1 stack the shared Dockerfile is pinned to:

```bash
docker build -t <your-registry>/vllm-disagg:glmv5.1 \
  -f docker/vllm_disagg_inference.glmv5.1.ubuntu.amd.Dockerfile .
```

That Dockerfile defaults to `WITH_NIXL=0` (MoRI-EP only, which is all GLM-5.1 uses) and
its `VLLM_REF` is a hard requirement, not a preference — MAD ships no runtime patchers
for model fixes (the only patches are the two temporary, non-fatal KV-offload ones under
`KV_OFFLOAD` below), so every GLM DSA fix has to be in-source in that image. Add a
`vllm_disagg_inference.<model>.ubuntu.amd.Dockerfile` per future model that needs its
own pins rather than repinning the shared one.

`DeepSeek-V4-Flash-FP8` / `DeepSeek-V4-Pro-FP8` need their own image for the same
reason, and follow the same per-model naming:

```bash
docker build -t <your-registry>/vllm-disagg:dsv4 \
  -f docker/vllm_disagg_gfx942_inference.dsv4.ubuntu.amd.Dockerfile .
```

The DSV4 source patches are applied at image build, so nothing patches at job
start; `connectors/moriio.sh` only checks that `/app/versions.txt` carries
`DSV4_PATCHES_BAKED=`.

The same image is the one to use for `amd-Llama-3.3-70B-Instruct-FP8-KV` on
moriio + TP. On its newer vLLM, Llama answers the smoke curl correctly at
2P/2D, where the shared image returns repetitive, off-topic text. Submit it the
usual way, pointing at that image:

```bash
export DOCKER_IMAGE_NAME=<your-registry>/vllm-disagg:dsv4
export CONNECTOR=moriio WIDE_EP=0 MODEL_NAME=amd-Llama-3.3-70B-Instruct-FP8-KV
```

### Launching DSV4 jobs

DSV4 submits through `./run_wideep.sh <bench> <model> <topology>`, which
derives every dependent knob from those three arguments. Set the image with
`DOCKER_IMAGE_NAME` or `--image`:

```bash
cd MAD/scripts/vllm_dissag
export DOCKER_IMAGE_NAME=<your-registry>/vllm-disagg:dsv4

# curl + NIAH ladder + concurrency sweep in one allocation (the usual first run)
./run_wideep.sh validate dsv4fls ep16

# a single bench
./run_wideep.sh niah  dsv4pro 2p2d
./run_wideep.sh smoke dsv4fls 1p1d

# print the sbatch line without submitting
./run_wideep.sh validate dsv4fls ep32 --dry-run
```

`dsv4fls` / `dsv4pro` are shorthand for the two `MODEL_NAME` values; topology is
`xPyD` (`2p2d`) or an EP width (`ep16`, `ep32`). Useful flags: `--time HH:MM:SS`,
`--exclude <nodelist>`, `--after JOBID` to queue behind a running job. Site
settings come from the environment: `PARTITION`, `ACCOUNT`, `QOS`.

Prompt defaults are handled per model and should not be set by hand — the Flash
NIAH branch primes the answer stem (`NIAH_LIST_PRIME=1.`) and the Pro branch runs
unprimed. The MoRI dispatch trim and `DSV4_ENABLE_HMA=0` are hardcoded and cannot be overridden.

`GLM-5.3-Flash-FP8-gfx942` and `GLM-5.3-Flash-MXFP4-gfx942` (MI300X / MI325X, gfx942) share their own
image. Its vLLM, AITER and vllm-router come from `glm53-flash-gfx942*` fork branches that carry every
GLM-5.3 fix in-source; the build fails if one is missing:

```bash
docker build --ulimit nofile=1048576:1048576 -t <your-registry>/vllm-disagg:glmv53flash-gfx942 \
  -f docker/vllm_disagg_inference.glmv53flash.gfx942.ubuntu.amd.Dockerfile .
```

Their `models.yaml` entries run MoRIIO in READ mode (`MORIIO_READ_MODE=1`, an opt-in in
`connectors/moriio.sh`), MTP on both legs, and route both legs with `consistent_hash`
(`ROUTER_PREFILL_POLICY` / `ROUTER_DECODE_POLICY`, also opt-ins; the default is `round_robin`,
and both can be overridden at submit time) so an agentic session stays on one DP rank and hits its prefix cache; aiperf
sends the session header the router keys on via `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID`.
`..._long_context` runs 256K/1K and 512K/1K at c=1 and c=8 with per-shape warm-ups. The checkpoint
directory is `GLM-5.3-Flash-FP8`, not the recipe key: the `models.json` cards set
`MODEL_WEIGHTS_NAME=GLM-5.3-Flash-FP8`, and a direct `sbatch` must export it too. On MI325X (Broadcom NICs) submit with `MORI_RDMA_DEVICES` and
`NCCL_IB_HCA` set to `rdma0,...,rdma7` and `MORI_SOCKET_IFNAME=eno0` (not validated on these cards). The harness
defaults match ConnectX-7 hosts.
Short prompts (under ~2K tokens) need vLLM `6a0cb9395797` or later on the fork branch: earlier pins zeroed the decode
leg's freshly allocated KV blocks after the MoRIIO READ had already filled them, so short requests looped or
answered wrongly. Long-context results are unchanged.

`GLM-5.3-Flash-MXFP4-gfx942` serves the AMD Quark MXFP4 checkpoint (`MODEL_WEIGHTS_NAME=GLM-5.3-Flash-MXFP4`)
with the FP8 card's flags. gfx942 has no FP4 matrix math, so every MXFP4 expert converts exactly to FP8 128x128
blocks at load: prefill runs routed and shared experts on the FP8 block paths, and decode keeps the routed experts
4-bit (FlyDSL W4A16, exact e2m1 decode), which leaves more KV cache per GPU. The prefill-only switch goes through
`PREFILL_EXTRA_ENV` (with `DECODE_EXTRA_ENV`, a per-leg `KEY=VAL ...` opt-in in `connectors/moriio.sh`).

`Kimi-K3.1-Pro-gfx942[-dspark]` (gfx942) use their own image too:

```bash
docker build --ulimit nofile=1048576:1048576 -t <your-registry>/vllm-disagg:kimik31pro-gfx942 \
  -f docker/vllm_disagg_inference.kimik31pro.gfx942.ubuntu.amd.Dockerfile .
```

It is the vLLM ROCm nightly with the Kimi K3.1 model split (vllm-project/vllm#66027) as a Python overlay, the gfx942
K3.1 AITER build (fnuz `fp8_dsv32_mla` sparse MLA), two inline vLLM patches (`fp8_ds_mla` on gfx942; DSpark draft
workspace lane) and vllm-router with vllm-project/router#540 (`VLLM_ROUTER_SLL_OVERFLOW_DELTA`). The build fails if a
patch anchor or marker is missing. The checkpoint is `moonshotai/Kimi-K3.1-Pro`; the cards set
`MODEL_WEIGHTS_NAME=Kimi-K3.1-Pro`, and the DSpark card expects `Inferact/Kimi-K3.1-Pro-DSpark-preview` at
`<checkpoint>-DSpark-preview`. Weights load through mmap page faults, so warm the page cache on every node first
(`cat <checkpoint>/*.safetensors > /dev/null`): from a cold cache loading exceeds `LOG_WAIT_TIMEOUT_SECONDS`.
On Broadcom Thor2 NICs also export `MORI_IB_GID_INDEX=3 NCCL_IB_GID_INDEX=3`.

Then `export DOCKER_IMAGE_NAME=<tag>` (or a published image) before submitting. The slurm
`docker pull`s the image on every node, so a local-only tag must be pushed to a registry the nodes
can reach.

## MiniMax-M3 NVFP4 on MI355X (gfx950)

`MiniMax-M3.1-Flash` ships its routed experts as **NVFP4** (ModelOpt MXFP8 checkpoint with NVFP4-pack experts, trained with per-token NVFP4 QAT), and `nvidia/MiniMax-M3-NVFP4` is a ModelOpt MIXED_PRECISION NVFP4 export.

**How the cards serve them.** Both cards keep the checkpoint's NVFP4 experts on **both** legs and run them on vLLM's NVFP4 MoE backend `AITER` (`AiterNvFp4Experts` → AITER `moe_nvfp4`, vllm-project/vllm#73444), selected by `--quantization-config.moe.activation null` (W4A16; without it vLLM runs per-token NVFP4 W4A4 emulation):
- the e2m1 codes and E4M3 block-16 scales are decoded exactly in registers (`v_cvt_scalef32_pk_f16_fp4`), with the per-tensor scale in the fp32 epilogue
- the f16 MFMA takes bf16→f16 activations (activations are not quantized)
- no `--quantization-config.moe <format>` is passed, so nothing is re-quantized
- attention, dense layers and the shared expert stay MXFP8 (native on gfx950)
- the MiniMax glue runs its fused decode op and SP prefill on these experts (bf16 rows into `moe_nvfp4`)
- Flash uses the NVFP4 KV cache + NVFP4 indexer cache (2.4× the KV of FP8); M3 keeps FP8 KV (Triton attention)

**Why not convert to MXFP4.** NVFP4 block scales are not powers of two, so NVFP4 → MXFP4 is a second 4-bit quantization (≈ 11% added weight error vs ≈ 2% for MXFP8).

**Full report:** [docs/MiniMax-NVFP4-MI355X.md](docs/MiniMax-NVFP4-MI355X.md) has the theory, kernel, architecture, all accuracy and performance results, the comparison with Quark MXFP4, and lessons learned.

### Image
`docker/vllm_disagg_inference.minimaxm3.gfx950.ubuntu.amd.Dockerfile`:
- base `vllm/vllm-openai-rocm:nightly` (pinned digest; vLLM 44d15cc43d, AITER 0.1.31.post1 with `moe_nvfp4`)
- plus the Python-only commits of `raviguptaamd/vllm@aiter-nvfp4-w4a16` (cc7d343f53):
  - vllm-project/vllm#73444 (unchanged): `NvFp4MoeBackend.AITER` in the NVFP4 MoE oracle, MiniMax glue fused decode on it
  - follow-up: ModelOpt NVFP4 (M3) honors `moe.activation null`; glue SP prefill on NVFP4 experts (bf16 rows)
- plus the `vllm-router` binary

The build checks that the base vLLM commit matches and that the fork changed no compiled sources, and it verifies the NVFP4 path.
```bash
docker build -t <your-registry>/vllm-disagg:minimaxm3-gfx950 \
  -f docker/vllm_disagg_inference.minimaxm3.gfx950.ubuntu.amd.Dockerfile .
# optional GPU check inside the image (MI355X):
docker run --rm --device /dev/kfd --device /dev/dri --group-add video <image> \
  bash -c "pip install -q pytest && cd /app/vllm-tests && python3 -m pytest -q quantization/test_gfx950_moe.py"
```

### Run
```bash
# 1P/1D (2 nodes); weights at <root>/MiniMax-M3.1-Flash (MODEL_WEIGHTS_NAME)
DOCKER_IMAGE_NAME=<image> MODEL_NAME=MiniMax-M3.1-Flash-NVFP4-gfx950 MODEL_WEIGHTS_NAME=MiniMax-M3.1-Flash \
  CONNECTOR=moriio WIDE_EP=0 xP=1 yD=1 sbatch -N 2 -n 2 run_xPyD_models.slurm
# Long prompts (~100K) are prefill-bound: 2P/1D (xP=2, -N 3 -n 3) doubles 1P/1D throughput and cuts TTFT ~3x.
# 1P/2D for decode-bound (short-prompt) traffic: yD=2, -N 3 -n 3.
# M3: MODEL_NAME=MiniMax-M3-NVFP4-gfx950 MODEL_WEIGHTS_NAME=MiniMax-M3-NVFP4
```

### Recipe notes
- **TP4 per worker:** 4 KV heads, so TP8 stores every KV head twice; decode context parallelism is not available for MiniMax sparse attention in vLLM.
- **Do not set `VLLM_KV_CACHE_LAYOUT=BLHNC`.** With MoRIIO it corrupts the transferred KV above the 2,048-token sparse window and poisons the decode prefix cache. MoRIIO selects LBHNC itself, and `connectors/moriio.sh` unsets BLHNC for MiniMax.
- **`GPU_MEMORY_UTILIZATION` 0.6:** on hosts without GPU peer memory, MoRIIO RDMA registers the KV pool through dma-buf, which costs device memory roughly proportional to the pool; 0.9 runs out of memory under load.
- **RDMA is rail-matched:** rank i ↔ rank i, so prefill and decode both use GPUs 0–3.
- **Clusters whose docker authz rejects `--privileged`:** set `DOCKER_PRIVILEGED=0`.

### Validated results: native NVFP4 recipe (this card: glue + SP, NVFP4 KV for Flash, prefill chunks 16384, gmu 0.6, prefix caching off)

| Flash | Users | Total tok/s | TTFT med | TPOT med |
|---|---|---|---|---|
| 1P/1D (8 GPUs), 100K in / 1K out | 8 / 16 / 32 | 30,897 / 34,266 / 34,921 | 17.6 / 40.5 / 86.2 s | 5.1 ms |
| 1P/1D (8 GPUs), 8K in / 1K out | 8 / 16 / 32 | 10,000 / 15,587 / 24,316 | 0.32 / 0.32 / 0.57 s | 6.5 / 8.2 / 10.1 ms |
| 2P/1D (12 GPUs), 100K in / 1K out | 8 / 16 / 32 | 54,395 / 66,265 / 68,174 | 5.2 / 16.4 / 38.8 s | 6.2–6.4 ms |
| M3 1P/1D (8 GPUs, FP8 KV), 8K in / 1K out | 8 / 16 / 32 | 9,604 / 15,073 / 23,378 | 0.35–0.56 s | 6.7 / 8.4 / 10.3 ms |

- GSM8K through the router: Flash 95.75 (1P/1D), 95.45 (2P/1D); M3 95.38. All paired-equal to the single engine.
- NIAH (~100K tokens, 8 concurrent users): 100% for every configuration.

### This card's image (vLLM 44d15cc43d + #73444 + follow-up), Flash, NVFP4 KV, prefix caching off

| Flash | Users | Total tok/s | TPOT med |
|---|---|---|---|
| 1P/1D (8 GPUs), 100K in / 1K out | 8 / 32 | 33,047 / 35,040 | 5.1 ms |
| 1P/1D (8 GPUs), 8K in / 1K out | 8 / 32 | 9,941 / 24,405 | — |
| single engine TP4 (4 GPUs), 100K in / 1K out | 8 / 32 | 26,636 / 31,327 | — |
| single engine TP4 (4 GPUs), 8K in / 1K out | 8 / 32 | 8,738 / 16,898 | — |

- GSM8K through the 1P/1D router: 95.83 (paired vs the fork-image 1P/1D p = 0.85).
- Single engine TP4, FP8 KV: Flash 95.98 (p = 0.57), M3 94.62 (p = 0.43). 295 vLLM unit tests pass on MI355X.
- Layer level (E=128, top-4, H=6144, I=768, CUDA graphs): AITER W4A16 15 / 42 / 168 / 471 µs at M = 1 / 8 / 128 / 2048, vs the per-token NVFP4 W4A4 emulation default at 124 / 252 / 730 / 1073 µs (2.3–8.1×).
- The validated-results table above (16 users, 2P/1D, M3) was measured with the previous fork image, which has the same backend, kernels and glue paths. Where this image ran the same rows, it matches or beats it: within 1% everywhere, except +7% at 100K with 8 users.

### Earlier validation (MI355X, vLLM a7969e711d + fork, TP4, FP8 KV)

| | Native NVFP4 (this card) | AMD Quark MXFP4 |
|---|---|---|
| M3.1-Flash AIME26 (4 × 16 × 30, paired) | 92.76 | 92.14 |
| M3 AIME26 (4 × 16 × 30, paired) | **85.94** | 79.17 (−6.8 pp, p = 0.001) |
| M3.1-Flash GSM8K: single engine / cross-node 1P1D / 1P2D | 95.60 / 95.45 / 95.98 | — |
| M3.1-Flash NIAH (single needle, 0–100% depth), to ~966K tokens | 100% | — |
| M3.1-Flash 1k/1k out tok/s at c128: 1P1D / 1P2D (TPOT ms) | 6,788 (17.2) / 8,899 (12.8) | — |

## Quick start

```bash
git clone https://github.com/ROCm/MAD.git
cd MAD/scripts/vllm_dissag
export DOCKER_IMAGE_NAME=<image>

# rixl + TP (the default if no axis/flags are set)
export MODEL_NAME=Qwen3-32B xP=1 yD=1
sbatch -N 2 -n 2 --nodelist=<node0,node1> run_xPyD_models.slurm
```

## Run modes — examples

Drive the launcher with the axes (`CONNECTOR` / `WIDE_EP` / `EP_BACKEND`) or the legacy
`RUN_MORI` / `RUN_DEEPEP` flags — both resolve to the same `vllm_disagg.sh`.

```bash
# rixl + TP (NixlConnector, dense)
export CONNECTOR=rixl WIDE_EP=0            # = default if unset

# moriio + TP (MoRIIO KV transfer, no expert-parallel)
export CONNECTOR=moriio WIDE_EP=0

# MoRI-EP wide expert-parallel        (legacy: RUN_MORI=1)
export CONNECTOR=moriio WIDE_EP=1          # EP_BACKEND defaults to mori

# DeepEP wide expert-parallel         (legacy: RUN_DEEPEP=1)
export CONNECTOR=rixl WIDE_EP=1 EP_BACKEND=deepep
```

Each followed by:
```bash
export MODEL_NAME=<model> xP=<prefill_nodes> yD=<decode_nodes>
sbatch -N $((xP+yD)) -n $((xP+yD)) --nodelist=<nodes> run_xPyD_models.slurm
```

### Tiered prefix caching (`KV_OFFLOAD`)

An orthogonal overlay that attaches a CPU-RAM KV tier (GPU KV → host, for prefix reuse)
*on top of* the disagg P/D connector, by composing both via vLLM's `MultiConnector`. Two
independent axes: the tier topology (`KV_OFFLOAD`) and the CPU-tier backend
(`OFFLOAD_BACKEND`).

| Variable | Default | Description |
|----------|---------|-------------|
| `KV_OFFLOAD` | `none` | `none` (off) \| `cpu` (CPU-RAM tier) \| `fs` (CPU-RAM + filesystem tier) |
| `OFFLOAD_BACKEND` | `OffloadingConnector` | `OffloadingConnector` (alias `native`) \| `SimpleCPUOffloadConnector` \| `LMCacheConnectorV1` (alias `lmcache`) |
| `OFFLOAD_CPU_BYTES_PER_NODE` | `107374182400` (100 GiB) | **Single CPU-tier budget for all backends**: total host RAM for KV offload **per node** (bytes). The connector derives the per-rank (native) / per-worker (lmcache) value from this + node topology, so one budget means the same node footprint across native TP, native EP, and lmcache. See the conversion note in `connectors/offloading.inc.sh`. |
| `OFFLOAD_DISK_PATH` | (unset) | required for `KV_OFFLOAD=fs`: base dir for the fs tier (NVMe or NFS, node-accessible). A per-host subdir is appended. |
| `KV_CACHE_MEMORY_BYTES` | per-model (`models.yaml`) | Per-GPU HBM KV-cache cap in bytes, passed as `--kv-cache-memory-bytes` (also skips the boot profiling forward). Set it explicitly with offloading: a cap makes blocks evict into the CPU tier, and an uncapped KV pool can make the connector's extra KV-registration pass exceed the init timeout. |
| `LMCACHE_MAX_LOCAL_DISK_SIZE` | `0.0` | `LMCacheConnectorV1` only: **per-worker** fs tier in GB |
| `FORCE_FRESH_IMAGE` | `0` | Set to `1` to `docker pull` the image on every node and abort if the pull fails (never run a stale cached image). |
| `DISABLE_HOST_RDMA_MOUNTS` | `0` | Set to `1` to skip host rdma-core bind-mounts (use when host and container rdma-core ABI versions differ). |
| `MORIIO_READ_MODE` | `0` | MoRIIO only: set to `1` for READ mode (decode pulls KV from prefill instead of prefill pushing). |

**Backend choice.** `OffloadingConnector` (native, default) is the general-purpose backend
and supports the fs tier via `TieringOffloadingSpec`. `SimpleCPUOffloadConnector` is a
lighter hash-driven CPU-only alternative (no fs tier). `LMCacheConnectorV1` (lmcache) is best
for prefix-heavy workloads and supports the fs tier, using the `lmcache` package bundled in
vLLM ROCm images v0.33.0 and later; it works under both rixl and MoRIIO. The `fs` tier is supported
by `OffloadingConnector` and `LMCacheConnectorV1` only, not `SimpleCPUOffloadConnector`.

Env for each recipe (submit with the same `MODEL_NAME`/`xP`/`yD`/`sbatch` command as above):

```bash
# Common to all offload runs
export BENCHMARK_SCRIPT=multiturn
export PROXY_TYPE=vllm_router ROUTER_BINARY=<path>/vllm-router
export GPU_MEMORY_UTILIZATION=0.8
export KV_CACHE_MEMORY_BYTES=25000000000          # per-GPU HBM KV cap so blocks evict into the CPU tier
export OFFLOAD_CPU_BYTES_PER_NODE=644245094400    # 600 GiB/node; connector splits per rank/worker
export CLEAN_STALE_JIT_LOCKS=1

# ── native · CPU tier (moriio wideEP, DSV3) ──────────────────────────────────
export CONNECTOR=moriio WIDE_EP=1 VLLM_ROCM_USE_AITER_MLA=1
export KV_OFFLOAD=cpu OFFLOAD_BACKEND=OffloadingConnector

# ── native · CPU tier (rixl TP, gpt-oss-120b) ────────────────────────────────
export CONNECTOR=rixl WIDE_EP=0
export KV_OFFLOAD=cpu OFFLOAD_BACKEND=OffloadingConnector

# ── native · CPU tier (moriio TP, gpt-oss-120b) ──────────────────────────────
export CONNECTOR=moriio WIDE_EP=0
export MORIIO_READ_MODE=1                         # gpt-oss has sliding-window attn; WRITE unsupported
export KV_OFFLOAD=cpu OFFLOAD_BACKEND=OffloadingConnector

# ── native · CPU + fs tier ───────────────────────────────────────────────────
export KV_OFFLOAD=fs OFFLOAD_BACKEND=OffloadingConnector
export OFFLOAD_DISK_PATH=/mnt/kv_offload          # node-accessible storage (NVMe or NFS)

# ── lmcache · CPU (+ optional fs) tier (rixl or moriio) ──────────────────────
export KV_OFFLOAD=cpu OFFLOAD_BACKEND=LMCacheConnectorV1
export PYTHONHASHSEED=0                           # fixed + identical across all vLLM procs, else lookups miss
export DISABLE_HOST_RDMA_MOUNTS=1                 # if host rdma-core ABI differs from container
```

When `KV_OFFLOAD!=none` the launcher forces `--enable-prefix-caching` (offloading is
meaningless without it). Pair it with a small `--kv-cache-memory-bytes` cap so HBM KV
actually evicts into the CPU tier. These recipes assume a `vllm/vllm-openai-rocm` image at
v0.33.0 or later (release or nightly, as in `docker/pyt_vllm.ubuntu.amd.Dockerfile`), which
ships `OffloadingConnector`, `SimpleCPUOffloadConnector`, `MultiConnector` and `lmcache`; no
custom image is needed.

LMCache (`lmcache`) CPU and fs tiers are validated on the cluster with both `CONNECTOR=rixl` and
`CONNECTOR=moriio`, alongside the native backend. Under moriio, LMCache relies on the temporary
device-binding patch below.

`CONNECTOR=moriio` + TP (`WIDE_EP=0`) with `KV_OFFLOAD` is newly wired and not yet validated end-to-end.
`LMCACHE_MAX_LOCAL_CPU_SIZE` (GB/worker), if set explicitly, still overrides the value derived from
`OFFLOAD_CPU_BYTES_PER_NODE`.

**Temporary runtime patches** (`connectors/moriio.sh`, applied per worker at launch, idempotent).
Each is non-fatal: if its anchor is missing (image already has the fix) it logs
`WARN: patch could not be applied ... continuing without it` and the launch proceeds. Remove each
once the images you use ship the upstream fix:

| Patch | Upstream PR | Already in |
|---|---|---|
| MoRIIO sideline fix (MultiConnector + offload; WRITE-mode requests stranded in `WAITING_FOR_REMOTE_KVS`) | [vLLM #57705](https://github.com/vllm-project/vllm/pull/57705), merged 2026-10-12 | vLLM v0.33.0 and later (and nightlies from 0.32.1rc1.dev361 on), so the patch logs a no-op on supported images |
| LMCache device-binding fix (`local_worker_id` -> `torch.cuda.current_device()`; every DP rank otherwise binds GPU 0) | [LMCache #5501](https://github.com/LMCache/LMCache/pull/5501), merged 2026-10-07 | LMCache v0.5.6 and later. vLLM v0.33.0 images still bundle LMCache 0.5.3, so they need it |
| LMCache MLA broadcast device fix (retrieve broadcast copied KV chunks to `cuda:{worker_id}`, which is GPU 0 on every DP rank; non-DP0 ranks GPU-fault at the first LMCache hit under DP) | [LMCache #6109](https://github.com/LMCache/LMCache/pull/6109) (open), which supersedes the stale [#5515](https://github.com/LMCache/LMCache/pull/5515) | No release yet: still present in v0.5.6 and v0.5.7rc2 |

The MLA broadcast fix only matters when `save_only_first_rank` is on (default for MLA models) and DP > 1.
Setting `LMCACHE_EXTRA_CONFIG='{"save_only_first_rank":false}'` also avoids it, as it skips that path.

**Multi-node roles (e.g. 2P2D EP16).** Each role is one DP group spanning its nodes; only the master
registers with the router, and the router dispatches to every DP rank of the registered `dp_size`
([vllm-project/router #386](https://github.com/vllm-project/router/pull/386)). For the MoRI-IO
connector to reach DP ranks on the child nodes, the launcher gives every node's connector config the
peer role's node IPs (`remote_hosts`, DP-rank order) and `remote_dp_size_local` (GPUs per node); the
connector copies them into each request when the router sends none
([vLLM #65098](https://github.com/vllm-project/vllm/pull/65098), merged 2026-11-14). This needs a
vLLM image with that PR (`vllm/vllm-openai-rocm:nightly` from 2026-11-15 on). Older images cannot
serve child-node ranks and the request hangs on the KV handshake. A stock `vllm-router` works; no
router flags or runtime patch are involved. `MORIIO_CONFIG_PEER_HOSTS=0` drops the keys. READ mode
is unsupported for multi-node roles (the connector's READ handshake ignores per-node hosts).

**Router policy.** For MoRI-IO the router's prefill policy defaults to `cache_aware` when the engines run with
prefix caching (KV offload, `ENABLE_PREFIX_CACHING=1` or the agentic benchmark) and to `round_robin` otherwise,
since a returning conversation gains nothing from landing on the same rank without a prefix cache. Global and
decode policies stay `round_robin`; override with `ROUTER_PREFILL_POLICY`, `ROUTER_POLICY`, `ROUTER_DECODE_POLICY`.
With [vllm-project/router #386](https://github.com/vllm-project/router/pull/386) (v0.1.17+) each DP rank is
its own worker, so a conversation's next turn returns to the rank that holds its prefix KV; the decode
leg is pinned to the prefill rank. This needs a router with #386: an older router sees one worker per
role and the policy has no effect. On 1P1D EP8/DP8 (DeepSeek-V3, 64 prompts) `cache_aware` gave a 94%
prefill cache hit against 41% for `round_robin`. NIXL (`rixl.sh`) honours the same variables but keeps
`round_robin` as its default.

The router discovery port defaults to 31367 (`MORI_PROXY_PING_PORT`), below the ephemeral range,
because the router starts after the vLLM servers and a random vLLM listener can otherwise take the
port. If the router cannot bind it, or prefill and decode do not register in time, the launcher
aborts the run instead of benchmarking into 503s.

### Back-compat

| Legacy flag | Resolves to |
|-------------|-------------|
| `RUN_MORI=1` | `CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori` |
| `RUN_DEEPEP=1` | `CONNECTOR=rixl WIDE_EP=1 EP_BACKEND=deepep` |
| neither | `CONNECTOR=rixl WIDE_EP=0` |

Setting both `RUN_MORI=1` and `RUN_DEEPEP=1` exits with an error.

## Adding a new model (no launcher edits)

1. Add an entry to `models.yaml`:
   ```yaml
   My-Model-Name:
     env:                                 # optional per-model ENV overrides
       VLLM_ROCM_USE_AITER: "1"
     prefill:
       tp: "--tensor-parallel-size 8 --kv-cache-dtype fp8"
       dp: ""                             # wideEP-only flags (omit if N/A)
     decode:
       tp: "--tensor-parallel-size 8 --kv-cache-dtype fp8"
       dp: ""
   ```
   - `WIDE_EP` selects the `tp` vs `dp` sub-block per role. Composed string =
     `base_flags + <mode>_flags + <role>.<mode> + experimental_flags`.
   - **Do NOT** put connector/transfer or parallelism *degree* flags
     (`--data-parallel-size`, `--enable-expert-parallel`, `--all2all-backend`, kv-transfer-config)
     in the yaml — the launcher/connector owns those. The yaml holds model-tuning flags + `env:`.
2. Add the name to `VALID_MODELS` in `run_xPyD_models.slurm` (plus `MORI_EP_VALID_MODELS` /
   `DEEPEP_VALID_MODELS` if it should run wideEP).
3. Ensure weights exist on all nodes.

### Per-model ENV layering

Env precedence (lowest → highest): connector default → `models.yaml` `env:` block → submit-time
`-e VAR=...`. So a model can override a connector default (e.g. a `MORI_*` knob) without editing any
script, and a per-run/per-cluster `-e` still wins.

**GPU_MEMORY_UTILIZATION**: If not set in yaml or submit-time, the launcher defaults to **0.70** at
EP≥32 (to accommodate MoRI buffer scaling at high EP width) and **0.8** otherwise. Models needing
topology-dependent values should omit this key from yaml and rely on the fallback; models needing a
static override can specify it in their `env:` block.

## Node topology (all modes)

```
Node 0          -> Prefill MASTER + Proxy (co-located)
Nodes 1..xP-1   -> Prefill CHILD (if xP > 1, wideEP)
Node xP         -> Decode MASTER
Nodes xP+1..end -> Decode CHILD (if yD > 1, wideEP)
```

`num_nodes = xP + yD`. The proxy/router is co-located on the prefill master (Node 0), CPU-only, on a
separate port from the vLLM server.

**Port defaults by connector:**

| Connector | vLLM server port | Proxy port |
|-----------|------------------|------------|
| `rixl` (TP or DeepEP) | 2584 | `ROUTER_PORT` (30000 default) |
| `moriio` (MoRI-EP or TP) | 20005 | `ROUTER_PORT` (30000) with the default vllm_router; 10001 with `PROXY_TYPE=moriio_toy` |

## Proxy options

`PROXY_TYPE`: `vllm_router` (default, Rust load balancer) or the connector's toy proxy
(`toy_proxy` for rixl, `moriio_toy` for moriio) for local testing.

`ROUTER_BINARY` (both connectors): path to the `vllm-router` binary. Images that bake the
router ship it on `PATH`, so this can be left unset. Runtime-only images that do NOT ship a
router (e.g. the mori121 MoRI-EP image) require `ROUTER_BINARY=<path>` — point it at a built
`vllm-router` on a shared mount. If unset and none is on `PATH`, the launcher aborts with a
clear error.

## Validation status (image capability)

The consolidated launcher assembles correct argv for all 4 combos (offline gates in `tests/`),
but each combo also needs the connector's transport built into the image:

| Combo | Live-validated | Image requirement |
|-------|----------------|-------------------|
| moriio + TP | ✅ | MoRI (`dsv4` image for Llama-3.3-70B; the mori121 image answers incorrectly) |
| moriio + wideEP (mori) | ✅ 1P/1D + 2P/2D | MoRI (mori121 image) |
| rixl + TP | needs a NIXL-validated image | NixlConnector + working NCCL TP path |
| rixl + wideEP (deepep) | needs a DeepEP-validated image | DeepEP all2all kernels |

The `mori_ep_fullsource` Dockerfile builds the MoRI stack; rixl/DeepEP combos need an image
where those transports are validated (e.g. develop's `vllm_disagg_inference` for NIXL).

## DeepEP options (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `PREFILL_DEEPEP_BACKEND` | `deepep_high_throughput` | prefill all2all backend |
| `DECODE_DEEPEP_BACKEND` | `deepep_low_latency` | decode all2all backend |
| `ENABLE_DBO` | `false` | dual-batch overlap |
| `DBO_COMM_SMS` | (vLLM default) | DBO comm SMs override |
| `ENABLE_PROFILING` | `false` | profiling |

## Benchmark configuration (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `BENCHMARK_ITR` | `1` | iterations |
| `BENCHMARK_CON` | `8 16 32 64 128 256 512` | concurrency levels |
| `BENCHMARK_COMBINATIONS` | `1024/1024 8192/1024 1024/8192` | ISL/OSL pairs |

Parse a results log:
```bash
python3 benchmark_parser.py <log_path>/benchmark_XXX_CONCURRENCY.log
```

### Long-context retrieval (NIAH)

`benchmark_niah.{sh,py}` run a needle-in-a-haystack retrieval sweep (adapted from
vllm-project/vllm#47042): animal names are planted in filler text across growing context
lengths and the model is scored on how many it retrieves. Select it in place of the throughput
sweep via the launcher's benchmark hook:

```bash
export BENCHMARK_SCRIPT=niah
export NIAH_WORDS="2000,8000,20000,35000"     # context sizes (words); optional
```

Or run `benchmark_niah.py` standalone against any live OpenAI-compatible endpoint
(`NIAH_URL`, `NIAH_MODEL`).

## Agentic Replay Benchmark

The agentic replay benchmark replays real Claude Code agentic coding traces using the `inferencex-agentx-mvp` scenario from [SemiAnalysisAI aiperf](https://github.com/SemiAnalysisAI/aiperf), driven against the vLLM router/proxy. This workload is highly prefix-repetitive (each turn re-sends the accumulated context), so it exercises the vLLM prefix cache and reports a **measured** `gpu_cache_hit_rate` alongside the dataset's theoretical ceiling. It shares the endpoint-agnostic harness (`scripts/common/agentic_lib.sh` + the AgentX suite driver) with the [sglang integration](../sglang_disagg/README.MD#agentic-replay-benchmark).

> **New to AgentX? Start here:** [scripts/common/agentx/README.md](../common/agentx/README.md) has the onboarding path, config schema, and copy-paste [examples](../common/agentx/README.md#examples); [HOW_IT_WORKS.md](../common/agentx/HOW_IT_WORKS.md) explains the replay mechanism.

It is a drop-in alternative to the default `benchmark_xPyD.sh` concurrency sweep, selected via `BENCHMARK_SCRIPT=agentic`. No GitHub Actions / CI is involved — it runs through the same `run_xPyD_models.slurm` entrypoint as the other benchmarks.

> **Breaking change:** the legacy `AGENTIC` env shorthand has been removed. Use `BENCHMARK_SCRIPT=agentic` instead.

The validated agentic configurations are declared as first-class, `agentic`-tagged `models.json` entries. Discover them with:

```bash
madengine run --tags agentic
```

#### Validated agentic configurations

| Backend | Model | Connector | Entry Name |
|---------|-------|-----------|------------|
| sglang | Qwen3-32B | mori_io | `pyt_sglang_disagg_mori_io_agentic_qwen3-32b` |
| sglang | DeepSeek-V3 | mori_dp | `pyt_sglang_disagg_mori_dp_agentic_deepseek-v3` |
| vllm | DeepSeek-V3 | mori | `pyt_vllm_disagg_mori_agentic_deepseek-v3` |
| vllm | DeepSeek-V3-5layer | mori | `pyt_vllm_disagg_mori_agentic_deepseek-v3-5layer` |
| vllm | GLM-5.3-Flash-FP8-gfx942 | mori | `pyt_vllm_disagg_mori_agentic_glm-5.3-flash-fp8_gfx942` (conformance_256k) |
| vllm | GLM-5.3-Flash-FP8-gfx942 | mori | `pyt_vllm_disagg_mori_agentic_glm-5.3-flash-fp8_gfx942_512k` (conformance_512k) |
| vllm | GLM-5.3-Flash-MXFP4-gfx942 | mori | `pyt_vllm_disagg_mori_agentic_glm-5.3-flash-mxfp4_gfx942` (conformance_256k) |
| vllm | GLM-5.3-Flash-MXFP4-gfx942 | mori | `pyt_vllm_disagg_mori_agentic_glm-5.3-flash-mxfp4_gfx942_512k` (conformance_512k) |

**vLLM specifics.** aiperf targets `AGENTIC_PORT`, which the launcher auto-resolves to the proxy/router port `BENCHMARK_PORT` (set by `connector_start_proxy`: `ROUTER_PORT` for `vllm_router`, `PROXY_PORT` for the toy proxy). Because the vLLM PD router 503s on `GET /v1/models` under MoRIIO service discovery (empty HTTP worker registry) while the shared harness gates readiness/served-model on `/v1/models`, the launcher starts a tiny stdlib shim (`agentic_models_shim.py`) on `BENCHMARK_PORT+1` that answers `/v1/models` (gated on the router's `/health`) and stream-proxies everything else; `AGENTIC_PORT` is then pointed at the shim, while aiperf's requests go to the router directly (`AGENTIC_TRAFFIC_PORT=BENCHMARK_PORT`). Both are byte-for-byte no-ops for the default sweep (guarded by `BENCHMARK_SCRIPT=agentic`).

### Quick start (canonical DeepSeek-V3 1P/1D, MoRI-EP)

```bash
cd scripts/vllm_dissag

export DOCKER_IMAGE_NAME=<mori-vllm-image>
export BENCHMARK_SCRIPT=agentic                        # selects benchmark_agentic.sh
export RUN_MORI=1 xP=1 yD=1 MODEL_NAME=DeepSeek-V3
export DURATION=900 AGENTIC_CONC=16 AGENTIC_CACHE_WARMUP_DURATION=300 MAX_MODEL_LEN=160000

# 3 nodes with the model on local NVMe (router+prefill co-located on node 0, decode on node 1)
sbatch -N 2 -n 2 -p amd-rccl --time=90 \
  --nodelist=<prefill-node>,<decode-node> \
  run_xPyD_models.slurm
```

`BENCHMARK_SCRIPT=agentic` selects `benchmark_agentic.sh`; the connectors then auto-enable server-side Prometheus metrics and strip `--no-enable-prefix-caching` (prefix cache ON).

### Environment variables

Full AgentX env reference: [scripts/common/agentx/README.md#environment-variable-reference](../common/agentx/README.md#environment-variable-reference).
The table below lists only the launcher-specific knobs; the shared AgentX
variables (`AGENTIC_CONC`, `AGENTIC_CACHE_WARMUP_DURATION`, `MAX_MODEL_LEN`,
`AGENTIC_CONFIG`, `AGENTIC_WORKLOAD`, `AGENTIC_STRICT_CONTEXT`,
`AGENTIC_HF_ISL_TAIL`, …) are documented centrally. On this disaggregated
serving the shim front-end may not advertise `max_model_len`, so the window is
resolved from the prefill worker (the first `host:port` in
`AGENTIC_SERVER_METRICS`, auto-derived by the recipe) via `/v1/models`; pin
`MAX_MODEL_LEN` if autodetect returns 0.

| Variable | Default | Description |
|----------|---------|-------------|
| `BENCHMARK_SCRIPT` | `sweep` | Selects the benchmark: `sweep`, `long_context`, `agentic`, `niah`, `multiturn` |
| `DURATION` | `120` | Benchmark duration in seconds (use `>=900` for a canonical/valid submission) |
| `AGENTIC_PORT` | `${BENCHMARK_PORT}` | Endpoint aiperf targets (auto-resolved to the proxy/router port, then the shim port) |
| `ENABLE_SERVER_METRICS` | auto | `1` forces server Prometheus metrics on (auto-on for agentic and multiturn) |
| `ENABLE_PREFIX_CACHE` | auto | `1` forces prefix cache on i.e. strips `--no-enable-prefix-caching` (auto-on for agentic) |
| `SUITE_CORPUS_FORCE` | `0` | Set `1` to regenerate a cached corpus after editing a profile. |

Note: `AGENTIC_SERVER_METRICS` is set automatically by the connector to the space-separated backend server `/metrics` endpoints (`<prefill_ip>:<SERVE_PORT> <decode_ip>:<SERVE_PORT>`, e.g. `:20005` for moriio, `:2584`/`SERVER_PORT` for rixl) and consumed by aiperf's `--server-metrics`; it is not a boolean toggle. Its first `host:port` (the prefill worker) is also probed for the served `max_model_len` when the front-end doesn't advertise it.

For config schema, profile authoring, and Tier 1/Tier 2 knobs, see:
- [AgentX core README](../common/agentx/README.md)
- [Profile authoring guide](../common/agentx/profiles/README.md)
- [Config examples cookbook](../common/agentx/README.md#examples)

### Supported models and modes

Agentic replay works for every model in the recipe allowlist, in the same combos each model supports (see **Supported models** above). The DeepSeek family is wideEP-only; dense/MoE models such as Qwen3-32B run TP.

| Model | Combos | Notes |
|-------|--------|-------|
| DeepSeek-V3 | 3, 4 (wideEP) | Canonical agentic target |
| DeepSeek-R1 | 3, 4 (wideEP) | Same path as DeepSeek-V3 |
| Qwen3-32B | 1, 2 (TP) | Ships a chat_template; good smoke target |
| Qwen3-30B-A3B | 1, 2 (TP) | MoE, needs a co-versioned AITER image |
| amd-Llama-3.3-70B-Instruct-FP8-KV | 1, 2 (TP) | |
| Llama-3.1-405B-Instruct-FP8-KV | 1, 2 (TP) | Needs larger topology |

> aiperf drives `/v1/chat/completions`, so the served model must ship a `chat_template` in its `tokenizer_config.json` (Qwen2.5/Qwen3-Instruct do; base Llama-3.1-8B does not).

### Invocation examples (agentic suite)

**Note:** `AGENTIC_CONFIG` paths must be visible inside the container. The `$HOME:$HOME` bind mount means `$HOME/MAD/...` works if MAD is cloned at `$HOME/MAD`. Alternatively use the in-container `NIXL_COOKBOOK_PATH` mount (`$NIXL_REPO_DIR` on the host).

#### 1. Multi-workload suite config

```bash
cd scripts/vllm_dissag

export DOCKER_IMAGE_NAME=<mori-vllm-image>
export BENCHMARK_SCRIPT=agentic RUN_MORI=1 xP=1 yD=1 MODEL_NAME=DeepSeek-V3
export AGENTIC_CONFIG=$HOME/MAD/scripts/common/agentx/agentic.example.yaml

sbatch -N 2 -n 2 -p amd-rccl --time=90 --nodelist=<2-nodes> run_xPyD_models.slurm
```

#### 2. Single preset shorthand (no config file)

```bash
cd scripts/vllm_dissag

export DOCKER_IMAGE_NAME=<vllm-image>
export BENCHMARK_SCRIPT=agentic CONNECTOR=rixl WIDE_EP=0 xP=1 yD=1 MODEL_NAME=Qwen3-32B
export AGENTIC_WORKLOAD=conformance_256k   # config-less shorthand: runs just this preset

sbatch -N 2 -n 2 -p amd-rccl --time=90 --nodelist=<2-nodes> run_xPyD_models.slurm
```

#### 3. Single entry selected from a config (smaller model, Tier-2 filter)

```bash
cd scripts/vllm_dissag

export DOCKER_IMAGE_NAME=<vllm-image>
export BENCHMARK_SCRIPT=agentic CONNECTOR=rixl WIDE_EP=0 xP=1 yD=1 MODEL_NAME=Qwen3-32B
export AGENTIC_CONFIG=$HOME/MAD/scripts/common/agentx/agentic.example.yaml
export AGENTIC_WORKLOAD=inferencex_small   # preset bundles filter: {max_isl, max_turns, sample}

sbatch -N 2 -n 2 -p amd-rccl --time=90 --nodelist=<2-nodes> run_xPyD_models.slurm
```

#### 4. DRY_RUN preview from the login node (no server)

```bash
cd $HOME/MAD

# Prints the resolved N-workload plan + per-workload commands + context verdicts; no server needed.
DRY_RUN=1 AGENTIC_CONFIG=$HOME/MAD/scripts/common/agentx/agentic.example.yaml \
  bash scripts/common/benchmark_agentic_suite.sh
```

### Output files

Written to `/run_logs/$SLURM_JOB_ID/` (host `LOG_PATH/<jobid>/`):

```
agentic_<jobid>_xP<n>_yD<n>_<model>.json   # single-replay aggregate (validate_agentic_result.sh)
suite_summary.json                         # multi-workload suite roll-up (workloads[])
<workload>/[conc<N>/]                       # per-workload (and per-concurrency) result dirs
aiperf_artifacts/                          # per-request logs, timeslices, server_metrics_export.{csv,json}
agentic_models_shim_NODE0.log              # side-port /v1/models shim log
```

Key fields in the aggregate JSON:
- `request_metrics.cache.theoretical_cache_hit_rate` — dataset-derived ceiling.
- `server_metrics.present` / `server_metrics.cache.gpu_cache_hit_rate` — **measured** runtime GPU cache hit rate.
- `request_accounting` — `records_profiled` vs `records_error_dropped` (error rate is computed over measured requests, excluding warmup).

The suite roll-up (`suite_summary.json`) has a `workloads[]` array; each entry carries `workload`, `result_dir`, `status`, `theoretical_cache_hit_rate`, `gpu_cache_hit_rate`, and `error_rate`. A workload that exits non-zero is marked `INVALID` (with a `RUN_INVALID.json` sidecar in its dir) and the suite **continues** to the next workload.

### Validation

`scripts/common/validate_agentic_result.sh` runs automatically at the end of the agentic benchmark and prints, e.g.:

```
[validate] requests: 70/72 ok  error_rate=2.8%
[validate] gpu_cache_hit_rate: 32.4%
[validate] throughput_per_gpu: 6247 tok/s
[validate][PASS] error_rate within 10%
```

Thresholds: `AGENTIC_MAX_ERROR_RATE` (default `0.10`, gates PASS/WARN) and `AGENTIC_MIN_CACHE_HIT` (default `0.30`, warn-only). A low cache hit rate on `xP>1` usually indicates the router is not keeping a conversation's turns on the worker holding its prefix (session-affinity).
### Multi-turn benchmark (for `KV_OFFLOAD`)

`benchmark_multiturn.sh` is the benchmark for the offloading overlays (`export BENCHMARK_SCRIPT=multiturn`).
Each conversation has a **unique** large prefix and runs as two passes on `vllm bench serve`:
pass A primes the cache (`prefix + q1`, tiny output); pass B measures turn 2 (`prefix + q1 + q2`).
Once the primed set exceeds the HBM KV cap, evicted prefixes reload from the CPU/fs tier with
`KV_OFFLOAD` on (low turn-2 TTFT) or are recomputed with it off (high TTFT). Around each measure
pass it scrapes the prefill `/metrics` (`PREFILL_METRICS_URL`, exported
by the connector) and writes GPU prefix-cache and external (offload) hit-rate deltas to `perf.csv`.

- `MT_SWEEP="con:np:isl ..."` is an explicit point list: `con` = in-flight requests (keep low), `np` =
  distinct primed conversations (the HBM-pressure knob; raise it to cross the HBM -> CPU boundary),
  `isl` = prefix length. Without it a legacy `MT_CON_LIST` x `MT_PREFIX_LEN_LIST` grid is used.
- Other knobs: `MT_Q1_LEN`, `MT_Q2_LEN`, `MT_OSL1`, `MT_OSL2`, `MT_SEED`, `MT_DRYRUN`; see the header of
  `benchmark_multiturn.sh` for defaults.

## Testing the launcher (no GPUs)

Offline suites validate the launcher without a cluster — run after any change to the
launcher/connectors/yaml:

```bash
bash tests/run_all.sh             # gate_check + argv_assert; expect ALL OFFLINE SUITES PASSED
```

- `tests/gate_check.sh` — connector × WIDE_EP combo validation (valid/invalid pairings, back-compat shims).
- `tests/argv_assert.sh` — asserts expected `vllm serve` flags/env are present/absent per cell, from
  the launcher's `DRY_RUN=1` output (no GPUs, no container).

You can also dry-run any single cell to inspect the assembled command:

```bash
CONNECTOR=moriio WIDE_EP=1 EP_BACKEND=mori DRY_RUN=1 NODE_RANK=0 \
  MODEL_NAME=DeepSeek-V3 MODEL_PATH=/models/DeepSeek-V3 NIXL_COOKBOOK_PATH=$PWD \
  xP=2 yD=2 IPADDRS=10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4 bash vllm_disagg.sh
```

## Caveats

- **MoE models need a co-versioned AITER/vLLM image.** Dense models (Llama, Qwen3-32B) serve on the
  standard image. MoE models (DeepSeek-V3, Qwen3-30B-A3B) exercise AITER's MoE GEMM path, which can
  fail at engine init (`module_gemm_common` import, or `device_gemm ... does not support this GEMM
  problem`) on an image whose AITER is not co-versioned for that path. Use the purpose-built MoRI-EP
  image for MoE serving. This is an image/AITER concern, independent of the launcher.
