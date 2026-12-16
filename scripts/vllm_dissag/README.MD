# vLLM Disaggregated P/D Inference

Scripts to launch **disaggregated prefill/decode (P/D) inference** with vLLM on AMD GPUs over a
Slurm cluster. A **single launcher** (`vllm_disagg.sh`) drives every supported configuration through
two orthogonal axes — the KV-transfer **connector** and the **parallelism** mode — with per-model
flags supplied by a `models.yaml` catalog.

## Architecture at a glance

```
run_xPyD_models.slurm     # sbatch entry: validates, picks nodes, runs node.sh on each node
        │                 #   (../common/{config,topology,launcher,dispatch})
        ▼
node.sh                   # one node: mounts, topology for its rank, docker run (../common/node/node_lib.sh)
        │
        ▼
vllm_disagg.sh            # THE launcher: role branching, barrier, proxy, benchmark, cleanup
   ├── parallelism.sh     #   WIDE_EP=0 (TP)  vs  WIDE_EP=1 (wide expert-parallel)
   ├── connectors/rixl.sh #   NixlConnector   (TP, and DeepEP wideEP)
   ├── connectors/moriio.sh #  MoRIIOConnector (MoRI-EP wideEP, and MoRIIO+TP)
   └── models.yaml        #   per-model CLI flags + per-model env overrides
```

The layers around `vllm_disagg.sh`, and the file that implements each, are mapped in
[docs/multinode-architecture.md](../../docs/multinode-architecture.md).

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
slurm gate rejects any other pairing. Dense models are TP-only; `GLM-5.1-FP8`, the
`GLM-5.3-Flash-*-gfx942` cards and the Kimi-K3 models are **wideEP-only** (TP is rejected — their
recipes need the wideEP serve path). The DeepSeek family is wideEP plus moriio+TP (`MORIIO_TP_MODELS`),
the TP baseline (card `pyt_vllm_disagg_mori_tp_deepseek-v3`). The `Kimi-K3.1-Pro-gfx942` cards run
moriio TP only (`MORIIO_TP_ONLY_MODELS`).

| Model | Type | Combos (by #) | Notes |
|-------|------|---------------|-------|
| `amd-Llama-3.3-70B-Instruct-FP8-KV` | dense | 1, 2 (TP) | validated serving (moriio+TP) on the `dsv4` image; the shared image returns incorrect output |
| `Llama-3.1-405B-Instruct-FP8-KV` | dense | 1, 2 (TP) | |
| `Qwen3-32B` | dense | 1, 2 (TP) | validated serving (MoRIIO + TP) |
| `gpt-oss-120b` | MoE | 1, 2 (TP) | |
| `Qwen3-30B-A3B` | MoE | 1, 2 (TP) | needs a co-versioned AITER image (see Caveats) |
| `DeepSeek-V3` | MoE | 2 (moriio TP), 3, 4 | validated serving (moriio+MoRI-EP) |
| `DeepSeek-V3-5layer` | MoE | 2 (moriio TP), 3, 4 | smoke/dev variant |
| `DeepSeek-R1` | MoE | 2 (moriio TP), 3, 4 | needs a co-versioned AITER image (see Caveats) |
| `DeepSeek-V4-Flash-FP8` | MoE | 3 (moriio wideEP) | own image (`dsv4` Dockerfile); MoRI-EP only; submit via `run_wideep.sh` |
| `DeepSeek-V4-Pro-FP8` | MoE | 3 (moriio wideEP) | own image (`dsv4` Dockerfile); MoRI-EP only; submit via `run_wideep.sh` |
| `GLM-5.1-FP8` | MoE + DSA | 3 (moriio wideEP only) | own base and builds: image `vllm-di, IMAGE=glm-5.1` (its base as `BASE_DOCKER`); 2P/2D EP16 and 4P/4D EP32 validated on the current pins (NIAH ~93-97%) |
| `Kimi-K3` | MoE | 3 (moriio wideEP only) | MI300X gfx942 2P/2D; **TP2×DP8** (`EP_TP_SIZE=2`); image `vllm-di, IMAGE=kimi-k3`; card `pyt_vllm_disagg_mori_kimi-k3` |
| `Kimi-K3-MXFP4` | MoE | 3 (moriio wideEP only) | MI300X gfx942 2P/2D; **TP2×DP8**; image `vllm-di, IMAGE=kimi-k3`; card `pyt_vllm_disagg_mori_kimi-k3-mxfp4` |
| `Kimi-K3-MXFP4-MI355X` | MoE | 3 (moriio wideEP only) | **MI355X gfx950, bring-up (not yet run)**; native MXFP4, TP1×DP16 (`EP_TP_SIZE=1`); image `vllm-di, IMAGE=kimi-k3` (built for gfx950); card `pyt_vllm_disagg_mori_kimi-k3-mxfp4_mi355x` |
| `GLM-5.3-Flash-FP8-gfx942` | MoE + DSA + KDA | 3 (moriio wideEP only) | gfx942 (MI300X / MI325X); image `glm-5.3-flash`; 1P/1D EP8, MTP on both legs, FULL_AND_PIECEWISE decode; NIAH 256K / 512K / 750K |
| `GLM-5.3-Flash-MXFP4-gfx942` | MoE + DSA + KDA | 3 (moriio wideEP only) | same image and recipe as the FP8 card; MXFP4 experts as exact FP8 blocks on prefill, 4-bit on decode |
| `Kimi-K3.1-Pro-gfx942` | MoE + DSA + KDA | 2 (moriio TP only) | gfx942 (MI325X); image `kimi-k3.1-pro`; TP8 + DCP8 on every leg, MXFP4 experts as int4 per-group-32, prefill prefix-cache retention, sticky routing; run 2P/1D |
| `Kimi-K3.1-Pro-gfx942-dspark` | MoE + DSA + KDA | 2 (moriio TP only) | the K3.1 card plus DSpark speculative decoding on both legs (draft next to the checkpoint) |

Standalone reference launcher (debug / OCI): the Kimi-K3 disagg recipe in PR#241 (out of tree; not part of this framework-only branch).

See [ARCHITECTURE.md — Kimi-K3 worker taxonomy](ARCHITECTURE.md#5-kimi-k3-mxfp4-worker-taxonomy-w1w5) for W1–W5 ↔ `NODE_RANK` mapping.

**Docker image (in-tree):** every Kimi-K3 card builds `docker/vllm.ubuntu.amd.Dockerfile`,
target `vllm-di`, `ROCM=7.2`, `IMAGE=kimi-k3` (release 7.2's vLLM base as `BASE_DOCKER`), for the
GPU given as `MAD_SYSTEM_GPU_ARCHITECTURE` (gfx942 or gfx950; madengine and the MAD CI pipeline pass it).
Every Kimi-K3 recipe names `image: kimi-k3`: in `compat/rocm.yaml` it extends `wide-ep` with its own
vLLM fork, AITER, MoRI and FlyDSL builds and keeps `wide-ep`'s router and transports; all pinned by commit.
See [docs/images.md](../../docs/images.md).

```bash
# Build (once per cluster / after a pin change), from the MAD repo root:
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t kimik3-wideep-disagg:latest \
  --build-arg TARGET=vllm-di --build-arg ROCM=7.2 --build-arg IMAGE=kimi-k3 \
  --build-arg BASE_DOCKER=<release 7.2's vLLM base, from compat/rocm.yaml> \
  --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .

# Run via unified launcher (sbatch options, --export included, go BEFORE the script;
# anything after it is passed to the script as an argument and silently ignored):
sbatch -N 4 \
  --export=ALL,MODEL_NAME=Kimi-K3-MXFP4,CONNECTOR=moriio,WIDE_EP=1,xP=2,yD=2,DOCKER_IMAGE_NAME=kimik3-wideep-disagg:latest \
  run_xPyD_models.slurm
```

`EP_TP_SIZE=2` comes from the model's `models.yaml` recipe; export it to override. The weights
directory is found by `cluster_resolve_model_path` (`scripts/common/cluster.sh`): it probes
`MODEL_DIR_CANDIDATES` for `MODEL_WEIGHTS_NAME` (default `MODEL_NAME`) on every node and rejects a
candidate whose `config.json` differs between nodes. If the weights live under another directory
name (e.g. `Kimi-K3`), set `MODEL_WEIGHTS_NAME`; an explicit `MODEL_PATH` skips the probe.

Each Kimi recipe is written for one GPU and says so in `GPU_ARCHS` (`Kimi-K3`, `Kimi-K3-MXFP4`: gfx942;
`Kimi-K3-MXFP4-MI355X`: gfx950). The launcher detects the allocated nodes' GPU before loading weights
and refuses a mismatch (`cluster_require_gpu_arch`, `scripts/common/cluster.sh`); `GPU_ARCH_CHECK=0`
bypasses it for bring-up. `scripts/common/check_gpu_arch_declarations.py` keeps each card's
`skip_gpu_arch` in step with its recipe.

Network settings (RDMA rails, GID index, socket interface) are not part of any Kimi recipe. They
come from `scripts/common/cluster.sh`, which detects the fabric from the adapters present, and from
`connectors/moriio.env`; export any of them to override.

## Prerequisites

- A Slurm cluster with `xP + yD` nodes (minimum 2: `xP=1`, `yD=1`), 8 GPUs/node.
- A Docker image with vLLM + the KV connector(s) + NIC drivers. See **Building the Docker image**.
- Model weights present on all allocated nodes under `/mnt/m2m_nobackup/models_blog/` or
  `/shared_inference/models_blog/` (or set `MODEL_DIR`).
- A shared filesystem for logs.

## Building the Docker image

No public prebuilt image ships — build your own from `docker/vllm.ubuntu.amd.Dockerfile`,
target `vllm-di`, release 7.2's `wide-ep` image (MoRI + AITER + FlyDSL + vLLM + vllm-router +
UCX/RIXL/rocSHMEM/DeepEP, at the builds `compat/rocm.yaml` lists for it, on an open ROCm ci_base).
The Dockerfile defaults to release 10.0 (the single-node image), so pass `ROCM=7.2`, `IMAGE` and
release 7.2's vLLM base as `BASE_DOCKER`. `MAD_SYSTEM_GPU_ARCHITECTURE` is required. How it works:
[docs/images.md](../../docs/images.md).

```bash
cd MAD
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t <your-registry>/vllm-disagg:wide-ep \
  --build-arg TARGET=vllm-di --build-arg ROCM=7.2 --build-arg IMAGE=wide-ep \
  --build-arg BASE_DOCKER=<release 7.2's vLLM base, from compat/rocm.yaml> \
  --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
```

That image serves every connector (moriio TP/wideEP + rixl NIXL TP + DeepEP wideEP) for
every model in the table above **except** `GLM-5.1-FP8` and the Kimi-K3 models (their recipes
name images of their own that extend `wide-ep`: `IMAGE=glm-5.1`, or `IMAGE=kimi-k3` for every Kimi-K3 model),
the `GLM-5.3-Flash-*-gfx942` and `Kimi-K3.1-Pro-gfx942[-dspark]` cards (their own Dockerfiles for now), and
`amd-Llama-3.3-70B-Instruct-FP8-KV`, which boots and benchmarks on it but answers incorrectly
(see the `dsv4` image below).

```bash
# Kimi-K3 (every Kimi-K3 recipe names image kimi-k3)
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t <your-registry>/vllm-disagg:kimi-k3 \
  --build-arg TARGET=vllm-di --build-arg ROCM=7.2 --build-arg IMAGE=kimi-k3 \
  --build-arg BASE_DOCKER=<release 7.2's vLLM base, from compat/rocm.yaml> \
  --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .

# GLM-5.1-FP8: its own base too (the `base:` of image glm-5.1)
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t <your-registry>/vllm-disagg:glmv5.1 \
  --build-arg TARGET=vllm-di --build-arg ROCM=7.2 --build-arg IMAGE=glm-5.1 \
  --build-arg BASE_DOCKER=<glm-5.1's base, from compat/rocm.yaml> \
  --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
```

GLM-5.1's vLLM/AITER/MoRI builds differ from `wide-ep`'s, and its image leaves out
UCX/RIXL/rocSHMEM/DeepEP (`null`; MoRI-EP is all GLM-5.1 uses). Its vLLM build is a hard
requirement, not a preference — MAD ships no runtime patchers for model fixes (the only
patches are the two temporary, non-fatal KV-offload ones under `KV_OFFLOAD` below), so every
GLM DSA fix has to be in-source in that image. A future model that needs other builds gets
a named image in `compat/rocm.yaml` that extends `wide-ep` with only what differs (its recipe
says `image: <name>`, its cards `IMAGE`), not a Dockerfile.

The build prints its selection and says `NOT VERIFIED` when no run in `compat/rocm.yaml`
`verified` covers it (it still builds); `/opt/mad/rocm.env` in the image records what it was built with.
Per-component build args (`MORI`, `AITER`, `FLYDSL`, `VLLM`, `ROUTER`, `UCX`, `GOOGLETEST`,
`RIXL`, `ROCSHMEM`, `DEEPEP`) override one build by hand. The older per-model Dockerfiles
(`docker/vllm_disagg_inference.ubuntu.amd.Dockerfile` and its siblings) are kept for building
by hand; the cards build the framework Dockerfile.

`DeepSeek-V4-Flash-FP8` / `DeepSeek-V4-Pro-FP8` need their own image for the same
reason:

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

`GLM-5.3-Flash-FP8-gfx942` and `GLM-5.3-Flash-MXFP4-gfx942` (MI300X / MI325X, gfx942) run on the
named image `glm-5.3-flash` (compat/rocm.yaml, release 7.2): its vLLM, AITER and vllm-router are the
GLM-5.3 fork commits that carry every GLM-5.3 fix, and MoRI is upstream's:

```bash
docker build --ulimit nofile=1048576:1048576 -t <your-registry>/vllm-disagg:glm-5.3-flash \
  -f docker/vllm_disagg.ubuntu.amd.Dockerfile --build-arg IMAGE=glm-5.3-flash \
  --build-arg BASE_DOCKER=rocm/vllm-dev:ci_base-build-01a0d6a8-b743-4bb5-802c-af6a7d97bf88 \
  --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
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

`Kimi-K3.1-Pro-gfx942[-dspark]` (gfx942) run on the named image `kimi-k3.1-pro` (compat/rocm.yaml,
release 10.1):

```bash
docker build --ulimit nofile=1048576:1048576 -t <your-registry>/vllm-disagg:kimi-k3.1-pro \
  -f docker/vllm_disagg.ubuntu.amd.Dockerfile --build-arg IMAGE=kimi-k3.1-pro \
  --build-arg BASE_DOCKER=vllm/vllm-openai-rocm:v0.35.0 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
```

It is the vLLM 0.35 release stack (with the Kimi K3.1 model split, vllm-project/vllm#66027, and an AITER that
reads `fp8_dsv32_mla` in fnuz on gfx942), a vLLM fork commit on v0.35.0 with two fixes not upstream yet
(`fp8_ds_mla` on gfx942; the DSpark draft's workspace lane), and vllm-router with vllm-project/router#540
(`VLLM_ROUTER_SLL_OVERFLOW_DELTA`). The checkpoint is `moonshotai/Kimi-K3.1-Pro`; the cards set
`MODEL_WEIGHTS_NAME=Kimi-K3.1-Pro`, and the DSpark card expects `Inferact/Kimi-K3.1-Pro-DSpark-preview` at
`<checkpoint>-DSpark-preview`. Weights load through mmap page faults, so warm the page cache on every node first
(`cat <checkpoint>/*.safetensors > /dev/null`): from a cold cache loading exceeds `LOG_WAIT_TIMEOUT_SECONDS`.
On Broadcom Thor2 NICs also export `MORI_IB_GID_INDEX=3 NCCL_IB_GID_INDEX=3`.

Then `export DOCKER_IMAGE_NAME=<tag>` (or a published image) before submitting. The slurm
`docker pull`s the image on every node, so a local-only tag must be pushed to a registry the nodes
can reach.

## Quick start

To run a card through madengine or with `sbatch` directly, with a cluster's allocation
defaults, see [docs/multinode-running.md](../../docs/multinode-running.md).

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
router flags or runtime patch are involved. The launcher takes this layout when `MORIIO_MULTINODE=1`
(the DeepSeek-V4 recipes set it in their `env`; any recipe or run can). `MORIIO_CONFIG_PEER_HOSTS=0`
drops the keys. READ mode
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
script, and a per-run `-e` still wins. Across every layer the order is site (`cluster.sh`) <
connector `.env` < recipe < topology spec (`MAD_TOPOLOGY`) < submit time; the launcher applies the
recipe over site and connector defaults before `docker run`, and records where each value came from
in `$LOG_PATH/<job id>/config.resolved.json`. See
[docs/configuration.md](../../docs/configuration.md#precedence).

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

The `vllm-di` target builds the MoRI stack and the RIXL (NIXL) and DeepEP transports; rixl/DeepEP
combos still need an image where those transports are validated.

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
| `BENCHMARK_PROMPTS_PER_CON` / `BENCHMARK_MIN_PROMPTS` | `2` / `16` | prompts per cell = concurrency x the first, at least the second |
| `PERF_LATENCY_METRICS` | unset | `1` adds latency, per-node, per-user and KV-bounded max batch rows to perf.csv |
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
