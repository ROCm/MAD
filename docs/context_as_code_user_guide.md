# Context as code: user guide

A distributed-inference run depends on a lot of context: the model and how its engine is tuned on
each GPU, the serving shape, the benchmark, the image and everything in it, which versions work
together, the cluster's fabric and storage. In MAD all of it is code -- small files, each owned by
whoever knows that part, each inheriting what it does not change. The more context is written down,
the more the system can check, reproduce and reuse, because each part can be changed on its own,
by the person whose scope it is, without touching anyone else's.

This guide is complete on its own: what the pieces are, how a run uses them, and how to run, change,
read, extend and improve them, with the commands and the real results. The
[developer guide](context_as_code_developer_guide.md) goes through the same system file by file and
line by line, with every change held by a test.

## Contents

- [One run, five scopes](#one-run-five-scopes)
- [How the pieces connect](#how-the-pieces-connect)
- [What you get](#what-you-get)
- [Run a card](#run-a-card)
- [Switch the cluster](#switch-the-cluster)
- [Switch the recipe](#switch-the-recipe)
- [Change a run without editing anything](#change-a-run-without-editing-anything)
- [Read what happened](#read-what-happened)
- [When a run is refused](#when-a-run-is-refused)
- [Write your own workload](#write-your-own-workload)
- [Add your model](#add-your-model)
- [Images: the framework image, or bring your own](#images-the-framework-image-or-bring-your-own)
- [How the matrix gets more accurate over time](#how-the-matrix-gets-more-accurate-over-time)
- [See it yourself](#see-it-yourself)
- [Glossary](#glossary)
- [Where to go next](#where-to-go-next)

## One run, five scopes

| Scope | The file | Who owns it | Example |
|---|---|---|---|
| **What to run** | a workload file on shared layers ([`workloads/e2e/kimi-k3-disagg-niah.yaml`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml), layers in [`scripts/common/workloads/`](../scripts/common/workloads/)) | whoever runs the workload | `xP: "2", yD: "2"`, the NIAH benchmark |
| **How the engine runs a model** | its recipe, with a variant per GPU ([`models.yaml`](../scripts/vllm_dissag/models.yaml)) | the model's developer | Kimi-K3: int4 conversion on MI300X, native MXFP4 on MI355X |
| **What it runs in** | the framework's disaggregated-serving Dockerfile ([`docker/vllm_disagg.ubuntu.amd.Dockerfile`](../docker/vllm_disagg.ubuntu.amd.Dockerfile)): the release's base and the named image the model's recipe names ([`compat/rocm.yaml`](../compat/rocm.yaml) `releases`; the recipe's `image:`) | the release's owner; the model's developer for its image | `kimi-k3`: MoRI, AITER, vLLM from the Kimi-K3 fork commit over `wide-ep`'s router and transports |
| **What works together** | the compatibility matrix ([`compat/rocm.yaml`](../compat/rocm.yaml)): each build once, what it needs, what it runs | everyone, through the runs they make | the Kimi-K3 vLLM build runs FP8 and MXFP4 on gfx950 |
| **Where it runs** | a site profile ([`compat/sites/`](../compat/sites/)), platforms and fabrics ([`compat/hardware.yaml`](../compat/hardware.yaml)) | the site's owner | AINIC rails `rdma0…7`, shared storage at `/shared` |

The card ([`models.json`](../scripts/vllm_dissag/models.json)) only registers a run: its name,
launcher, node count, image (the framework Dockerfile, its target and the named image it builds), and workload file. A run puts the five together. Each scope's file
is small because it inherits: a workload is a few lines on shared layers (`base` → serving method →
model family → benchmark), a model's image changes only what differs from the image it extends, a new model's recipe
extends a validated one.

## How the pieces connect

Kimi-K3 on two prefill and two decode nodes, measuring long-context retrieval -- the card
[`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/models.json):

```
the card ─── MAD_CONFIG ──▶ the workload (what to run)
   │                          base ─ RECIPE_CHECK, MAD_BEST_CONFIG
   │                          family/kimi-k3 ─ local weights ── serve/vllm-disagg-wide-ep ─ MoRI-IO, wide EP
   │                          bench/niah ─ the benchmark and its context lengths
   │                          its own: MODEL_NAME=Kimi-K3-MXFP4, xP=2, yD=2
   │                              │
   │                              │ MODEL_NAME
   │                              ▼
   │                        the recipe (how the engine runs it): roles + a variant per GPU
   │
   └── IMAGE (build arg) ─▶ the image (what it runs in): kimi-k3 ── release 7.2's wide-ep image + what kimi-k3 changes
                                  │ names builds from
                                  ▼
                            the matrix (what works together): each build, what it needs, what it runs

the run names its site ──▶ the site profile (where it runs) ── platform, fabric (compat/hardware.yaml)
the nodes report their GPU ──▶ which recipe variant, which image base, which formats
```

On each GPU this resolves to one complete system:

| | on MI300X (gfx942) | on MI355X (gfx950) |
|---|---|---|
| workload | 2 prefill + 2 decode nodes, MoRI-IO, wide EP, NIAH | the same |
| recipe | `EP_TP_SIZE=2`, MoE converted to int4, AITER MLA off, its best-known configuration laid over it | `EP_TP_SIZE=1`, native MXFP4, AITER MLA on |
| image | the `kimi-k3` image, built for gfx942 | the same image, built for gfx950 |
| checked | MXFP4 weights converted to int4 by this vLLM build on gfx942 | MXFP4 computed natively |

One file, both GPUs; nothing in the workload names a GPU.

## What you get

- **Change one thing, in one place.** Move a run to another cluster, run another recipe, change the
  shape, the serving method or the benchmark, add a model on a validated recipe: each is one value or
  one small file, and nothing else moves.
- **Values that follow each other.** A value built from another follows it -- the replicas layer
  names its runs from the tensor-parallel size; set that at submit time and the name follows.
- **One file, every GPU and every site.** The GPU picks its recipe variant and its image; the site
  picks its fabric. The workload does not change.
- **Checked before anything starts.** The recipe's needs are checked against the GPU and against
  what the image's engine build runs, the allocation against the shape, the nodes' GPUs against the
  recipe. A run that cannot work is refused with the reason, before any engine starts.
- **Reproducible from its record.** Every run records every value and where it came from; every
  image records the builds and values it was built with (`/opt/mad/rocm.env`); any card can be
  written as a workload file (`emit.py`), and running it from that file gives the same engine
  commands and environment (checked for every card on every GPU it runs on).
- **The same run everywhere it is launched.** SLURM, Kubernetes, madengine or the pipeline's
  standalone mode give the same environment, checked card by card.
- **Every difference from upstream is written down.** A build that is not upstream's is a commit
  whose `note` says why it exists, the upstream PR and what retires it. A new build goes into the
  matrix once and every release or model can use it.

## Run a card

Nothing changes in how you run: a card with a workload file (`MAD_CONFIG`) reads it; a card without
one runs as it always has. Every block below is complete: replace only what is in `<angle brackets>`
(your registry, image, partition). All commands run from the MAD root unless they `cd`.

**Preview it first, on any machine** -- what every node will run, with the cluster, Docker and the
GPUs stood in for:

```bash
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942
```

**Through madengine** -- build the image for the GPU it will run on, then run it on SLURM:

```bash
# 1. build (on a host with docker); MAD_SYSTEM_GPU_ARCHITECTURE: gfx942 (MI300X/MI325X) or gfx950 (MI355X)
madengine build --tags pyt_e2e_kimi-k3_disagg_niah --registry <registry>/<namespace> \
    --additional-context '{"slurm": {}, "docker_build_arg": {"MAD_SYSTEM_GPU_ARCHITECTURE": "gfx942"}}' \
    --manifest-output build_manifest.json

# 2. run (on the SLURM login node)
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>", "time": "06:00:00"}}' \
    --live-output -o perf.csv
```

**With `sbatch`, no madengine** -- the launcher reads the workload file itself:

```bash
cd scripts/vllm_dissag
export MAD_CONFIG=workloads/e2e/kimi-k3-disagg-niah.yaml DOCKER_IMAGE_NAME=<registry>/<image>:<tag>
sbatch --partition=<partition> --nodes=4 --ntasks=4 --gpus-per-node=8 --exclusive \
       --time=06:00:00 --export=ALL run_xPyD_models.slurm
```

**On Kubernetes** ([multinode-kubernetes.md](multinode-kubernetes.md)):

```bash
python3 scripts/common/k8s/submit.py --card pyt_e2e_kimi-k3_disagg_niah --image <registry>/<image>:<tag> --dry-run   # print the manifests
python3 scripts/common/k8s/submit.py --card pyt_e2e_kimi-k3_disagg_niah --image <registry>/<image>:<tag>
```

Every way gives the same run. The other example cards run the same way -- swap the card name:

| Card | Nodes | What it is |
|---|---|---|
| `pyt_e2e_kimi-k3_disagg_niah` | 4 | Kimi-K3, 2P2D, long-context retrieval, any GPU |
| `pyt_e2e_deepseek-v3_disagg_mtp` | 2 | DeepSeek-V3 with MTP speculative decoding, any GPU |
| `pyt_e2e_llama-3.1-405b_disagg` | 2 | Llama-3.1-405B FP8, 1P1D over NIXL, MI300X |
| `pyt_e2e_deepseek-r1_sglang` | 2 | DeepSeek-R1 on SGLang, DP attention + EP |
| `pyt_e2e_qwen3-32b_sglang` | 2 | Qwen3-32B on SGLang |
| `pyt_e2e_qwen3-32b_replicas_lora` | 1 | Qwen3-32B replicas serving LoRA adapters (`scripts/vllm_multinode`) |

## Switch the cluster

A run names its cluster; the workload, the recipe and the image stay. The GPU is detected on the
nodes and picks the recipe's variant, the image's base and the formats; the site picks the fabric,
the storage and the platform.

| To run on | Give the run | Defined in |
|---|---|---|
| an example MI300X site (CX7 fabric) | `MAD_CLUSTER=example-slurm-mi300x-cx7` | [`compat/sites/example-slurm-mi300x-cx7.yaml`](../compat/sites/example-slurm-mi300x-cx7.yaml) |
| an example MI355X site (AINIC fabric) | `MAD_CLUSTER=example-slurm-mi355x-ainic` | [`compat/sites/example-slurm-mi355x-ainic.yaml`](../compat/sites/example-slurm-mi355x-ainic.yaml) |
| your own site | `MAD_CLUSTER_FILE=<your file>` | a file of the same shape, kept with your site |

A site file is a few lines naming a platform and a fabric from
[`compat/hardware.yaml`](../compat/hardware.yaml) (platforms: `mi300x-oam-8`, `mi325x-oam-8`,
`mi355x-ubb-8`, `mi455x-helios-tray`; fabrics: `cx7`, `ainic`, `thor2`) and your storage:

```yaml
# compat/sites/example-slurm-mi355x-ainic.yaml
scheduler: slurm
platform: mi355x-ubb-8      # gfx950, 8 GPUs per node
fabric: ainic               # rails rdma0..7, GID index 1, interface eno0
env:
  SHARED_MOUNT: /shared
  NVME_ROOT: /mnt/nvme
```

Copy and paste -- the Kimi-K3 card on the example MI355X site:

```bash
# preview
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950 \
    --env MAD_CLUSTER=example-slurm-mi355x-ainic --print-env NCCL_IB_HCA,NCCL_IB_GID_INDEX,NCCL_SOCKET_IFNAME

# madengine
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>", "time": "06:00:00"}, "env_vars": {"MAD_CLUSTER": "example-slurm-mi355x-ainic"}}'

# sbatch (in a subshell, so you stay in the MAD root)
( cd scripts/vllm_dissag
  export MAD_CONFIG=workloads/e2e/kimi-k3-disagg-niah.yaml DOCKER_IMAGE_NAME=<registry>/<image>:<tag> \
         MAD_CLUSTER=example-slurm-mi355x-ainic
  sbatch --partition=<partition> --nodes=4 --ntasks=4 --gpus-per-node=8 --exclusive --time=06:00:00 --export=ALL run_xPyD_models.slurm )

# Kubernetes
python3 scripts/common/k8s/submit.py --card pyt_e2e_kimi-k3_disagg_niah --image <registry>/<image>:<tag> \
    --env MAD_CLUSTER=example-slurm-mi355x-ainic
```

**Your own site** -- write its file once, somewhere the batch node can read (a shared home or
project directory), and name it with `MAD_CLUSTER_FILE`. For example an MI325X cluster on Thor2 NICs:

```bash
cat > ~/my-site.yaml <<'EOF'
scheduler: slurm
platform: mi325x-oam-8      # compat/hardware.yaml: gfx942, 8 GPUs per node, 256 GB each
fabric: thor2               # compat/hardware.yaml: rails bnxt_re0..7, GID index 3, interface fenic0
env:
  SHARED_MOUNT: /shared     # where your shared storage is mounted
  NVME_ROOT: /mnt/nvme      # local NVMe, for weights that must be local
EOF

# preview
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942 \
    --env MAD_CLUSTER_FILE=$HOME/my-site.yaml --print-env NCCL_IB_HCA,NCCL_IB_GID_INDEX,NCCL_SOCKET_IFNAME

# madengine
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>", "time": "06:00:00"}, "env_vars": {"MAD_CLUSTER_FILE": "'$HOME'/my-site.yaml"}}'
```

The Kimi-K3 card ([`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/models.json)) on three
clusters -- the same card, nothing edited:

| | MI300X, CX7 | MI355X, AINIC | your MI325X site, Thor2 |
|---|---|---|---|
| recipe variant | gfx942: `EP_TP_SIZE=2`, MoE converted to int4 | gfx950: `EP_TP_SIZE=1`, native MXFP4 | gfx942 |
| engine | `--data-parallel-size 8`, `--max-num-batched-tokens 2048` | `--data-parallel-size 16`, `--max-num-batched-tokens 4096` | as on MI300X |
| fabric | GID index 3, `eth0`; rails chosen by the connector | rails `rdma0…7`, GID index 1, `eno0` | rails `bnxt_re0…7`, GID index 3, `fenic0` |
| best-known configuration | the one recorded for `mi300x-oam-8`, applied | none recorded for this platform | none: records are per platform |

Compare the three yourself:

```bash
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942 \
    --env MAD_CLUSTER=example-slurm-mi300x-cx7 --print-env EP_TP_SIZE,NCCL_IB_GID_INDEX,NCCL_SOCKET_IFNAME
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950 \
    --env MAD_CLUSTER=example-slurm-mi355x-ainic --print-env EP_TP_SIZE,NCCL_IB_HCA,NCCL_IB_GID_INDEX,NCCL_SOCKET_IFNAME
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942 \
    --env MAD_CLUSTER_FILE=$HOME/my-site.yaml --print-env EP_TP_SIZE,NCCL_IB_HCA,NCCL_SOCKET_IFNAME
```

## Switch the recipe

The recipe -- how the engine runs a model on each GPU -- is chosen by `MODEL_NAME` and can be tuned
for one run, all at submit time. The recipes are in [`models.yaml`](../scripts/vllm_dissag/models.yaml).

| To | Give the run | What the run does (real cards) |
|---|---|---|
| run another recipe of the same model | `MODEL_NAME=Kimi-K3` on the Kimi-K3 card | the other Kimi-K3 recipe: `--kv-cache-memory-bytes 8000000000 → 40000000000`, `--max-model-len 320000 → 1000000`; the same image and checks |
| run the base recipe instead of a variant of it | `MODEL_NAME=DeepSeek-V3` on the DeepSeek-V3 MTP card | no speculative decoding; the fixed 20 GB KV budget instead of a tenth of GPU memory |
| change one recipe value | `EP_TP_SIZE=2` on MI355X (the fallback the recipe documents) | `[config] EP_TP_SIZE=2 (submit) over the recipe's 1`; `--data-parallel-size 16 → 8` |
| run the recipe without its best-known configuration | `MAD_BEST_CONFIG=0` | the recipe as written |
| run a recipe file of your own | `MAD_RECIPE_FILE=<file>` | your file is used instead of the job's written recipe |

Every switch is checked like the original: a recipe the GPU and image cannot run is refused with the
reason ([below](#when-a-run-is-refused)). Copy and paste -- preview, then run:

```bash
# the other Kimi-K3 recipe
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942 --env MODEL_NAME=Kimi-K3
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>"}, "env_vars": {"MODEL_NAME": "Kimi-K3"}}'

# DeepSeek-V3's base recipe instead of its MTP variant
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_deepseek-v3_disagg_mtp --env MAD_GPU_ARCH=gfx942 --env MODEL_NAME=DeepSeek-V3
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>"}, "env_vars": {"MODEL_NAME": "DeepSeek-V3"}}'

# one recipe value: EP_TP_SIZE=2 on MI355X
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950 --env EP_TP_SIZE=2
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>"}, "env_vars": {"EP_TP_SIZE": "2"}}'

# the recipe without its best-known configuration
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>"}, "env_vars": {"MAD_BEST_CONFIG": "0"}}'
```

With `sbatch`, the same values are `export`ed before submitting (`export MODEL_NAME=Kimi-K3`,
`export EP_TP_SIZE=2`, ...).

**Your own recipe on top of a real one** -- a file of your own that inherits the Kimi-K3 workload and
carries a recipe that inherits `Kimi-K3-MXFP4`, changing only the KV budget. Its `recipes:` are laid
over `models.yaml` by name; the per-GPU variants still apply:

```bash
cat > ~/my-kimi-k3-recipe.yaml <<EOF
version: 2
defaults: [$PWD/scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml]
model:
  env: {MODEL_NAME: Kimi-K3-MXFP4-bigkv, MODEL_WEIGHTS_NAME: Kimi-K3-MXFP4}
recipes:
  Kimi-K3-MXFP4-bigkv:
    alias: Kimi-K3-MXFP4
    env: {KV_CACHE_MEMORY_BYTES: "16000000000"}
EOF

python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950 --env MAD_CONFIG=$HOME/my-kimi-k3-recipe.yaml
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>"}, "env_vars": {"MAD_CONFIG": "'$HOME'/my-kimi-k3-recipe.yaml"}}'
```

The run: `Kimi-K3-MXFP4-bigkv resolves` on each GPU with that GPU's variant (int4 conversion and data
parallel 8 on MI300X, native MXFP4 and data parallel 16 on MI355X), and `--kv-cache-memory-bytes
16000000000` on both.

## Change a run without editing anything

Anything given at submit time wins over every file -- in madengine's `env_vars`, `export` before
`sbatch`, or `--env` for Kubernetes. Copy and paste:

```bash
# shorter NIAH contexts for a quick check
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>"}, "env_vars": {"NIAH_WORDS": "10000,50000"}}'

# another benchmark on the same card: the throughput sweep at 8K in / 1K out
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942 \
    --env BENCHMARK_SCRIPT=sweep --env BENCHMARK_COMBINATIONS=8192/1024 --print-env BENCHMARK_SCRIPT,BENCHMARK_COMBINATIONS
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>"}, "env_vars": {"BENCHMARK_SCRIPT": "sweep", "BENCHMARK_COMBINATIONS": "8192/1024"}}'

# a smaller shape -- with the nodes it needs (xP + yD)
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>", "nodes": 2}, "env_vars": {"xP": "1", "yD": "1"}}'
```

Which value wins, lowest first:

```
the site  <  the connector's env  <  the recipe  <  a topology spec  <  the workload file  <  submit time
```

A value given at submit time is also used when the workload file is resolved, so values built from
it follow. The replicas layer ([`serve/replicas.yaml`](../scripts/common/workloads/serve/replicas.yaml))
names its runs from the tensor-parallel size:

```yaml
model:
  env:
    TP_SIZE: "1"
    PERF_TAGS: "vllm_multinode,replicas,tp${model.env.TP_SIZE}"
```

so on the Qwen3 replicas card, `TP_SIZE=2` at submit reaches the servers and the run's tags follow:
`vllm_multinode,replicas,tp2`.

## Read what happened

The launcher says what it did, as it does it:

```
[config] workload workloads/e2e/kimi-k3-disagg-niah.yaml: 11 value(s) (submitted ones kept)
[recipe] Kimi-K3-MXFP4 prefill: mxfp4 weights are converted to int4_g32 by vllm@vllm_disagg/kimi-k3 on gfx942
[recipe] Kimi-K3-MXFP4 resolves on gfx942 with vllm@vllm_disagg/kimi-k3: prefill weights=int4_g32,activations=fp8_e4m3fnuz,kv_cache=fp8_e4m3fnuz; ...
[config] resolved environment: <logs>/<job>/config.resolved.json
```

In the job's log directory (`$LOG_PATH/<job>/`, `/run_logs/<job>/` in the containers):

| File | What it holds |
|---|---|
| `config.resolved.json` | every value the run used, and the layer that set it: `{"env": {"EP_TP_SIZE": {"value": "2", "source": "recipe"}, "RUN_MORI": {"value": "1", "source": "workload"}, ...}}` |
| `recipe.yaml` | the recipe exactly as this job used it: alias followed, the GPU's variant applied, memory sizes computed, the best-known record laid over it |
| `perf.csv` | the results, one row per measurement ([benchmarks-and-results.md](benchmarks-and-results.md)); copied to `perf_<MODEL_NAME>.csv` for madengine |
| the per-node logs | each node's engine and benchmark output |

Copy and paste -- every value the run used and where it came from, and the recipe it ran:

```bash
python3 - "$LOG_PATH/<job>/config.resolved.json" <<'EOF'
import json, sys
for name, v in sorted(json.load(open(sys.argv[1]))["env"].items()):
    print(f"{name}={v['value']}    [{v['source']}]")
EOF
cat "$LOG_PATH/<job>/recipe.yaml"
```

Before a run, the same questions offline:

```bash
# the environment a workload file gives
python3 scripts/common/config/workload.py env scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml | tr '\0' '\n'
# the recipe as one GPU uses it
python3 scripts/common/recipe/models.py scripts/vllm_dissag/models.yaml Kimi-K3-MXFP4 --arch gfx950
```

What the image holds, from inside it: `/opt/mad/rocm.env` (each component's build and its values,
and whether a run has verified them); the commands that installed each component are its step in the
framework Dockerfile.

## When a run is refused

A run that cannot work stops before any engine starts, and says why. Real messages:

| Situation | The launcher says |
|---|---|
| the shape needs more nodes than were allocated | `topology needs 4 nodes but the allocation has 2. Submit with --nodes=4 (madengine: the card's slurm.nodes)` |
| the model needs a format the GPU and image cannot give | `DeepSeek-V3-DQ on gfx942 with vllm@vllm_disagg/wide-ep: prefill: activations 'mxfp4' -- gfx942 with vllm@vllm_disagg/wide-ep offers ['bf16', 'fp8_e4m3fnuz']` |
| the platform the run names is not what the nodes are | `MAD_PLATFORM=mi455x-helios-tray is cdna5, but these nodes are gfx942.` |
| a model is served a way it does not support | `MODEL_NAME 'DeepSeek-V3' is wideEP-only (set WIDE_EP=1). TP mode is not supported for it.` |

Ask the same question offline, before you submit:

```bash
# can DeepSeek-V3-DQ run on MI300X with its image, wide-ep? (no -- and why)
python3 scripts/common/recipe/recipe.py check --recipes scripts/vllm_dissag/models.yaml \
    --model DeepSeek-V3-DQ --arch gfx942 --image wide-ep
# Kimi-K3-MXFP4 on MI300X with its image (yes -- MXFP4 converted to int4)
python3 scripts/common/recipe/recipe.py check --recipes scripts/vllm_dissag/models.yaml \
    --model Kimi-K3-MXFP4 --arch gfx942 --image kimi-k3
```

## Write your own workload

A workload is a few lines: the layers your run shares, and what is yours. The shared layers:

| Layer | What it gives |
|---|---|
| [`base.yaml`](../scripts/common/workloads/base.yaml) | the recipe check and best-known configurations, on |
| [`serve/`](../scripts/common/workloads/serve/) | how it is served: vLLM over MoRI-IO with wide EP, vLLM over NIXL, SGLang (TP, or DP attention + EP), replicas behind a router |
| [`family/`](../scripts/common/workloads/family/) | what is true of every workload of a model family (Kimi-K3, DeepSeek-V3) |
| [`bench/`](../scripts/common/workloads/bench/) | what is measured: throughput sweep, NIAH, accuracy, embeddings, LoRA |

The real workloads, each a few lines on those layers:

| Workload | Inherits | Its own |
|---|---|---|
| [`kimi-k3-disagg-niah.yaml`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml) | base, family/kimi-k3, bench/niah | `MODEL_NAME=Kimi-K3-MXFP4`, `xP=2`, `yD=2`, its best-known registry |
| [`llama-405b-disagg.yaml`](../scripts/vllm_dissag/workloads/e2e/llama-405b-disagg.yaml) | base, serve/vllm-disagg-nixl, bench/sweep | the model, 1P1D, its input/output lengths |
| [`deepseek-v3-mtp.yaml`](../scripts/vllm_dissag/workloads/e2e/deepseek-v3-mtp.yaml) | base, family/deepseek-v3, bench/accuracy | `MODEL_NAME=DeepSeek-V3-MTP`, the DeepSeek-V3 weights |
| [`deepseek-r1-sglang.yaml`](../scripts/sglang_disagg/workloads/e2e/deepseek-r1-sglang.yaml) | base, serve/sglang-disagg-dp-ep, bench/sweep | the model, its input/output lengths |
| [`qwen3-32b-replicas-lora.yaml`](../scripts/vllm_multinode/workloads/e2e/qwen3-32b-replicas-lora.yaml) | base, serve/replicas, bench/lora | `MODEL_NAME=Qwen3-32B-LoRA`, the context length |

To change what a run does, change one line or one layer: the shape (`xP`, `yD`), the serving
method (another `serve/` layer), the benchmark (another `bench/` layer), the model (`MODEL_NAME`).

**Your own workload on top of a real one** -- inherit the example and change what you need. Values of
a benchmark go in its `benchmark:` entry (they apply over `model.env`):

```bash
cat > ~/my-kimi-k3.yaml <<EOF
version: 2
defaults: [$PWD/scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml]
model:
  env: {xP: "1", yD: "1"}                          # 1 prefill + 1 decode node
benchmark:
  niah: {env: {NIAH_WORDS: "10000,50000"}}          # shorter contexts
EOF

python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942 \
    --env MAD_CONFIG=$HOME/my-kimi-k3.yaml --nodes 2 --print-env xP,yD,NIAH_WORDS
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>", "nodes": 2}, "env_vars": {"MAD_CONFIG": "'$HOME'/my-kimi-k3.yaml"}}'
```

Already have a card? `python3 scripts/common/config/emit.py <catalog> <card>` prints it as a
workload file on the shared layers -- its own part is only what no layer or recipe already gives.
For the existing MI300X Kimi-K3 card it prints exactly the Kimi-K3 example's layers and values.
`emit.py --all -o DIR --suggest` does every card and proposes new shared layers from values many
cards repeat.

## Add your model

A new model is a card, a workload and a recipe -- each inheriting what already works. The real
example is DeepSeek-V3 with multi-token-prediction speculative decoding
([`pyt_e2e_deepseek-v3_disagg_mtp`](../scripts/vllm_dissag/models.json)):

| | File | What it says |
|---|---|---|
| the card | [`models.json`](../scripts/vllm_dissag/models.json) | its name, launcher, 2 nodes, `"dockerfile": "../../docker/vllm_disagg"`, `MAD_CONFIG` |
| the workload | [`deepseek-v3-mtp.yaml`](../scripts/vllm_dissag/workloads/e2e/deepseek-v3-mtp.yaml) | inherits base, the DeepSeek-V3 family, accuracy; `MODEL_NAME=DeepSeek-V3-MTP` |
| the recipe | `DeepSeek-V3-MTP` in [`models.yaml`](../scripts/vllm_dissag/models.yaml) | `alias: DeepSeek-V3` -- the validated recipe -- plus MTP on decode and a KV budget of a tenth of GPU memory |
| the image | the one DeepSeek-V3's recipe names, `wide-ep` (`image: wide-ep`; the card passes `IMAGE=wide-ep`) | on each GPU the builds validated there: `wide-ep`'s builds on gfx942, its `gfx950:` block (the Kimi-K3 builds) on gfx950 |

```yaml
DeepSeek-V3-MTP:
  alias: DeepSeek-V3
  env: {KV_CACHE_MEMORY_BYTES: null}
  memory: {KV_CACHE_MEMORY_BYTES: {fraction: 0.1}}
  roles:
    decode: {speculative: {method: deepseek_mtp, num_speculative_tokens: 1}}
```

What the run does:

| | MI300X | MI355X |
|---|---|---|
| the recipe check | `DeepSeek-V3-MTP resolves on gfx942 with vllm@vllm_disagg/wide-ep` | `… on gfx950 with vllm@vllm_disagg/wide-ep` |
| decode | `--speculative-config {"method":"deepseek_mtp","num_speculative_tokens":1}` | the same |
| prefill | no speculative decoding | the same |
| `--kv-cache-memory-bytes` | 19200000000 (a tenth of 192 GB) | 28800000000 (a tenth of 288 GB) |

A recipe can say, each in one place: what every role needs (formats), what one role needs
differently (speculative decoding, its own checkpoint, LoRA adapters), its environment, its flags
per role and parallel mode, sizes from the GPU's memory, a variant per GPU, and the recipe it starts
from. [`models.yaml`](../scripts/vllm_dissag/models.yaml) has a real example of each; the
[developer guide](context_as_code_developer_guide.md#add-a-model-card-that-inherits-and-give-it-the-image-it-needs)
goes through them. A recipe can also be kept in your workload file (`recipes:`), laid over
`models.yaml` by name, until you share it.

## Images: the framework image, or bring your own

Every distributed-inference card builds its framework's disaggregated-serving Dockerfile,
[`docker/vllm_disagg.ubuntu.amd.Dockerfile`](../docker/vllm_disagg.ubuntu.amd.Dockerfile) or
[`docker/sglang_disagg.ubuntu.amd.Dockerfile`](../docker/sglang_disagg.ubuntu.amd.Dockerfile), with plain
`docker build` or madengine. The card gives it the release, the named image its
model's recipe names, and that image's base:

```json
"dockerfile": "../../docker/vllm_disagg",
"dockercontext": ".",
"docker_build_arg": {"ROCM": "7.2", "IMAGE": "kimi-k3",
                     "BASE_DOCKER": "rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70..."}
```

The GPU is the build argument `MAD_SYSTEM_GPU_ARCHITECTURE`. What goes in is the release's base and
the builds of the named image ([`compat/rocm.yaml`](../compat/rocm.yaml)
`releases."7.2".frameworks.<framework>.images`, after the images it extends, with a block for a GPU
that builds differently). The recipe names its image (`image: kimi-k3`); `BASE_DOCKER` is that
image's base (for SGLang, `BASE_DOCKER_GFX942` and `BASE_DOCKER_GFX950`). The images, by the name the
recipe check gives them:

| Image | For |
|---|---|
| `wide-ep` | wide-EP disaggregated serving (DeepSeek-V3 and R1, Llama, gpt-oss, most vLLM cards); on gfx950 it builds the Kimi-K3 builds, the ones its vLLM is validated with there |
| `kimi-k3` | Kimi-K3, on MI300X and MI355X (`extends: wide-ep`; named by every Kimi-K3 recipe) |
| `glm-5.1` | GLM-5.1 (`extends: wide-ep`, its own base, no RIXL transport stack) |
| `dsv4` | DeepSeek-V4 Flash and Pro, on MI300X: its own nightly base, the router and the DeepSeek-V4 fixes |
| `sglang-di` | SGLang disaggregation, a base per GPU |
| `vllm-0.33`, `vllm-0.34` | release 10.0's single-node vLLM images (`docker/vllm.ubuntu.amd.Dockerfile`), the release images as they ship ([images.md](images.md)) |

An image lists only what differs from the one it extends:

```yaml
# compat/rocm.yaml, releases."7.2".frameworks.vllm_disagg.images
kimi-k3:
  extends: wide-ep
  components:
    mori: fe12a11a@di
    amd-aiter: 68e42f5f@di
    flydsl: 0.2.4@di
    vllm: 862bfd8c@k3          # a fork commit: its note in compat/rocm.yaml says why and what retires it
  pip_constraints: ["setuptools<80"]
  build_env: {NVCC_THREADS: "8"}
  checks: [...]                # checks the finished image must pass
```

Each build is an entry under `components:` in [`compat/rocm.yaml`](../compat/rocm.yaml): a wheel
when one exists, else a source build at a pinned commit; the commands are that component's step in
the framework Dockerfile. See what an image installs, without building:

```bash
python3 scripts/common/rocm/rocm.py resolve --framework vllm_disagg \
    --rocm 7.2 --gfx gfx942 --image kimi-k3 --out $HOME/kimi-k3-image   # the values the build installs
cat $HOME/kimi-k3-image/rocm.env                                     # what the image's /opt/mad/rocm.env will say
```

```
# vllm_disagg on ROCm 7.2 for gfx942, IMAGE=kimi-k3
# base rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70...
# VERIFIED: 2P/2D NIAH 10K-900K (PR #193); ...
export MORI_BUILD=fe12a11a@di
export MORI_REPO=https://github.com/ROCm/mori.git
export MORI_COMMIT=fe12a11a7d6c6acd0771b772366ed9ed5e0d3d44
export AITER_BUILD=68e42f5f@di
...
export VLLM_BUILD=862bfd8c@k3
...
```

**Bring your own image.** Keep your Dockerfile: a card can still name its own `dockerfile`, and the
run works the same way. The recipe check then takes the builds of MAD's framework image for the
model; set `MAD_IMAGE_COMPONENTS` (`name=build,...`, the builds your image holds) or
`MAD_ENGINE_BUILD` (`<engine>@<framework>/<image>`) to name yours. To make what your image needs reusable, add each
build under `components:` in `compat/rocm.yaml` (a `note` if it is not upstream's: why, the upstream
PR, what retires it), and name it in a named image that extends the closest one (and point the
model's recipe at it), or in an image every model runs on to move them all. Then run
`bash scripts/common/tests/run_offline.sh`. How:
[images.md](images.md#change-what-an-image-holds).

madengine can draft new builds for `compat/rocm.yaml` from a hand-built image (`madengine build
--emit-config`). It still writes its result as an image spec, not framework-image build arguments;
until it does, a person adds the build to `compat/rocm.yaml` and names it.

## How the matrix gets more accurate over time

The matrix grows by PRs: each new build is recorded once in `compat/rocm.yaml`, and every release
and model can name it. A build that is not upstream's says so in its `note`: why, the upstream PR,
what retires it. Over time there are fewer of them: when a fix lands upstream or in a wheel, the
release or the model moves to that build, and a model's override line goes. Runs that prove a
combination are added to `verified`; a build no run covers says `NOT VERIFIED`. The
[developer guide](context_as_code_developer_guide.md#how-compat-gets-more-accurate-over-time) shows a
change to an image side by side.

## See it yourself

From the MAD root, on a laptop -- the real launchers run with the cluster, Docker and the GPUs stood
in for:

```bash
# what every node of the Kimi-K3 run does on MI300X, then on MI355X
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950

# the same card on the AINIC site: the fabric follows the cluster
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950 \
    --env MAD_CLUSTER=example-slurm-mi355x-ainic --print-env NCCL_IB_HCA,NCCL_IB_GID_INDEX,NCCL_SOCKET_IFNAME

# the new model (DeepSeek-V3 MTP): its recipe change on each GPU
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_deepseek-v3_disagg_mtp --env MAD_GPU_ARCH=gfx950

# why a model can or cannot run on a GPU with an image
python3 scripts/common/recipe/recipe.py check --recipes scripts/vllm_dissag/models.yaml \
    --model DeepSeek-V3-DQ --arch gfx942 --image wide-ep

# what a workload file resolves to, and a recipe as one GPU uses it
python3 scripts/common/config/workload.py show scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml
python3 scripts/common/recipe/models.py scripts/vllm_dissag/models.yaml Kimi-K3-MXFP4 --arch gfx950
```

## Glossary

| Term | Meaning |
|---|---|
| card | an entry in a `models.json`: a run's name, launcher, node count, image (framework Dockerfile and build arguments), and workload file |
| workload file | what to run and measure (`MAD_CONFIG`): a few lines on shared layers |
| layer | a shared workload file others inherit (`defaults:`): a serving method, a model family, a benchmark |
| recipe | how the engine runs a model: its roles' needs, env, flags, sizes, a variant per GPU |
| role | prefill, decode (or one server): a recipe says what each needs |
| framework image | what a card runs in: the framework's Dockerfile (`docker/vllm`, `docker/vllm_disagg`, `docker/sglang_disagg`) built for a GPU, a release's base and the builds of the named image the model's recipe names ([images.md](images.md)) |
| release | `releases.<rocm>.frameworks.<framework>` in `compat/rocm.yaml`: the base, the builds every image of it gets, and its named images (`images:`) |
| named image | `releases.<rocm>.frameworks.<framework>.images.<name>`: one set of builds, verified as a whole, per GPU where they differ (`wide-ep`, `kimi-k3`, `glm-5.1`, `dsv4`, `sglang-di`); a card selects it with `IMAGE`, a recipe names it with `image:` |
| fork build | a build that is not upstream's (a fork commit); its `note` in `compat/rocm.yaml` says why, the upstream PR and what retires it |
| matrix | [`compat/rocm.yaml`](../compat/rocm.yaml): every authorized build, what it needs, what an engine build runs |
| site profile | where a run goes: scheduler, platform, fabric, mounts |
| platform, fabric | the node's GPUs and their interconnect; the network between nodes ([`compat/hardware.yaml`](../compat/hardware.yaml)) |
| recipe check | before a run starts: the recipe's needs against the GPU and the image's engine build |
| best-known configuration | a measured configuration for a model, platform and shape, laid over its recipe by default |
| xP, yD | prefill and decode node counts |

## Where to go next

- The [developer guide](context_as_code_developer_guide.md):
  - [Follow along](context_as_code_developer_guide.md#follow-along): every inspection command.
  - [How it fits together](context_as_code_developer_guide.md#how-it-fits-together-kimi-k3-end-to-end):
    the files behind one Kimi-K3 run, the full system they resolve to on each GPU.
  - [How a run puts them together](context_as_code_developer_guide.md#how-a-run-puts-them-together):
    from submit to the engine command, the file behind each step, and which value wins.
  - [Add a model card that inherits, and give it the image it needs](context_as_code_developer_guide.md#add-a-model-card-that-inherits-and-give-it-the-image-it-needs):
    the DeepSeek-V3 MTP card, step by step.
  - [Change the cluster, the recipe and the image of a run](context_as_code_developer_guide.md#change-the-cluster-the-recipe-and-the-image-of-a-run).
  - [The images](context_as_code_developer_guide.md#the-images): every image the examples use.
- [images.md](images.md): how images are built, wheels and source builds, and fork builds.
- [configuring-a-model.md](configuring-a-model.md): adding or tuning a model, step by step.
- [benchmarks-and-results.md](benchmarks-and-results.md): every benchmark and `perf.csv`.
