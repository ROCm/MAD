# Context as code: developer guide

A run's whole context -- what to run, how the engine is configured on each GPU, what it runs in,
what works together, and where it runs -- is code: small files, each owned by whoever knows it,
each inheriting what it does not change. This guide shows how the pieces fit, how to add a model
card that inherits what works and changes its recipe and its image, how a run's cluster, recipe and
image are switched, what each change does to the run, and how what runs feeds back into the
compatibility matrix. Every result shown is produced by the real launchers and held by a test. The
high-level version is [context_as_code_user_guide.md](context_as_code_user_guide.md).

The examples: eleven workloads, six model families, two engines, every serving type MAD runs and the next GPU
generation, each written as a few lines on shared layers. Each is either a **reproduction** -- it
runs exactly the engine commands of an existing card (or, for DeepSeek-V4, of `develop`'s submit
script), and a test holds them equal -- or a **demo**
of a mechanism, with no invented setting presented as tuned. Their tests run each one through the
real launchers on each GPU it targets. Every example builds its framework's disaggregated-serving Dockerfile
([`docker/vllm_disagg.ubuntu.amd.Dockerfile`](../docker/vllm_disagg.ubuntu.amd.Dockerfile),
[`docker/sglang_disagg.ubuntu.amd.Dockerfile`](../docker/sglang_disagg.ubuntu.amd.Dockerfile)): the release's named
image in [`compat/rocm.yaml`](../compat/rocm.yaml) that the model's recipe names, on each GPU the builds
validated there. The last sections follow the Kimi-K3 example from the existing card to the example,
and say where madengine's generalization of a hand-built image stands. How images are built:
[images.md](images.md).

How to configure a model this way, step by step: [configuring-a-model.md](configuring-a-model.md).

## Contents

- [Follow along](#follow-along)
- [How it fits together: Kimi-K3, end to end](#how-it-fits-together-kimi-k3-end-to-end)
- [How a run puts them together](#how-a-run-puts-them-together)
- [Add a model card that inherits, and give it the image it needs](#add-a-model-card-that-inherits-and-give-it-the-image-it-needs)
- [Change the cluster, the recipe and the image of a run](#change-the-cluster-the-recipe-and-the-image-of-a-run)
- [The workload library](#the-workload-library)
- [The examples](#the-examples)
- [What each example proves](#what-each-example-proves)
- [Running them](#running-them)
- [The images](#the-images)
- [From a build to the matrix](#from-a-build-to-the-matrix)
- [From a card to its example](#from-a-card-to-its-example)
- [One workload, two paths: DeepSeek-V4](#one-workload-two-paths-deepseek-v4)
- [Maintaining workloads with inheritance](#maintaining-workloads-with-inheritance)
- [How they are tested](#how-they-are-tested)

## Follow along

Every file this guide names is linked; open it beside the guide. Every command below runs from the
MAD root on a laptop -- no cluster, no GPU, no Docker or madengine needed.

| To see | Run |
|---|---|
| what a workload file resolves to (its layers merged, interpolations resolved) | `python3 scripts/common/config/workload.py show scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml` |
| the environment it gives | `python3 scripts/common/config/workload.py env <file> \| tr '\0' '\n'` |
| a recipe as one GPU uses it (alias followed, variant applied) | `python3 scripts/common/recipe/models.py scripts/vllm_dissag/models.yaml Kimi-K3-MXFP4 --arch gfx950` |
| whether a recipe runs on a GPU with an image, and why | `python3 scripts/common/recipe/recipe.py check --recipes scripts/vllm_dissag/models.yaml --model Kimi-K3-MXFP4 --arch gfx942 --image kimi-k3` (`explain` for the detail) |
| **what every node of a run does** -- the real launchers, with SLURM, Docker and the GPUs stood in for | `python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950` (`--env NAME=VALUE` as at submit, `--nodes N`, `--print-env NAME,...` for container env) |
| the recorded paths through the launchers | [`scripts/common/tests/snapshot/cases/`](../scripts/common/tests/snapshot/cases/): one case per distinct path (connector, EP backend, DP mode, multi-node pool, ...), per node the container's env and the engine command; a card on a recorded path records nothing |
| an existing card as a workload file on the shared layers | `python3 scripts/common/config/emit.py vllm_dissag pyt_vllm_disagg_mori_kimi-k3-mxfp4` |
| the whole catalog (`compat/` as one document: matrix, releases, verified, hardware, sites) | `python3 scripts/common/catalog.py dump` |
| what an image installs on one GPU: base, each build's values, and whether a run verified it -- the `/opt/mad/rocm.env` the build writes | `python3 scripts/common/rocm/rocm.py resolve --framework vllm_disagg --rocm 7.2 --gfx gfx950 --image kimi-k3 --out /tmp/kimi-k3-image`, then `cat /tmp/kimi-k3-image/rocm.env` |
| the plain `docker build` command for an image | the header of [`docker/vllm_disagg.ubuntu.amd.Dockerfile`](../docker/vllm_disagg.ubuntu.amd.Dockerfile), or [images.md](images.md#build-and-run) |
| that the Dockerfiles, the cards, the recipes' `image:` blocks, the releases and the verified list agree | `python3 scripts/common/rocm/rocm.py check` (a fork build's `note` in `compat/rocm.yaml` says why, the upstream PR and what retires it) |

## How it fits together: Kimi-K3, end to end

One run -- the card [`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/models.json) -- is
described by these files. Each is owned by whoever knows that part, and each inherits what it does
not change; nothing is copied, so a fix in any of them reaches every run built on it.

**The card** registers the run: its name, launcher, node count, image and workload. The image is
the vLLM disaggregated-serving Dockerfile with its release and named image as build arguments. Nothing
about the model's tuning or the site is here.

```json
{
  "name": "pyt_e2e_kimi-k3_disagg_niah",
  "dockerfile": "../../docker/vllm_disagg",
  "dockercontext": ".",
  "docker_build_arg": {"ROCM": "7.2", "IMAGE": "kimi-k3",
                       "BASE_DOCKER": "rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70..."},
  "scripts": "run_xPyD_models.slurm",
  "distributed": {"launcher": "slurm_multi", "nnodes": 4},
  "env_vars": {"DOCKER_IMAGE_NAME": "<supply-your-image>",
               "MAD_CONFIG": "workloads/e2e/kimi-k3-disagg-niah.yaml"}
}
```

`IMAGE` names the image in [`compat/rocm.yaml`](../compat/rocm.yaml) (`releases."7.2".frameworks.vllm_disagg.images`)
that the model's recipe names (`image: kimi-k3`); every Kimi-K3 recipe names the same one, so every
Kimi-K3 card passes `kimi-k3` (`rocm.py check` holds every card to the image its model's recipe
names, and `BASE_DOCKER` to that image's base). The image records what it was
built with in `/opt/mad/rocm.env`; what a run needs at run time is in the recipe's `env`, and the
role scripts read those settings, not model names.

The inheritance, at a glance -- each arrow is "inherits", and a value set lower overrides one set
higher:

```
THE CARD (scripts/vllm_dissag/models.json: pyt_e2e_kimi-k3_disagg_niah)
  MAD_CONFIG ──────────────▶ WHAT TO RUN
  docker_build_arg ────────▶ WHAT IT RUNS IN (built by docker/vllm_disagg.ubuntu.amd.Dockerfile)
  scripts ─────────────────▶ the launcher (run_xPyD_models.slurm)

WHAT TO RUN (workload, scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml)
  defaults:
    common/workloads/base.yaml ............ RECIPE_CHECK=1, MAD_BEST_CONFIG=1
    common/workloads/family/kimi-k3.yaml .. REQUIRE_LOCAL_WEIGHTS=1
      └─ serve/vllm-disagg-wide-ep.yaml ... RUN_MORI=1, WIDE_EP=1
    common/workloads/bench/niah.yaml ...... BENCHMARK_SCRIPT=niah, NIAH_WORDS=10000..200000
  model.env (its own) ..................... MODEL_NAME=Kimi-K3-MXFP4, xP=2, yD=2,
                                            its best-known registry
          │ MODEL_NAME selects
          ▼
HOW THE ENGINE RUNS ON EACH GPU (recipe, scripts/vllm_dissag/models.yaml: Kimi-K3-MXFP4)
  roles ..................... MXFP4 weights, FP8 activations and KV cache, on every GPU
  variants.gfx942 ........... EP_TP_SIZE=2, AITER MLA off, MoE converted to int4 (--quantization-config)
  variants.gfx950 ........... EP_TP_SIZE=1, AITER MLA on, native MXFP4, --max-num-batched-tokens 4096
  + the best-known record for this model, platform and shape (MAD_BEST_REGISTRY), laid over it
  + the connector env (connectors/moriio.env), under it

WHAT IT RUNS IN (image; the card: IMAGE=kimi-k3; the GPU: MAD_SYSTEM_GPU_ARCHITECTURE)
  the Dockerfile ............ build prerequisites, runtime env, cache locations, one step per component
  release 7.2 (compat/rocm.yaml releases."7.2".frameworks.vllm_disagg)
    base .................... rocm/vllm-dev:ci_base-0fcd9b99..., by digest; triton pins and check
    images.wide-ep .......... the build of each: mori, amd-aiter, flydsl, vllm, vllm-router,
                              ucx, googletest, rixl, rocshmem, deepep
    └─ images.kimi-k3 ....... (extends: wide-ep; the recipe's image: kimi-k3) mori, amd-aiter,
                              flydsl, vllm 862bfd8c@k3, pip constraints, build env, the checks the
                              image must pass
          │ each names a build in
          ▼
WHAT WORKS TOGETHER (matrix, compat/rocm.yaml)
  components: each build once: its wheel or source (repo, commit), what it requires, and for
              an engine what it runs on each GPU (capabilities) -- shared by every release and model
              that names it; a fork build's note says why, the upstream PR, what retires it
  verified: . the combinations runs have proven

WHERE IT RUNS (the run names it: MAD_CLUSTER=<site>; the GPU is detected on the nodes)
  compat/sites/<site>.yaml .. scheduler, platform, fabric, mounts
    └─ compat/hardware.yaml . platforms (GPU, GPUs per node), accelerators (memory, formats it
                              computes), fabrics (rails, GID index, interfaces)

THE RECIPE CHECK meets them: the recipe's roles × the GPU's formats × what the image's vLLM build
runs on that GPU -- resolved, converted, or refused with the reason, before any engine starts.
```

Each of those files, linked:

| Scope | File | What it holds for this run |
|---|---|---|
| **What to run** | [`workloads/e2e/kimi-k3-disagg-niah.yaml`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml) | `MODEL_NAME=Kimi-K3-MXFP4`, `xP=2`, `yD=2`, its best-known registry; inherits the layers below |
| ↳ root layer | [`common/workloads/base.yaml`](../scripts/common/workloads/base.yaml) | `RECIPE_CHECK=1` (check before running), `MAD_BEST_CONFIG=1` (use the best-known configuration) |
| ↳ model family | [`common/workloads/family/kimi-k3.yaml`](../scripts/common/workloads/family/kimi-k3.yaml) | `REQUIRE_LOCAL_WEIGHTS=1`; inherits the serving method |
| ↳ ↳ serving method | [`common/workloads/serve/vllm-disagg-wide-ep.yaml`](../scripts/common/workloads/serve/vllm-disagg-wide-ep.yaml) | `RUN_MORI=1`, `WIDE_EP=1`: disaggregation over MoRI-IO, wide expert parallelism |
| ↳ benchmark | [`common/workloads/bench/niah.yaml`](../scripts/common/workloads/bench/niah.yaml) | `BENCHMARK_SCRIPT=niah`, its context lengths |
| **How the engine runs the model** | [`vllm_dissag/models.yaml`](../scripts/vllm_dissag/models.yaml) → `Kimi-K3-MXFP4` | `roles`: MXFP4 weights, FP8 activations and KV cache; `variants.gfx942`: `EP_TP_SIZE=2`, AITER MLA off, int4 conversion; `variants.gfx950`: `EP_TP_SIZE=1`, AITER MLA on, native MXFP4 |
| ↳ best-known configuration | [`workloads/e2e/best_known.example.jsonl`](../scripts/vllm_dissag/workloads/e2e/best_known.example.jsonl) | a measured configuration for this model, platform and shape, laid over the recipe |
| ↳ connector env | [`vllm_dissag/connectors/moriio.env`](../scripts/vllm_dissag/connectors/moriio.env) | how MoRI-IO moves the KV cache on this fabric |
| **What it runs in** | [`compat/rocm.yaml`](../compat/rocm.yaml) → `releases."7.2".frameworks.vllm_disagg.images.kimi-k3`, the image the Kimi-K3 recipes name (`image: kimi-k3` in [`models.yaml`](../scripts/vllm_dissag/models.yaml)) | what differs from `wide-ep`: MoRI, AITER, FlyDSL, vLLM `862bfd8c@k3` (a fork commit with the Kimi-K3 changes), pip constraints, build env, the image's checks |
| ↳ the image it extends | [`compat/rocm.yaml`](../compat/rocm.yaml) → `releases."7.2".frameworks.vllm_disagg.images.wide-ep` | the build of every other component: vllm-router, the transports; the base and triton pins are the release's (`releases."7.2".frameworks.vllm_disagg`) |
| ↳ how it is built | [`docker/vllm_disagg.ubuntu.amd.Dockerfile`](../docker/vllm_disagg.ubuntu.amd.Dockerfile) | one readable Dockerfile, every command written out, a step per component; inside the build [`rocm.py`](../scripts/common/rocm/rocm.py) writes the values the steps read to `/opt/mad/rocm.env` ([images.md](images.md)) |
| **What works together** | [`compat/rocm.yaml`](../compat/rocm.yaml) | `components:` each build once: its wheel or source (repo, commit), what it requires, a fork build's `note`; for vLLM, what it runs on each GPU (`capabilities`). `verified:` what runs have proven |
| **Where it runs** | a site profile, e.g. [`compat/sites/example-slurm-mi355x-ainic.yaml`](../compat/sites/example-slurm-mi355x-ainic.yaml) | its platform and fabric, mounts, scheduler |
| ↳ platforms, GPUs, fabrics | [`compat/hardware.yaml`](../compat/hardware.yaml) | `platforms.mi355x-ubb-8`: gfx950, 8 GPUs per node; `accelerators.gfx950`: memory, the formats it computes; `fabrics.ainic`: rails, GID index, interfaces |

### The full system it resolves to

The run's GPU picks the recipe variant and what the image is built for; everything else is the same file.
Try it: `python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942`
(then `gfx950`), and `python3 scripts/common/recipe/recipe.py check --recipes scripts/vllm_dissag/models.yaml --model Kimi-K3-MXFP4 --arch gfx942 --image kimi-k3`.

<table>
<tr><th></th><th>on gfx942 (MI300X)</th><th>on gfx950 (MI355X)</th></tr>
<tr><td>workload</td><td colspan="2"><code>RECIPE_CHECK=1 MAD_BEST_CONFIG=1 RUN_MORI=1 WIDE_EP=1 REQUIRE_LOCAL_WEIGHTS=1 BENCHMARK_SCRIPT=niah NIAH_WORDS=10000,50000,100000,200000 MODEL_NAME=Kimi-K3-MXFP4 xP=2 yD=2</code></td></tr>
<tr><td>recipe</td>
<td><pre>EP_TP_SIZE=2  GPU_ARCHS=gfx942
VLLM_ROCM_USE_AITER_MLA=0
--quantization-config
  '{"moe":{"weight":"int4_per_group_32"}}'
best-known record laid over it</pre></td>
<td><pre>EP_TP_SIZE=1  GPU_ARCHS=gfx950
VLLM_ROCM_USE_AITER_MLA=1
native MXFP4 (no conversion)
--max-num-batched-tokens 4096</pre></td></tr>
<tr><td>image</td><td colspan="2"><pre>base  rocm/vllm-dev:ci_base-0fcd9b99… (the same digest on both GPUs; built for the GPU)
mori fe12a11a@di · amd-aiter 68e42f5f@di · flydsl 0.2.4@di · vllm 862bfd8c@k3 (Kimi-K3 fork commit)
vllm-router 82dc9811@di · ucx da3fac2a@di · googletest 1.14.0@di · rixl f33a5599@di
rocshmem 9c43b232@di · deepep 0f63d3e9@di-cx7</pre></td></tr>
<tr><td>checked before it runs</td><td colspan="2">the recipe's roles against the GPU and the image's vLLM build (what that build runs on that GPU), and the nodes' GPU against the recipe's</td></tr>
</table>

### A change, side by side

An engineer wants Kimi-K3 with AITER at a newer commit and a newer vLLM. The change is two builds.
Each goes once under `components:` in [`compat/rocm.yaml`](../compat/rocm.yaml) (a wheel when one
exists, else a source build at a pinned commit; a `note` if it is not upstream's), and the image
the Kimi-K3 recipes name, `kimi-k3`, names them. The image lists only what differs from the one it
extends, so two lines change:

<table>
<tr><th><code>kimi-k3</code> in <a href="../compat/rocm.yaml"><code>compat/rocm.yaml</code></a> (<code>releases."7.2".frameworks.vllm_disagg.images</code>)</th><th>the same image, changed</th></tr>
<tr><td><pre>kimi-k3:
  extends: wide-ep
  components:
    mori: fe12a11a@di
    <b>amd-aiter: 68e42f5f@di</b>
    flydsl: 0.2.4@di
    <b>vllm: 862bfd8c@k3</b>
  pip_constraints: ["setuptools&lt;80"]
  build_env: {NVCC_THREADS: "8"}
  checks: [...]</pre></td>
<td><pre>kimi-k3:
  extends: wide-ep
  components:
    mori: fe12a11a@di
    <b>amd-aiter: &lt;new commit&gt;@di</b>
    flydsl: 0.2.4@di
    <b>vllm: &lt;new build&gt;</b>
  pip_constraints: ["setuptools&lt;80"]
  build_env: {NVCC_THREADS: "8"}
  checks: [...]</pre></td></tr>
</table>

The base, the router and the transports stay `wide-ep`'s. The cards (`IMAGE=kimi-k3`), the
workload, the recipe's flags and the checks are untouched: the same run, on a different image.
To try the builds first without editing anything, pass them as build arguments (`AITER=`, `VLLM=`);
that build says `NOT VERIFIED`. Changing `wide-ep` instead moves every image that extends it and
every model that runs on it. `python3 scripts/common/rocm/rocm.py check`, and `rocm.py resolve` for the
values a build would install, confirm the result before anything is built ([images.md](images.md)).

### How compat gets more accurate over time

The matrix grows by PRs. Each new build is added once under `components:` in
[`compat/rocm.yaml`](../compat/rocm.yaml), and every release and model can name it. A build that is
not upstream's says so in its `note` (why, the upstream PR, what retires it). A run that proves a
combination adds it to `verified`; a build no run covers says `NOT VERIFIED`. The direction over
time is fewer fork builds and fewer model overrides: when a fix lands upstream or in a wheel, the
release moves to that build and the model's override line goes. madengine can also draft new builds
from a hand-built image ([below](#from-a-build-to-the-matrix)).

## How a run puts them together

What happens from submit to the engine command, and the file behind each step. Try it with
`snapshot.py --show` (above): its `[config]` and `[recipe]` lines are these steps.

1. **Build.** `docker build` (or `madengine build`, which reads the same card fields) builds
   [`docker/vllm_disagg.ubuntu.amd.Dockerfile`](../docker/vllm_disagg.ubuntu.amd.Dockerfile) with the card's
   `ROCM`, `IMAGE` and `BASE_DOCKER` for the target GPU (`MAD_SYSTEM_GPU_ARCHITECTURE`).
   Inside the build, [`rocm.py`](../scripts/common/rocm/rocm.py) `resolve` reads the release and the
   named image (after the images it extends) in [`compat/rocm.yaml`](../compat/rocm.yaml) and writes the values each step installs
   (repository and commit, wheel URL, pip requirement) as plain shell variables to
   `/opt/mad/rocm.env`; the build prints it, headed `VERIFIED` or `NOT VERIFIED`, and it stays in the
   image as its record. Each component's commands are its own step in the Dockerfile. The
   Dockerfile's header gives the command ([images.md](images.md)).
2. **Submit.** `madengine run` (or `sbatch`) starts the card's launcher,
   [`run_xPyD_models.slurm`](../scripts/vllm_dissag/run_xPyD_models.slurm), with the card's
   `env_vars` and anything given at submit time. In the containers the role scripts read settings
   (the recipe's `env`, such as `MORIIO_MULTINODE`), not model names.
3. **Submitted values first.** [`layers.sh`](../scripts/common/config/layers.sh) `config_begin`
   records every name already set; those win over every layer below.
4. **The workload file.** `config_apply_workload` reads `MAD_CONFIG` with
   [`workload.py`](../scripts/common/config/workload.py): the file merged over its `defaults:`,
   interpolations resolved (with submitted values), its values set where nothing was submitted; its
   `recipes:`/`connectors:` laid over the launcher's.
5. **The site.** [`cluster.sh`](../scripts/common/cluster.sh) reads the site profile
   (`MAD_CLUSTER`, [`compat/sites/`](../compat/sites/)) and its platform and fabric
   ([`compat/hardware.yaml`](../compat/hardware.yaml)): GPUs per node, mounts, the RDMA rails, NCCL and
   MoRI network settings.
6. **The recipe.** [`models.py`](../scripts/common/recipe/models.py) reads the model's recipe from
   [`models.yaml`](../scripts/vllm_dissag/models.yaml) -- alias followed, the GPU's variant applied,
   memory sizes derived from the GPU, the best-known record laid over it
   ([`scripts/common/perf/`](../scripts/common/perf/)). [`recipe.py`](../scripts/common/recipe/recipe.py)
   checks every role against the GPU's formats ([`compat/hardware.yaml`](../compat/hardware.yaml)
   `accelerators`) and what the image's vLLM build runs there ([`compat/rocm.yaml`](../compat/rocm.yaml)
   `capabilities`): it resolves, converts (`mxfp4 → int4_g32` on gfx942), or refuses naming the need
   nothing meets. The recipe's env is applied over the site's and the connector's
   ([`connectors/moriio.env`](../scripts/vllm_dissag/connectors/moriio.env)).
7. **The shape.** `xP`, `yD` (or a topology spec, `MAD_TOPOLOGY`,
   [`common/topology/`](../scripts/common/topology/)) give each node its role; the allocation must match.
8. **The record.** Every value and the layer that set it is written to
   `<logs>/<job>/config.resolved.json`, and the recipe as used to `recipe.yaml`.
9. **The nodes.** [`node.sh`](../scripts/vllm_dissag/node.sh) starts each node's container with that
   environment; [`vllm_disagg.sh`](../scripts/vllm_dissag/vllm_disagg.sh) builds the role's engine
   command (and the router on the first prefill node); the benchmark
   ([`benchmark_niah.sh`](../scripts/vllm_dissag/benchmark_niah.sh)) measures it.

Which value wins, lowest first ([`layers.sh`](../scripts/common/config/layers.sh)):

```
site (cluster.sh, the site profile)  <  connector .env  <  recipe  <  topology spec
                                     <  workload file  <  submit time (the card's env_vars, --additional-context, export)
```

## Add a model card that inherits, and give it the image it needs

A new model card is a few lines of config on top of what already works: a workload that inherits
the shared layers, a recipe that inherits a validated one and changes only what the model needs, and
an image the release already has, or one that extends it and changes only what differs. The real example:
**DeepSeek-V3 with multi-token-prediction speculative decoding**, the card
[`pyt_e2e_deepseek-v3_disagg_mtp`](../scripts/vllm_dissag/models.json). Every file below is in the
repository; open them as you read.

### 1. The card registers the run

In [`scripts/vllm_dissag/models.json`](../scripts/vllm_dissag/models.json) -- a name, the launcher,
the nodes, the image and the workload; nothing about the model's tuning, the GPU or the site:

```json
{
  "name": "pyt_e2e_deepseek-v3_disagg_mtp",
  "dockerfile": "../../docker/vllm_disagg",
  "dockercontext": ".",
  "docker_build_arg": {"ROCM": "7.2", "IMAGE": "wide-ep",
                       "BASE_DOCKER": "rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70..."},
  "scripts": "run_xPyD_models.slurm",
  "tags": ["pyt", "e2e_example", "demo", "any_gpu"],
  "distributed": {"launcher": "slurm_multi", "nnodes": 2},
  "slurm": {"nodes": 2, "time": "06:00:00"},
  "env_vars": {"DOCKER_IMAGE_NAME": "<supply-your-image>",
               "MAD_CONFIG": "workloads/e2e/deepseek-v3-mtp.yaml"}
}
```

### 2. The workload inherits what it shares

[`workloads/e2e/deepseek-v3-mtp.yaml`](../scripts/vllm_dissag/workloads/e2e/deepseek-v3-mtp.yaml):

```yaml
version: 2
defaults: [../../../common/workloads/base.yaml, ../../../common/workloads/family/deepseek-v3.yaml, ../../../common/workloads/bench/accuracy.yaml]
model:
  env: {MODEL_NAME: DeepSeek-V3-MTP, MODEL_WEIGHTS_NAME: DeepSeek-V3}
```

| Inherited from | It gives |
|---|---|
| [`base.yaml`](../scripts/common/workloads/base.yaml) | the recipe check and best-known configurations |
| [`family/deepseek-v3.yaml`](../scripts/common/workloads/family/deepseek-v3.yaml) → [`serve/vllm-disagg-wide-ep.yaml`](../scripts/common/workloads/serve/vllm-disagg-wide-ep.yaml) | the DeepSeek-V3 family, served over MoRI-IO with wide expert parallelism |
| [`bench/accuracy.yaml`](../scripts/common/workloads/bench/accuracy.yaml) | the accuracy harness |
| its own | which recipe (`MODEL_NAME: DeepSeek-V3-MTP`), and the weights it serves (DeepSeek-V3's) |

### 3. The recipe inherits a validated one and changes what the model needs

In [`models.yaml`](../scripts/vllm_dissag/models.yaml), `DeepSeek-V3-MTP` is the validated
`DeepSeek-V3` recipe (its roles: FP8 weights, activations and KV cache; its env and flags) with two
changes:

```yaml
DeepSeek-V3-MTP:
  alias: DeepSeek-V3                                   # everything DeepSeek-V3's recipe says, then:
  env: {KV_CACHE_MEMORY_BYTES: null}                    # not DeepSeek-V3's fixed 20 GB KV budget...
  memory: {KV_CACHE_MEMORY_BYTES: {fraction: 0.1}}       # ...a tenth of the GPU's memory, measured on the node
  roles:
    decode: {speculative: {method: deepseek_mtp, num_speculative_tokens: 1}}   # MTP on decode only
```

A recipe can change anything a model needs this way, each in one place:

| To change | Recipe key | Real example in [`models.yaml`](../scripts/vllm_dissag/models.yaml) |
|---|---|---|
| what every role needs (weight, activation, KV formats) | `roles.default` | `Kimi-K3-MXFP4`: MXFP4 weights, FP8 activations and KV |
| what one role needs differently | `roles.prefill`, `roles.decode` | `DeepSeek-V3-MTP` (speculative decoding on decode); `DeepSeek-V3-DQ` (a checkpoint and formats per role) |
| adapters served beside the model | `roles.default.lora` | `Qwen3-32B-LoRA` |
| the environment | `env` | `DeepSeek-V3`: AITER switches, KV block size, CUDA-graph modes |
| engine flags per role and parallel mode | `prefill: {dp, tp}`, `decode: {dp, tp}` | `Kimi-K3-MXFP4`: context length, sequences, MoE conversion |
| sizes from the GPU's memory | `memory` | `DeepSeek-V3-MTP`: KV as a fraction |
| behaviour per GPU | `variants: {gfx942, gfx950}` | `Kimi-K3-MXFP4`: int4 conversion and `EP_TP_SIZE=2` on gfx942, native MXFP4 and `EP_TP_SIZE=1` on gfx950 |
| the recipe it starts from | `alias` | every example recipe |

### 4. The image the recipe names, on each GPU

DeepSeek-V3's recipe (which `DeepSeek-V3-MTP` follows by `alias`) names its image, `image: wide-ep`,
so the card passes `IMAGE=wide-ep`: release 7.2's wide-EP vLLM image
([`compat/rocm.yaml`](../compat/rocm.yaml) `releases."7.2".frameworks.vllm_disagg.images.wide-ep`). The
image builds on each GPU what is validated there:

```yaml
# compat/rocm.yaml
releases:
  "7.2":
    frameworks:
      vllm:
        base: rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70...
        ...                                      # the triton pins and their check
        images:
          wide-ep:
            components:
              mori: e31d426a@di
              amd-aiter: 0.1.16.post3@aiter-release
              flydsl: 0.2.2@di
              vllm: 1ba8a2a9@wide-ep
              vllm-router: 82dc9811@di
              ...                                # the transports
            # On gfx950 it builds what its vLLM is validated with there (the Kimi-K3 builds)
            gfx950:
              components: {mori: fe12a11a@di, amd-aiter: 68e42f5f@di, flydsl: 0.2.4@di, vllm: 862bfd8c@k3}
              pip_constraints: ["setuptools<80"]
              build_env: {NVCC_THREADS: "8"}
```

On gfx942 the image holds `wide-ep`'s builds (what the DeepSeek-V3 and Llama cards run); on
gfx950 its `gfx950:` block replaces MoRI, AITER, FlyDSL and vLLM. Built for gfx950 it installs
exactly what the `kimi-k3` image installs there (a test holds the install scripts equal). Every build
is recorded once in [`compat/rocm.yaml`](../compat/rocm.yaml): its wheel or source, how it installs,
and, for vLLM, what it runs on each GPU.

Other real ways to change an image through config:

| Change | Real example |
|---|---|
| an image with different builds | `glm-5.1` (`extends: wide-ep`), the image `GLM-5.1-FP8`'s recipe names (`image: glm-5.1`): AITER `624e4358@glm51` (the gqa64 fix GLM-5.1 needs), vLLM `094820b5@glm51`, its own base, the transports left out (`null`); its cards pass `IMAGE=glm-5.1` and the base as `BASE_DOCKER` |
| a base per GPU | release 7.2's SGLang image, `sglang-di`: the release's `base: {gfx942: lmsysorg/sglang:..., gfx950: rocm/sgl-dev:...}`; its cards pass `BASE_DOCKER_GFX942` and `BASE_DOCKER_GFX950` |
| a build on one GPU only | `sglang-di`'s MoRI `158c7e83@sglang`, whose build entry says `gpu_arch: [gfx942]`, so it is skipped on gfx950 |
| an image on its own base, adding only what the base lacks | `dsv4`, the image both DeepSeek-V4 recipes name (`image: dsv4`): the upstream vLLM ROCm nightly as base, nothing else built over it but the router `37b37a43@dsv4` and the DeepSeek-V4 fixes (`vllm-fixes`), and a check that the base brings MoRI, AITER and triton_kernels |

An image can also give its base per GPU, and add `pip_constraints`, `build_env` and `checks`; a
recipe can carry an `image:` block of its own for a one-off
([images.md](images.md#change-what-an-image-holds)).

### 5. What the run does

| | on MI300X (gfx942) | on MI355X (gfx950) |
|---|---|---|
| the recipe check | `DeepSeek-V3-MTP resolves on gfx942 with vllm@wide-ep`: FP8 as `fp8_e4m3fnuz` | `… on gfx950 with vllm@wide-ep`: FP8 as `fp8_e4m3` |
| the image | `wide-ep`'s builds | `wide-ep`'s `gfx950:` block (the Kimi-K3 builds) |
| prefill | `--kv-cache-memory-bytes 19200000000` | `--kv-cache-memory-bytes 28800000000` |
| decode | the same, plus `--speculative-config {"method":"deepseek_mtp","num_speculative_tokens":1}` | the same, plus MTP |
| switch back to the base recipe (`MODEL_NAME=DeepSeek-V3` at submit) | no MTP, the fixed `--kv-cache-memory-bytes 20000000000` | the same |

Try it:

```bash
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_deepseek-v3_disagg_mtp --env MAD_GPU_ARCH=gfx942
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_deepseek-v3_disagg_mtp --env MAD_GPU_ARCH=gfx950
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_deepseek-v3_disagg_mtp --env MAD_GPU_ARCH=gfx942 --env MODEL_NAME=DeepSeek-V3
```

### The other examples, built the same way

| Card | Inherits | Changes |
|---|---|---|
| [`pyt_e2e_deepseek-v3_dq`](../scripts/vllm_dissag/workloads/e2e/deepseek-v3-dq.yaml) | the DeepSeek-V3 workload layers; recipe `alias: DeepSeek-V3`; its image, `wide-ep` | each role its own checkpoint and formats (FP4 W4A4 prefill, W4A16 decode): runs on gfx950, refused on gfx942 naming the FP4 it cannot compute |
| [`pyt_e2e_qwen3-32b_replicas_lora`](../scripts/vllm_multinode/workloads/e2e/qwen3-32b-replicas-lora.yaml) | [`serve/replicas.yaml`](../scripts/common/workloads/serve/replicas.yaml), [`bench/lora.yaml`](../scripts/common/workloads/bench/lora.yaml); recipe `alias: Qwen3-32B` | two LoRA adapters beside the base model on every replica |
| [`pyt_e2e_qwen3-embedding_replicas`](../scripts/vllm_multinode/workloads/e2e/qwen3-embedding-replicas.yaml) | the replicas layer, [`bench/embeddings.yaml`](../scripts/common/workloads/bench/embeddings.yaml) | a pooling server |
| [`pyt_e2e_kimi-k3_helios`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-helios.yaml) | the Kimi-K3 family and recipe | a topology in GPUs on the Helios platform (a 72-GPU pool per rack), refused until the platform is brought up |
| [`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml) | the Kimi-K3 family, NIAH; recipe `Kimi-K3-MXFP4` with its variants | nothing new: one card replaces the GPU-named MI300X and MI355X cards and runs exactly what each ran |

## Change the cluster, the recipe and the image of a run

The same card, [`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/models.json), with one
thing switched each time, at submit time -- no file edited. What changes is everything that depends
on it, and nothing else:

| Switch | What the run does |
|---|---|
| **cluster**: `MAD_CLUSTER=example-slurm-mi300x-cx7` ([site](../compat/sites/example-slurm-mi300x-cx7.yaml)) | gfx942 recipe variant: `EP_TP_SIZE=2`, MoE converted to int4, `--data-parallel-size 8`; CX7 fabric (`NCCL_IB_GID_INDEX=3`, `eth0`); the best-known record for `mi300x-oam-8` applied |
| **cluster**: `MAD_CLUSTER=example-slurm-mi355x-ainic` ([site](../compat/sites/example-slurm-mi355x-ainic.yaml)) | gfx950 variant: `EP_TP_SIZE=1`, native MXFP4, `--data-parallel-size 16`, `--max-num-batched-tokens 4096`; AINIC fabric (rails `rdma0…7`, GID index 1, `eno0`); no best-known record for this platform |
| **cluster**: `MAD_CLUSTER_FILE=<your site file>` (platform `mi325x-oam-8`, fabric `thor2` from [`compat/hardware.yaml`](../compat/hardware.yaml)) | the Thor2 rails (`bnxt_re0…7`, `fenic0`); the MI300X best-known record is not applied on another platform |
| **recipe**: `MODEL_NAME=Kimi-K3` (the other Kimi-K3 recipe in [`models.yaml`](../scripts/vllm_dissag/models.yaml)) | `--kv-cache-memory-bytes 8000000000 → 40000000000`, `--max-model-len 320000 → 1000000`; the same image, the same checks |
| **recipe value**: `EP_TP_SIZE=2` on MI355X (the recipe's documented fallback) | `[config] EP_TP_SIZE=2 (submit) over the recipe's 1`; `--data-parallel-size 16 → 8` |
| **best-known off**: `MAD_BEST_CONFIG=0` | the recipe as written, without the record laid over it |
| **image**: the card's `IMAGE` (and `BASE_DOCKER`), or one component's build argument, at build time | every build, per GPU -- [above](#4-the-image-the-recipe-names-on-each-gpu) |

Try them:

```bash
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942 --env MAD_CLUSTER=example-slurm-mi300x-cx7 --print-env EP_TP_SIZE,NCCL_IB_GID_INDEX,NCCL_SOCKET_IFNAME
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950 --env MAD_CLUSTER=example-slurm-mi355x-ainic --print-env EP_TP_SIZE,NCCL_IB_HCA,NCCL_IB_GID_INDEX,NCCL_SOCKET_IFNAME
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942 --env MODEL_NAME=Kimi-K3
python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950 --env EP_TP_SIZE=2
```

### Who changes what

| To change | Edit | Owned by |
|---|---|---|
| the serving shape, benchmark, a run's values | the workload file ([`workloads/`](../scripts/vllm_dissag/workloads/)) or submit-time config | whoever runs the workload |
| how a serving method or benchmark works for everyone | a shared layer ([`scripts/common/workloads/`](../scripts/common/workloads/)) | the layer's owner |
| how the engine runs a model on each GPU | its recipe ([`models.yaml`](../scripts/vllm_dissag/models.yaml), or the file's `recipes:`) | the model's developer |
| how a KV connector behaves | its env ([`connectors/`](../scripts/vllm_dissag/connectors/)) | the connector's owner |
| what an image holds | the release and its named images ([`compat/rocm.yaml`](../compat/rocm.yaml) `releases`), which the model's recipe names, or the recipe's own `image:` block ([images.md](images.md)) | the release's owner; the model's developer |
| what works together | the matrix ([`compat/rocm.yaml`](../compat/rocm.yaml)), from builds that ran | everyone, through their runs' PRs |
| where it runs | a site profile ([`compat/sites/`](../compat/sites/)), platforms and fabrics ([`compat/hardware.yaml`](../compat/hardware.yaml)) | the site's owner |

## The workload library

A workload file says what to run and what to measure. It is madengine's layered config
(`MAD_CONFIG`, version 2), whose `defaults:` list inherits other files with OmegaConf: mappings
merge in order, the file itself on top, and `${...}` interpolations resolve after the merge
(`${model.env.TP_SIZE}`, `${oc.env:NAME,default}`). madengine resolves it at submit; without
madengine the launcher resolves it itself ([`workload.py`](../scripts/common/config/workload.py), standard library
and PyYAML), so MAD runs every example on its own. A test holds the two readers to the same
result, and anything passed through config at submit time wins over every layer.

```
scripts/common/workloads/
  base.yaml                        the root of every workload
  serve/                           how it is served (a workload inherits one)
    vllm-disagg-wide-ep.yaml         vLLM, MoRI-IO disaggregation, wide EP
    vllm-disagg-nixl.yaml            vLLM, the NIXL connector
    sglang-disagg-mori-io.yaml       SGLang, tensor parallel, KV over MoRI-IO
    sglang-disagg-dp-ep.yaml         SGLang, DP attention + EP
    replicas.yaml                    independent servers per node behind a router
  bench/                           what is measured
    sweep.yaml niah.yaml accuracy.yaml embeddings.yaml lora.yaml validate.yaml
  family/                          what is true of every workload of a model family (inherits its serve/)
    kimi-k3.yaml deepseek-v3.yaml deepseek-v4.yaml
```

| Layer | What it gives |
|---|---|
| [`base.yaml`](../scripts/common/workloads/base.yaml) | `RECIPE_CHECK=1`, `MAD_BEST_CONFIG=1` -- the root of every workload |
| [`serve/vllm-disagg-wide-ep.yaml`](../scripts/common/workloads/serve/vllm-disagg-wide-ep.yaml) | MoRI-IO disaggregation, wide EP |
| [`serve/vllm-disagg-nixl.yaml`](../scripts/common/workloads/serve/vllm-disagg-nixl.yaml) | the rixl connector (NIXL) |
| [`serve/sglang-disagg-mori-io.yaml`](../scripts/common/workloads/serve/sglang-disagg-mori-io.yaml) | SGLang disaggregation, tensor parallel, KV over MoRI-IO |
| [`serve/sglang-disagg-dp-ep.yaml`](../scripts/common/workloads/serve/sglang-disagg-dp-ep.yaml) | SGLang disaggregation, DP attention + EP |
| [`serve/replicas.yaml`](../scripts/common/workloads/serve/replicas.yaml) | independent servers per node behind a router (`PERF_TAGS` by interpolation) |
| [`bench/`](../scripts/common/workloads/bench/) (`sweep`, `niah`, `accuracy`, `embeddings`, `lora`, `validate`) | what is measured (`validate`: curl, NIAH, then the sweep, in one allocation) |
| [`family/kimi-k3.yaml`](../scripts/common/workloads/family/kimi-k3.yaml) | facts true of every Kimi-K3 workload (local weights only) |
| [`family/deepseek-v3.yaml`](../scripts/common/workloads/family/deepseek-v3.yaml) | the DeepSeek-V3 family |
| [`family/deepseek-v4.yaml`](../scripts/common/workloads/family/deepseek-v4.yaml) | the DeepSeek-V4 family: what `run_wideep.sh` sets for every DeepSeek-V4 run (router, ports, boot gate, DSV4 transfer knobs, NIAH method) |

Site facts are not here: a run names its site (`MAD_CLUSTER` / `MAD_CLUSTER_FILE`, a pipeline
context, `MAD_PLATFORM`), so one workload runs on every site.

## The examples

| Card | Model, type | Workload (inherits) | Runs on | Status |
|---|---|---|---|---|
| [`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml) | Kimi-K3, MoE MXFP4, 2P2D | family/kimi-k3 + bench/niah | gfx942, gfx950 | reproduction of `pyt_vllm_disagg_mori_kimi-k3-mxfp4` (and its MI355X twin) |
| [`pyt_e2e_llama-3.1-405b_disagg`](../scripts/vllm_dissag/workloads/e2e/llama-405b-disagg.yaml) | Llama-3.1-405B, dense FP8, 1P1D | serve/vllm-disagg-nixl + bench/sweep | gfx942 | reproduction of `pyt_vllm_disagg_nixl_llama-3.1-405b-fp8` |
| [`pyt_e2e_deepseek-r1_sglang`](../scripts/sglang_disagg/workloads/e2e/deepseek-r1-sglang.yaml) | DeepSeek-R1 on SGLang, DP + EP | serve/sglang-disagg-dp-ep + bench/sweep | gfx942, gfx950 | reproduction of `pyt_sglang_disagg_mori_dp_deepseek-r1` |
| [`pyt_e2e_qwen3-32b_sglang`](../scripts/sglang_disagg/workloads/e2e/qwen3-32b-sglang.yaml) | Qwen3-32B on SGLang, dense BF16, TP | serve/sglang-disagg-mori-io + bench/sweep | gfx942, gfx950 | reproduction of `pyt_sglang_disagg_mori_io_qwen3-32b` |
| [`pyt_e2e_deepseek-v3_disagg_mtp`](../scripts/vllm_dissag/workloads/e2e/deepseek-v3-mtp.yaml) | DeepSeek-V3, MoE FP8, 1P1D | family/deepseek-v3 + bench/accuracy | gfx942, gfx950 | demo |
| [`pyt_e2e_deepseek-v3_dq`](../scripts/vllm_dissag/workloads/e2e/deepseek-v3-dq.yaml) | DeepSeek-V3, disaggregated quantization | family/deepseek-v3 + bench/accuracy | gfx950 (refused on gfx942) | demo |
| [`pyt_e2e_kimi-k3_helios`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-helios.yaml) | Kimi-K3 on Helios, 72-GPU pools | family/kimi-k3 + bench/sweep | CDNA 5 once brought up (refused today) | demo |
| [`pyt_e2e_qwen3-32b_replicas_lora`](../scripts/vllm_multinode/workloads/e2e/qwen3-32b-replicas-lora.yaml) | Qwen3-32B, dense BF16, replicas + LoRA | serve/replicas + bench/lora | gfx942, gfx950 | demo |
| [`pyt_e2e_deepseek-v4-flash_validate`](../scripts/vllm_dissag/workloads/e2e/deepseek-v4-flash-validate.yaml) | DeepSeek-V4-Flash, MoE FP8, 4P4D (EP32) | family/deepseek-v4 + bench/validate | gfx942 | reproduction of `run_wideep.sh validate dsv4fls ep32` |
| [`pyt_e2e_deepseek-v4-pro_validate`](../scripts/vllm_dissag/workloads/e2e/deepseek-v4-pro-validate.yaml) | DeepSeek-V4-Pro, MoE FP8, 4P4D (EP32) | family/deepseek-v4 + bench/validate | gfx942 | reproduction of `run_wideep.sh validate dsv4pro ep32` |
| [`pyt_e2e_qwen3-embedding_replicas`](../scripts/vllm_multinode/workloads/e2e/qwen3-embedding-replicas.yaml) | Qwen3-Embedding-8B, embeddings | serve/replicas + bench/embeddings | gfx942, gfx950 | demo |

The cards (tags `e2e_example`, `reproduction` or `demo`, and `any_gpu` where they run on any GPU; not the
catalogs' group tags such as `vllm_disagg`, so the existing sweeps do not pick them up) hold only what registers a run -- name, image, node
count, `MAD_CONFIG` (in [`vllm_dissag/models.json`](../scripts/vllm_dissag/models.json),
[`vllm_multinode/models.json`](../scripts/vllm_multinode/models.json),
[`sglang_disagg/models.json`](../scripts/sglang_disagg/models.json)); no GPU name or GPU fact. Each card
name links to its workload file. The example recipes in
[`vllm_dissag/models.yaml`](../scripts/vllm_dissag/models.yaml) (`DeepSeek-V3-MTP`, `DeepSeek-V3-DQ`, `Qwen3-32B-LoRA`,
`Qwen3-Embedding-8B`) are aliases: each inherits a validated recipe and changes only what it shows.

## What each example proves

**Kimi-K3, disaggregated.** One card on any GPU: the recipe's gfx942 variant converts the MXFP4
experts to int4 (the roles add `--quantization-config`), its gfx950 variant runs MXFP4 natively.
Its workload points `MAD_BEST_REGISTRY` at an example registry, so on MI300X the best-known record
is laid over the recipe by default -- the launcher says so and `config.resolved.json` names it --
and `MAD_BEST_CONFIG=0` runs the recipe as written. NIAH measures long-context retrieval.

**DeepSeek-V3, MTP.** Speculative decoding as a recipe-role need, on the validated DeepSeek-V3
base recipe: only the decode role gets `--speculative-config {"method": "deepseek_mtp", ...}`. The KV budget is a tenth of one GPU's
memory, so it is 19.2 GB on MI300X and 28.8 GB on MI355X from one recipe. Accuracy harness.

**DeepSeek-V3, disaggregated quantization.** Prefill in FP4 W4A4, decode weight-only with 16-bit
activations, each from its own checkpoint (found under `MODEL_DIR_CANDIDATES`). On gfx942 the launcher refuses before anything runs,
naming the FP4 activations gfx942 cannot compute; on gfx950 each role serves its own checkpoint
under the model's served name.

**Kimi-K3 on Helios.** The topology spec sizes pools in GPUs on the Helios platform (4 GPUs per
tray, 18 trays per 72-GPU rack), places each pool in its own rack (`--segment=18` on SLURM, pod
affinity on Kubernetes) and verifies the nodes are CDNA 5. Until a base and engine build exist
for CDNA 5 the run is refused with what is missing (`recipe.py bringup --arch cdna5`).

**Llama-3.1-405B, disaggregated.** The existing NIXL card's run, written as a serving layer
(`serve/vllm-disagg-nixl.yaml`) and the sweep: the same engine commands as
`pyt_vllm_disagg_nixl_llama-3.1-405b-fp8`.

**Qwen3-32B on SGLang.** The existing MoRI-IO card's run on the SGLang layers: the same engine
commands as `pyt_sglang_disagg_mori_io_qwen3-32b`.

**Qwen3-32B, replicas with LoRA.** Eight TP-1 servers per node behind a router, each serving two
adapters beside the base model (the adapters a run names); the LoRA benchmark spreads requests over
them.

**Qwen3-Embedding-8B.** Pooling servers as replicas; embeddings throughput and latency per
concurrency.

**DeepSeek-R1 on SGLang.** The same layers, the second engine: DP attention + MoRI EP.

**DeepSeek-V4, Flash and Pro.** A workload that was never a card: `develop` runs it through its own
submit script and Dockerfile. The two cards run it on the shared layers and the model's own image
(`IMAGE=dsv4`), and
every node runs the same container and engine command as the script's job. The comparison is
below ([One workload, two paths](#one-workload-two-paths-deepseek-v4)).

## Running them

Without madengine -- the launcher reads the card's `MAD_CONFIG` itself:

```bash
export MAD_CONFIG=workloads/e2e/deepseek-v3-mtp.yaml MODEL_NAME=... DOCKER_IMAGE_NAME=...
sbatch -N 2 scripts/vllm_dissag/run_xPyD_models.slurm          # or scripts/common/k8s/submit.py --card ...
```

Through madengine:

```bash
madengine build --tags pyt_e2e_deepseek-v3_disagg_mtp --additional-context-file <site context>
madengine run --manifest-file build_manifest.json --additional-context-file <site context>
```

A CI pipeline can run either way, per site, and gets the same run: the launcher resolves the
workload itself when madengine did not.

Anything can be overridden for one run without editing a file -- submit-time values win:

```bash
madengine run --manifest-file build_manifest.json \
    --additional-context '{"slurm": {"partition": "<partition>"}, "env_vars": {"NIAH_WORDS": "2000", "MAD_BEST_CONFIG": "0", "ACC_TASKS": "/data/gsm8k.jsonl"}}'
```

## The images

Every example card builds its framework's disaggregated-serving Dockerfile,
[`docker/vllm_disagg.ubuntu.amd.Dockerfile`](../docker/vllm_disagg.ubuntu.amd.Dockerfile) or
[`docker/sglang_disagg.ubuntu.amd.Dockerfile`](../docker/sglang_disagg.ubuntu.amd.Dockerfile), with the
release (`ROCM=7.2`), the named image its model's recipe names (`IMAGE`) and that image's base
(`BASE_DOCKER`; for SGLang `BASE_DOCKER_GFX942` and `BASE_DOCKER_GFX950`). The images are release
7.2's, under `releases."7.2".frameworks.<framework>.images` in [`compat/rocm.yaml`](../compat/rocm.yaml):

| Image | Examples | What it is |
|---|---|---|
| `wide-ep` | Llama-3.1-405B, DeepSeek-V3 MTP and DQ, Qwen3 replicas | wide-EP disaggregated serving: on gfx942 the builds the DeepSeek-V3 and Llama cards run (MoRI, the AITER release wheel, vLLM `1ba8a2a9@wide-ep`, Wide-EP WRITE mode), on gfx950 its `gfx950:` block (the Kimi-K3 builds); the router and the transports (UCX, RIXL, rocSHMEM, DeepEP) |
| `kimi-k3` (`extends: wide-ep`) | Kimi-K3, Kimi-K3 on Helios | `wide-ep` with MoRI, AITER + FlyDSL, vLLM `862bfd8c@k3` (the Kimi-K3 fork commit) and its checks; `wide-ep`'s router and transports |
| `dsv4` | DeepSeek-V4 Flash and Pro | gfx942; its own base, the upstream vLLM ROCm 7.2 nightly (vLLM, AITER, MoRI from it), vllm-router `37b37a43@dsv4`, the four DeepSeek-V4 fixes baked into its vLLM (`vllm-fixes 64fe5a00@dsv4`, a fork build): nothing is built from source but the router |
| `sglang-di` | DeepSeek-R1, Qwen3-32B on SGLang | SGLang disaggregated serving on the release's base per GPU: the router, its pip packages, MoRI on gfx942 only (its build says `gpu_arch: [gfx942]`) |

The builds themselves are in [`compat/rocm.yaml`](../compat/rocm.yaml) once and shared -- the
`wide-ep` family of images uses one vllm-router build and one set of transports. Every build that is
not upstream's is a fork commit whose `note` says why; MAD holds no patch files. `wide-ep`'s
`gfx950:` block shows how far sharing goes: built for gfx950, `wide-ep` installs exactly what
`kimi-k3` installs there (the same steps, build env and pip constraints; a test holds them equal), so
the recipe check knows what each image runs by its builds, and names it `vllm@wide-ep` or
`vllm@kimi-k3`.

```bash
python3 scripts/common/rocm/rocm.py check      # the Dockerfiles, cards, recipes' image: blocks, releases and verified agree
```

A built image says what it is: `/opt/mad/rocm.env`, the values it was built with and whether a run
verified them; the commands that used them are the Dockerfile's steps.
More, with worked exercises: [images.md](images.md).

## From a build to the matrix

madengine can generalize a hand-built image: `madengine build --emit-config DIR` (with the image
probe on) matches the image's packages to the matrix and drafts entries for builds the matrix lacks.
It still writes the result as an image spec over `compat/images/`, which MAD's images no longer are
(they are the framework Dockerfiles), so MAD does not use that output today and its tests are out of
MAD until madengine writes framework-image build arguments (see the note in
[`test_e2e_examples.py`](../scripts/common/tests/test_e2e_examples.py)).

Until then a person does this step: add each new build under `components:` in
[`compat/rocm.yaml`](../compat/rocm.yaml) (with a `note` if it is not upstream's), and name it in the
named image (or the model's own `image:` block)
([A change, side by side](#a-change-side-by-side)). `rocm.py check` confirms the matrix, the
recipes and the cards agree.

## From a card to its example

The same generation, from the existing card: [`emit.py`](../scripts/common/config/emit.py)
`vllm_dissag pyt_vllm_disagg_mori_kimi-k3-mxfp4` gives the example's layers and its values --

```yaml
defaults:
- ../../../common/workloads/family/kimi-k3.yaml   # wide EP, MoRI, local weights
- ../../../common/workloads/bench/niah.yaml       # NIAH and its context lengths
model:
  env: {MODEL_NAME: Kimi-K3-MXFP4, xP: '2', yD: '2'}
```

-- everything else the card set is given by the layers or by the recipe on the GPU the card runs on
(`EP_TP_SIZE=2` is the gfx942 recipe's), and its image (the vLLM disaggregated-serving Dockerfile and `IMAGE`)
stays on the card. The example adds the
root layer (the recipe check, best-known configurations) and its best-known registry, and drops the
card's `skip_gpu_arch`, so one card runs on both GPUs: the gfx950 recipe gives that GPU its own
`EP_TP_SIZE=1`, which is what the separate MI355X card was for. `FromACardToItsExample` holds the two
equal; `snapshot.py --from-emitted` runs every card from its generated file on each GPU it runs on
and requires the same engine commands and container environment.

## One workload, two paths: DeepSeek-V4

`develop` runs DeepSeek-V4 without a card. A submit script derives the run from three words, and a
hand-written Dockerfile builds its image:

```bash
export DOCKER_IMAGE_NAME=<your-registry>/vllm-disagg:dsv4    # built from docker/vllm_disagg_gfx942_inference.dsv4.ubuntu.amd.Dockerfile
scripts/vllm_dissag/run_wideep.sh validate dsv4fls ep32 --dry-run   # BENCH MODEL TOPO -> env -> sbatch run_xPyD_models.slurm
                                                               # (prints the plan and the sbatch line; without --dry-run it submits)
```

The migrated version runs the same workload as a card. Both paths end in the same launcher
(`run_xPyD_models.slurm`), the same role script and the same recipe (`DeepSeek-V4-Flash-FP8` in
[`models.yaml`](../scripts/vllm_dissag/models.yaml)). What differs is where each value is written down:

```bash
madengine build --tags pyt_e2e_deepseek-v4-flash_validate --additional-context-file <site context>
madengine run --manifest-file build_manifest.json --additional-context-file <site context>
```

or, without madengine, with the launcher reading the card's workload file itself:

```bash
cd scripts/vllm_dissag && MAD_CONFIG=workloads/e2e/deepseek-v4-flash-validate.yaml DOCKER_IMAGE_NAME=<image> \
    sbatch -N 8 run_xPyD_models.slurm
```

| What | `run_wideep.sh` path | Card path |
|---|---|---|
| model | `MODEL` word (`dsv4fls` -> `DeepSeek-V4-Flash-FP8`) | `MODEL_NAME` in the workload file |
| shape | `TOPO` word (`ep32` -> `xP=4 yD=4`, `-N 8`) | `xP`, `yD` in the workload file; nodes on the card |
| connector, wide EP | exported (`CONNECTOR=moriio WIDE_EP=1`) | inherited: `serve/vllm-disagg-wide-ep.yaml` |
| benchmark | `BENCH` word (`validate`) | inherited: `bench/validate.yaml` |
| DeepSeek-V4 run knobs: router, discovery port 31367, the 3 h boot gate, `DSV4_*`, the NIAH method and ladder, the smoke concurrencies | one `if [[ "$MODEL_NAME" == ... ]]` block per model, mostly the same lines twice | once, for both models: `family/deepseek-v4.yaml` |
| what Flash and Pro do differently (NIAH priming; Pro's concurrencies and step timeouts on 4P4D) | inside those blocks and the `BENCH` cases | each card's workload file: a few lines |
| engine settings: KV dtype, AITER MLA, MoRI heap, CUDA-graph modes, HMA off | the recipe, and again with `-e` for four of them | the recipe only |
| walltime | a table in the script, clamped to `ASSOC_MAX_WALL` | `slurm.time` on the card |
| partition, account, nodes to use or avoid | env and flags of the script | the site context (`MAD_CLUSTER`, the pipeline's context) |
| image | [`docker/vllm_disagg_gfx942_inference.dsv4.ubuntu.amd.Dockerfile`](../docker/vllm_disagg_gfx942_inference.dsv4.ubuntu.amd.Dockerfile), built by hand, its tag passed with `--image` | the model's image (`IMAGE=dsv4` and its base as `BASE_DOCKER` on the card), built with [`docker/vllm_disagg.ubuntu.amd.Dockerfile`](../docker/vllm_disagg.ubuntu.amd.Dockerfile); the image records itself in `/opt/mad/rocm.env` |

The image, side by side. `develop`'s Dockerfile still exists. Both start from the same base and add
the same two things:

| Dockerfile | The image `dsv4` | Build in [`compat/rocm.yaml`](../compat/rocm.yaml) |
|---|---|---|
| `ARG BASE_IMAGE=vllm/vllm-openai-rocm:nightly-rocm72-83c078d...` | `base:` (the same tag, pinned by digest; the cards pass it as `BASE_DOCKER`) | -- |
| -- | MoRI, AITER, FlyDSL, vLLM and the transports: not built (the base brings them; a check says so) | -- |
| router: clone, check out `37b37a43`, `cargo +1.95 build`, install | `vllm-router: 37b37a43@dsv4` | `vllm-router` `37b37a43@dsv4` with `env: {RUST_TOOLCHAIN: "1.95"}`; the Dockerfile's router step installs that toolchain and builds with it |
| DeepSeek-V4 fixes: partial clone of the vLLM branch at `64fe5a00`, run `bake.sh` | `vllm-fixes: 64fe5a00@dsv4` | `vllm-fixes` `64fe5a00@dsv4`: the repository and commit, `env` `PATH` (the directory) and `DEST`; its `note` names the upstream PRs. The Dockerfile's vLLM-fixes step, right after vLLM, sparse-clones that directory, copies it to `DEST` and runs its `bake.sh` |
| `ENV SKIP_RUNTIME_PATCH=1 HSA_ENABLE_IPC_MODE_LEGACY=0` and the cache directories | -- | -- (at run time: `SKIP_RUNTIME_PATCH` defaults to 1 in `connectors/moriio.sh`, `HSA_ENABLE_IPC_MODE_LEGACY=0` is in `connectors/moriio.env`; the cache directories are the vLLM disaggregated-serving Dockerfile's) |
| writes `/app/versions.txt` | -- | the image keeps `/opt/mad/rocm.env`: the values it was built with, and whether a run verified them |

The image, named by both DeepSeek-V4 recipes (`image: dsv4`):

```yaml
# compat/rocm.yaml, releases."7.2".frameworks.vllm_disagg.images
dsv4:
  base: vllm/vllm-openai-rocm:nightly-rocm72-83c078d955cd6e0c63d3b12abe669c8de936a370@sha256:55968af1...
  components:
    vllm-router: 37b37a43@dsv4
    vllm-fixes: 64fe5a00@dsv4           # the DeepSeek-V4 fixes, baked into the base's vLLM
  checks:
    # The base must bring what this image does not build: mori, aiter, vllm.third_party.triton_kernels
    - ...
```

It does not extend `wide-ep`, so nothing else is built over the base. The build is the one for any
vLLM disaggregated-serving image, with `--build-arg ROCM=7.2 --build-arg IMAGE=dsv4
--build-arg BASE_DOCKER=<its base>` ([images.md](images.md#build-and-run)). When another model needs the
same router, it names the same build.

**What each node runs.** `DeepSeekV4BothPaths` in
[`test_e2e_examples.py`](../scripts/common/tests/test_e2e_examples.py) runs `run_wideep.sh validate dsv4fls ep32`
and `validate dsv4pro ep32` with `sbatch` stood in for. It takes the environment and allocation each
submits and runs the launcher on 8 stand-in nodes under that environment, then runs each card the
same way. On every node the docker flags, mounts, image and command are the same, and so is the
engine command: prefill on nodes 0-3, decode on nodes 4-7, `--data-parallel-size 32`, MoRI-EP
high-throughput on prefill and low-latency on decode, the same CUDA-graph modes, KV size and
MoRI-IO config. The container environments differ in six names, and the test holds the list:

| Name | Set by | Why it is the same run |
|---|---|---|
| `KV_CACHE_DTYPE`, `MORI_SHMEM_HEAP_SIZE`, `VLLM_ROCM_USE_AITER_MLA`, `DSV4_ENABLE_HMA` | `run_wideep.sh` only | the recipe already sets them, to the values the script passes again (the test checks they are equal) |
| `RUN_MORI`, `EP_BACKEND` | the card only | the shared wide-EP layer names the EP backend; without it the role script picks MoRI for the MoRI-IO connector, the same backend |

`test_the_model_image_is_the_dockerfile` (in the same test class) holds the model's image equal to
the Dockerfile: the base, the router commit, the DeepSeek-V4 fixes' repository and commit, and
nothing else built over the base. If the script changes, the test shows
what to move into the workload files.

The script is not removed. It keeps working, and the cards are another way to run the same job.
The table above says where each script feature lives as data. Some features belong to a site
rather than a workload, such as a staged NVMe node list or the association's walltime limit. Those
go into a site profile, so one card runs on every site.

## Maintaining workloads with inheritance

- A fact lives in one layer: a model family's (`family/kimi-k3.yaml`), a serving shape's
  (`serve/replicas.yaml`), a benchmark's (`bench/niah.yaml`). Changing it there changes every
  workload that inherits it, and the tests show what moved.
- A new workload is a few lines: its `defaults:` and what differs.
- A new GPU needs no workload change: the recipe gains a variant, the catalog an entry, the release
  a base for it (or a block for that GPU, when it builds differently there); the GPU is a build
  argument of the same Dockerfile.
- A model's own image is a few lines too: a named image in `compat/rocm.yaml` that `extends` the
  closest one and lists only what differs, named by the recipe (`image: <name>`), or for a one-off an
  `image:` block in the recipe itself; a build that is new to the matrix is added under `components:` in
  `compat/rocm.yaml`, with a `note` if it is not upstream's.
- A run-level change is config, not a file edit: submit-time env, a site profile, `--config` groups.

## How they are tested

[`test_e2e_examples.py`](../scripts/common/tests/test_e2e_examples.py) holds every example to its label -- a reproduction's
engine commands equal its source card's on every rank, every example is a reproduction or a demo --
and needs no madengine: it resolves every workload with
MAD's reader (and, when madengine is importable, checks madengine's reader agrees), and runs it
through the real launchers and role scripts (the snapshot harness's stand-ins for SLURM, Docker and
the GPUs), on each GPU it targets, asserting what it claims: the int4 conversion on gfx942 only,
the best-known record applied and switched off, MTP on decode only, the KV budget per GPU, the DQ
refusal and per-role checkpoints, the Helios topology and refusal, the replicas and their LoRA or
pooling flags, the SGLang DP flags. The snapshot suite runs every one of them and records a case for
each that takes a new path through the launchers, and the pipeline's
path-equivalence check runs every example card in STANDALONE and through madengine and requires
the same environment, directory and allocation. `PerGpuImage` holds the `wide-ep` image,
built for gfx950, equal to the `kimi-k3` image there, and different on gfx942. `DeepSeekV4BothPaths` runs
`run_wideep.sh` and the DeepSeek-V4 cards side by side and holds them to the same containers and
engine commands on every node, and holds the DeepSeek-V4 image equal to `develop`'s Dockerfile.
`rocm.py check` holds the releases and their named images, the recipes' `image:` names and blocks,
the verified list and the cards' `IMAGE`, `MODEL` and `BASE_DOCKER` consistent, and the Dockerfiles'
default bases equal to the release's.
