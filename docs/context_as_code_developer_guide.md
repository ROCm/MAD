# Context as code: developer guide

A run's whole context -- what to run, how the engine is configured on each GPU, what it runs in,
what works together, and where it runs -- is code: small files, each owned by whoever knows it,
each inheriting what it does not change. This guide shows how the pieces fit, how to add a model
card that inherits what works and changes its recipe and its stack, how a run's cluster, recipe and
stack are switched, what each change does to the run, and how what runs feeds back into the
compatibility matrix. Every result shown is produced by the real launchers and held by a test. The
high-level version is [context_as_code_user_guide.md](context_as_code_user_guide.md).

The examples: eleven workloads, six model families, two engines, every serving type MAD runs and the next GPU
generation, each written as a few lines on shared layers. Each is either a **reproduction** -- it
runs exactly the engine commands of an existing card (or, for DeepSeek-V4, of `develop`'s submit
script), and a test holds them equal -- or a **demo**
of a mechanism, with no invented setting presented as tuned. Their tests run each one through the
real launchers on each GPU it targets. Every example builds its image from a stack
([`compat/stacks/`](../compat/stacks/README.md)) with the one generic Dockerfile, on each GPU with
the stack validated there. The last sections follow the Kimi-K3 example from the existing card to
the example, and say where madengine's generalization of a hand-built image stands. How images are
built: [stacks.md](stacks.md).

How to configure a model this way, step by step: [configuring-a-model.md](configuring-a-model.md).

## Contents

- [Follow along](#follow-along)
- [How it fits together: Kimi-K3, end to end](#how-it-fits-together-kimi-k3-end-to-end)
- [How a run puts them together](#how-a-run-puts-them-together)
- [Add a model card that inherits, and give it the stack it needs](#add-a-model-card-that-inherits-and-give-it-the-stack-it-needs)
- [Change the cluster, the recipe and the stack of a run](#change-the-cluster-the-recipe-and-the-stack-of-a-run)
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
| whether a recipe runs on a GPU with an image, and why | `python3 scripts/common/recipe/recipe.py check --recipes scripts/vllm_dissag/models.yaml --model Kimi-K3-MXFP4 --arch gfx942 --image vllm-kimi-k3` (`explain` for the detail) |
| **what every node of a run does** -- the real launchers, with SLURM, Docker and the GPUs stood in for | `python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx950` (`--env NAME=VALUE` as at submit, `--nodes N`, `--print-env NAME,...` for container env) |
| the recorded paths through the launchers | [`scripts/common/tests/snapshot/cases/`](../scripts/common/tests/snapshot/cases/): one case per distinct path (connector, EP backend, DP mode, multi-node pool, ...), per node the container's env and the engine command; a card on a recorded path records nothing |
| an existing card as a workload file on the shared layers | `python3 scripts/common/config/emit.py vllm_dissag pyt_vllm_disagg_mori_kimi-k3-mxfp4` |
| the whole catalog (`compat/` as one document: matrix, deltas, features, hardware, sites) | `python3 scripts/common/catalog.py dump` |
| what a stack installs on each GPU: base, each build (wheel / source / steps), deltas, features | `python3 scripts/common/stack/stack.py show vllm-kimi-k3` |
| the plain `docker build` command for a stack | `python3 scripts/common/stack/stack.py docker vllm-kimi-k3 --arch gfx950` |
| every delta from upstream: where it lives, why, the upstream PR, what retires it | `python3 scripts/common/stack/stack.py ledger` |

## How it fits together: Kimi-K3, end to end

One run -- the card [`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/models.json) -- is
described by these files. Each is owned by whoever knows that part, and each inherits what it does
not change; nothing is copied, so a fix in any of them reaches every run built on it.

**The card** registers the run: its name, launcher, node count, image and workload. The image is
the generic Dockerfile with the stack's base and name as build arguments. Nothing about the model's
tuning or the site is here.

```json
{
  "name": "pyt_e2e_kimi-k3_disagg_niah",
  "dockerfile": "../../docker/mad_stack",
  "dockercontext": ".",
  "docker_build_arg": {
    "BASE_DOCKER": "rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70...",
    "MAD_STACK": "vllm-kimi-k3"
  },
  "scripts": "run_xPyD_models.slurm",
  "distributed": {"launcher": "slurm_multi", "nnodes": 4},
  "env_vars": {"MAD_STACK": "vllm-kimi-k3", "DOCKER_IMAGE_NAME": "<supply-your-image>",
               "MAD_CONFIG": "workloads/e2e/kimi-k3-disagg-niah.yaml"}
}
```

`BASE_DOCKER` must equal the stack's base (`stack.py check` holds every card to it). `MAD_STACK` in
`env_vars` tells the launcher which stack the image is, so it can pass the stack's features to the
containers.

The inheritance, at a glance -- each arrow is "inherits", and a value set lower overrides one set
higher:

```
THE CARD (scripts/vllm_dissag/models.json: pyt_e2e_kimi-k3_disagg_niah)
  MAD_CONFIG ──────────────▶ WHAT TO RUN
  MAD_STACK ───────────────▶ WHAT IT RUNS IN (built by docker/mad_stack.ubuntu.amd.Dockerfile)
  scripts ─────────────────▶ the launcher (run_xPyD_models.slurm)

WHAT TO RUN (workload, scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml)
  defaults:
    common/workloads/base.yaml ............ RECIPE_CHECK=1, MAD_BEST_CONFIG=1
    common/workloads/family/kimi-k3.yaml .. REQUIRE_LOCAL_WEIGHTS=1
      └─ serve/vllm-disagg-wide-ep.yaml ... RUN_MORI=1, WIDE_EP=1
    common/workloads/bench/niah.yaml ...... BENCHMARK_SCRIPT=niah, NIAH_WORDS=10000..200000
  model.env (its own) ..................... MAD_STACK=vllm-kimi-k3, MODEL_NAME=Kimi-K3-MXFP4, xP=2, yD=2,
                                            its best-known registry
          │ MODEL_NAME selects
          ▼
HOW THE ENGINE RUNS ON EACH GPU (recipe, scripts/vllm_dissag/models.yaml: Kimi-K3-MXFP4)
  roles ..................... MXFP4 weights, FP8 activations and KV cache, on every GPU
  variants.gfx942 ........... EP_TP_SIZE=2, AITER MLA off, MoE converted to int4 (--quantization-config)
  variants.gfx950 ........... EP_TP_SIZE=1, AITER MLA on, native MXFP4, --max-num-batched-tokens 4096
  + the best-known record for this model, platform and shape (MAD_BEST_REGISTRY), laid over it
  + the connector env (connectors/moriio.env), under it

WHAT IT RUNS IN (stack, compat/stacks/vllm-kimi-k3.yaml; the card: MAD_STACK=vllm-kimi-k3)
  extends: vllm-di .......... build prerequisites, runtime env, cache locations, the image's checks
  base ...................... one per GPU (gfx942, gfx950), by digest
  components ................ in order: mori, amd-aiter, flydsl, vllm, vllm-router, ucx, googletest,
                              rixl, rocshmem, deepep -- each "<component> <build>"
          │ each names a build in
          ▼
WHAT WORKS TOGETHER (matrix, compat/rocm.yaml)
  components: each build once: its wheel or source (repo, commit, steps), what it requires, and for
              an engine what it runs on each GPU (capabilities) -- shared by every stack that names it
  deltas: ... every build that is not upstream's: why, the upstream PR, what retires it
  features: . what an image can do, by build or minimum version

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
| **What it runs in** | [`compat/stacks/vllm-kimi-k3.yaml`](../compat/stacks/vllm-kimi-k3.yaml) | a base per GPU and ten builds in order: MoRI, AITER, FlyDSL, vLLM `862bfd8c@k3` (a fork commit with the Kimi-K3 changes, a declared delta), vllm-router, the transport stack |
| ↳ what every vLLM stack shares | [`compat/stacks/vllm-di.yaml`](../compat/stacks/vllm-di.yaml) | build prerequisites, runtime env, cache locations, the checks the finished image must pass |
| ↳ how it is built | [`docker/mad_stack.ubuntu.amd.Dockerfile`](../docker/mad_stack.ubuntu.amd.Dockerfile) | the one generic Dockerfile: the base, then the stack turned into plain shell scripts by [`stack.py`](../scripts/common/stack/stack.py) |
| **What works together** | [`compat/rocm.yaml`](../compat/rocm.yaml) | `components:` each build once: its wheel or source (repo, commit, steps), what it requires; for vLLM, what it runs on each GPU (`capabilities`). `deltas:` why each non-upstream build exists. `features:` what an image can do |
| **Where it runs** | a site profile, e.g. [`compat/sites/example-slurm-mi355x-ainic.yaml`](../compat/sites/example-slurm-mi355x-ainic.yaml) | its platform and fabric, mounts, scheduler |
| ↳ platforms, GPUs, fabrics | [`compat/hardware.yaml`](../compat/hardware.yaml) | `platforms.mi355x-ubb-8`: gfx950, 8 GPUs per node; `accelerators.gfx950`: memory, the formats it computes; `fabrics.ainic`: rails, GID index, interfaces |

### The full system it resolves to

The run's GPU picks the recipe variant and the image's base; everything else is the same file.
Try it: `python3 scripts/common/tests/snapshot/snapshot.py --show --card pyt_e2e_kimi-k3_disagg_niah --env MAD_GPU_ARCH=gfx942`
(then `gfx950`), and `python3 scripts/common/recipe/recipe.py check --recipes scripts/vllm_dissag/models.yaml --model Kimi-K3-MXFP4 --arch gfx942 --image vllm-kimi-k3`.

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
<tr><td>image</td><td colspan="2"><pre>base  rocm/vllm-dev:ci_base-0fcd9b99… (the GPU's digest)
mori fe12a11a@di · amd-aiter 68e42f5f@di · flydsl 0.2.4@di · vllm 862bfd8c@k3 (Kimi-K3 fork commit)
vllm-router 82dc9811@di · ucx da3fac2a@di · googletest 1.14.0@di · rixl f33a5599@di
rocshmem 9c43b232@di · deepep 0f63d3e9@di-cx7</pre></td></tr>
<tr><td>checked before it runs</td><td colspan="2">the recipe's roles against the GPU and the image's vLLM build (what that build runs on that GPU), and the nodes' GPU against the recipe's</td></tr>
</table>

### A change, side by side

An engineer wants Kimi-K3 with AITER at a newer commit and a newer vLLM. The change is two builds.
Each goes once under `components:` in [`compat/rocm.yaml`](../compat/rocm.yaml) (a wheel when one
exists, else a source build at a pinned commit; with a `deltas:` entry if it is not upstream's), and
a stack names them. A stack's `components` list replaces its parent's, so a new stack that extends
`vllm-kimi-k3` lists all ten builds; two lines differ:

<table>
<tr><th><a href="../compat/stacks/vllm-kimi-k3.yaml"><code>compat/stacks/vllm-kimi-k3.yaml</code></a></th><th>a new stack, <code>compat/stacks/&lt;your-stack&gt;.yaml</code></th></tr>
<tr><td><pre>extends: vllm-di
base:
  gfx942: rocm/vllm-dev:ci_base-0fcd9b99...
  gfx950: rocm/vllm-dev:ci_base-0fcd9b99...
setup: [...]
components:
  - mori fe12a11a@di
  <b>- amd-aiter 68e42f5f@di</b>
  - flydsl 0.2.4@di
  <b>- vllm 862bfd8c@k3</b>
  - vllm-router 82dc9811@di
  - ucx da3fac2a@di
  - googletest 1.14.0@di
  - rixl f33a5599@di
  - rocshmem 9c43b232@di
  - deepep 0f63d3e9@di-cx7
env: {...}
finish: [...]</pre></td>
<td><pre>extends: vllm-kimi-k3
components:
  - mori fe12a11a@di
  <b>- amd-aiter &lt;new commit&gt;@di</b>
  - flydsl 0.2.4@di
  <b>- vllm &lt;new build&gt;</b>
  - vllm-router 82dc9811@di
  - ucx da3fac2a@di
  - googletest 1.14.0@di
  - rixl f33a5599@di
  - rocshmem 9c43b232@di
  - deepep 0f63d3e9@di-cx7</pre></td></tr>
</table>

The base, `setup`, `env` and `finish` come from `vllm-kimi-k3` through `extends`. The card names the
new stack (`MAD_STACK` in `docker_build_arg` and `env_vars`). The workload, the recipe and the checks
are untouched: the same run, on a different image. Changing the two lines in `vllm-kimi-k3.yaml`
itself instead moves every card on that stack. `python3 scripts/common/stack/stack.py check` and
`show` confirm the result before anything is built.

### How compat gets more accurate over time

The matrix grows by PRs. Each new build is added once under `components:` in
[`compat/rocm.yaml`](../compat/rocm.yaml), and every stack can name it. A build that is not
upstream's carries a `deltas:` entry (why, the upstream PR, what retires it); `stack.py ledger` lists
them all. The direction over time is fewer deltas: when a fix lands upstream or in a wheel, the stack
moves to that build and the delta goes. madengine can also draft new builds from a hand-built image
([below](#from-a-build-to-the-matrix)).

## How a run puts them together

What happens from submit to the engine command, and the file behind each step. Try it with
`snapshot.py --show` (above): its `[config]` and `[recipe]` lines are these steps.

1. **Build.** `docker build` (or `madengine build`, which reads the same card fields) builds the
   generic [`docker/mad_stack.ubuntu.amd.Dockerfile`](../docker/mad_stack.ubuntu.amd.Dockerfile) with
   the card's `BASE_DOCKER` and `MAD_STACK` for the target GPU (`MAD_SYSTEM_GPU_ARCHITECTURE`). Inside
   the build, [`stack.py`](../scripts/common/stack/stack.py) turns the stack
   ([`compat/stacks/vllm-kimi-k3.yaml`](../compat/stacks/vllm-kimi-k3.yaml), extending
   [`vllm-di.yaml`](../compat/stacks/vllm-di.yaml)) and the builds it names in
   [`compat/rocm.yaml`](../compat/rocm.yaml) into plain shell scripts, kept in the image under
   `/opt/mad/stack/`. The image records itself in `/opt/mad/stack.json`: the stack, its builds,
   deltas, features and the versions really installed. `stack.py docker <stack> --arch <gpu>` prints
   the command.
2. **Submit.** `madengine run` (or `sbatch`) starts the card's launcher,
   [`run_xPyD_models.slurm`](../scripts/vllm_dissag/run_xPyD_models.slurm), with the card's
   `env_vars` and anything given at submit time. The launcher computes the stack's features
   (`MAD_STACK`) and passes them to the containers as `MAD_STACK_FEATURES`; the role scripts branch on
   features, not on model names.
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

## Add a model card that inherits, and give it the stack it needs

A new model card is a few lines of config on top of what already works: a workload that inherits
the shared layers, a recipe that inherits a validated one and changes only what the model needs, and
an image that inherits existing stacks and changes only what differs. The real example:
**DeepSeek-V3 with multi-token-prediction speculative decoding**, the card
[`pyt_e2e_deepseek-v3_disagg_mtp`](../scripts/vllm_dissag/models.json). Every file below is in the
repository; open them as you read.

### 1. The card registers the run

In [`scripts/vllm_dissag/models.json`](../scripts/vllm_dissag/models.json) -- a name, the launcher,
the nodes, the image and the workload; nothing about the model's tuning, the GPU or the site:

```json
{
  "name": "pyt_e2e_deepseek-v3_disagg_mtp",
  "dockerfile": "../../docker/mad_stack",
  "dockercontext": ".",
  "docker_build_arg": {
    "BASE_DOCKER": "rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70...",
    "MAD_STACK": "vllm-per-gpu"
  },
  "scripts": "run_xPyD_models.slurm",
  "tags": ["pyt", "e2e_example", "demo", "any_gpu"],
  "distributed": {"launcher": "slurm_multi", "nnodes": 2},
  "slurm": {"nodes": 2, "time": "06:00:00"},
  "env_vars": {"MAD_STACK": "vllm-per-gpu", "DOCKER_IMAGE_NAME": "<supply-your-image>",
               "MAD_CONFIG": "workloads/e2e/deepseek-v3-mtp.yaml"}
}
```

### 2. The workload inherits what it shares

[`workloads/e2e/deepseek-v3-mtp.yaml`](../scripts/vllm_dissag/workloads/e2e/deepseek-v3-mtp.yaml):

```yaml
version: 2
defaults: [../../../common/workloads/base.yaml, ../../../common/workloads/family/deepseek-v3.yaml, ../../../common/workloads/bench/accuracy.yaml]
model:
  env: {MAD_STACK: vllm-per-gpu, MODEL_NAME: DeepSeek-V3-MTP, MODEL_WEIGHTS_NAME: DeepSeek-V3}
```

| Inherited from | It gives |
|---|---|
| [`base.yaml`](../scripts/common/workloads/base.yaml) | the recipe check and best-known configurations |
| [`family/deepseek-v3.yaml`](../scripts/common/workloads/family/deepseek-v3.yaml) → [`serve/vllm-disagg-wide-ep.yaml`](../scripts/common/workloads/serve/vllm-disagg-wide-ep.yaml) | the DeepSeek-V3 family, served over MoRI-IO with wide expert parallelism |
| [`bench/accuracy.yaml`](../scripts/common/workloads/bench/accuracy.yaml) | the accuracy harness |
| its own | the stack it runs on (`MAD_STACK`), which recipe (`MODEL_NAME: DeepSeek-V3-MTP`), and the weights it serves (DeepSeek-V3's) |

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

### 4. The stack inherits existing stacks and changes what differs

The card's stack, [`compat/stacks/vllm-per-gpu.yaml`](../compat/stacks/vllm-per-gpu.yaml), is two
existing stacks chosen by GPU, with no build of its own:

```yaml
# The vLLM DI stack of each GPU, for a card that runs on either: on gfx942 the validated mori121
# stack (what the DeepSeek-V3 and Llama cards run), on gfx950 the Kimi-K3 stack (the builds the
# gfx950 vLLM is validated with). No builds of its own.
gpu_stacks:
  gfx942: vllm-mori121
  gfx950: vllm-kimi-k3
```

On gfx942 the image is [`vllm-mori121`](../compat/stacks/vllm-mori121.yaml); on gfx950,
[`vllm-kimi-k3`](../compat/stacks/vllm-kimi-k3.yaml). Both extend
[`vllm-di`](../compat/stacks/vllm-di.yaml) (what every vLLM stack shares). Every build they name is
recorded once in [`compat/rocm.yaml`](../compat/rocm.yaml): its wheel or source, how it installs,
and, for vLLM, what it runs on each GPU. Built for gfx942 it is exactly `vllm-mori121`; for gfx950,
exactly `vllm-kimi-k3` (a test holds both equal).

Other real ways to change a stack through config:

| Change | Real example |
|---|---|
| a stack with different builds, inheriting the shared one | [`vllm-glm51`](../compat/stacks/vllm-glm51.yaml): extends `vllm-di`, names AITER `624e4358@glm51` (the gqa64 fix GLM-5.1 needs) and vLLM `094820b5@glm51` |
| a base per GPU | [`vllm-kimi-k3`](../compat/stacks/vllm-kimi-k3.yaml), [`sglang-disagg`](../compat/stacks/sglang-disagg.yaml) (the card sets `BASE_DOCKER_GFX942` / `BASE_DOCKER_GFX950` when they differ) |
| a build on one GPU only | [`sglang-disagg`](../compat/stacks/sglang-disagg.yaml): MoRI `158c7e83@sglang`, whose build entry says `gpu_arch: [gfx942]`, so it is skipped on gfx950 |
| a stack on a workload's own base, adding only what the base lacks | [`vllm-dsv4`](../compat/stacks/vllm-dsv4.yaml): the upstream vLLM ROCm nightly, plus the router and the DeepSeek-V4 fixes |

A stack can also change its builds or settings on one GPU with `variants: {gfx950: {components:
[...], env: {...}}}`, merged over the stack by the same rule as `extends`; no stack uses it today.

### 5. What the run does

| | on MI300X (gfx942) | on MI355X (gfx950) |
|---|---|---|
| the recipe check | `DeepSeek-V3-MTP resolves on gfx942 with vllm@vllm-mori121`: FP8 as `fp8_e4m3fnuz` | `… on gfx950 with vllm@vllm-kimi-k3`: FP8 as `fp8_e4m3` |
| the image | the `vllm-mori121` builds | the gfx950 builds |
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
| [`pyt_e2e_deepseek-v3_dq`](../scripts/vllm_dissag/workloads/e2e/deepseek-v3-dq.yaml) | the DeepSeek-V3 workload layers; recipe `alias: DeepSeek-V3`; the per-GPU stack | each role its own checkpoint and formats (FP4 W4A4 prefill, W4A16 decode): runs on gfx950, refused on gfx942 naming the FP4 it cannot compute |
| [`pyt_e2e_qwen3-32b_replicas_lora`](../scripts/vllm_multinode/workloads/e2e/qwen3-32b-replicas-lora.yaml) | [`serve/replicas.yaml`](../scripts/common/workloads/serve/replicas.yaml), [`bench/lora.yaml`](../scripts/common/workloads/bench/lora.yaml); recipe `alias: Qwen3-32B` | two LoRA adapters beside the base model on every replica |
| [`pyt_e2e_qwen3-embedding_replicas`](../scripts/vllm_multinode/workloads/e2e/qwen3-embedding-replicas.yaml) | the replicas layer, [`bench/embeddings.yaml`](../scripts/common/workloads/bench/embeddings.yaml) | a pooling server |
| [`pyt_e2e_kimi-k3_helios`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-helios.yaml) | the Kimi-K3 family and recipe | a topology in GPUs on the Helios platform (a 72-GPU pool per rack), refused until the platform is brought up |
| [`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/workloads/e2e/kimi-k3-disagg-niah.yaml) | the Kimi-K3 family, NIAH; recipe `Kimi-K3-MXFP4` with its variants | nothing new: one card replaces the GPU-named MI300X and MI355X cards and runs exactly what each ran |

## Change the cluster, the recipe and the stack of a run

The same card, [`pyt_e2e_kimi-k3_disagg_niah`](../scripts/vllm_dissag/models.json), with one
thing switched each time, at submit time -- no file edited. What changes is everything that depends
on it, and nothing else:

| Switch | What the run does |
|---|---|
| **cluster**: `MAD_CLUSTER=example-slurm-mi300x-cx7` ([site](../compat/sites/example-slurm-mi300x-cx7.yaml)) | gfx942 recipe variant: `EP_TP_SIZE=2`, MoE converted to int4, `--data-parallel-size 8`; CX7 fabric (`NCCL_IB_GID_INDEX=3`, `eth0`); the best-known record for `mi300x-oam-8` applied |
| **cluster**: `MAD_CLUSTER=example-slurm-mi355x-ainic` ([site](../compat/sites/example-slurm-mi355x-ainic.yaml)) | gfx950 variant: `EP_TP_SIZE=1`, native MXFP4, `--data-parallel-size 16`, `--max-num-batched-tokens 4096`; AINIC fabric (rails `rdma0…7`, GID index 1, `eno0`); no best-known record for this platform |
| **cluster**: `MAD_CLUSTER_FILE=<your site file>` (platform `mi325x-oam-8`, fabric `thor2` from [`compat/hardware.yaml`](../compat/hardware.yaml)) | the Thor2 rails (`bnxt_re0…7`, `fenic0`); the MI300X best-known record is not applied on another platform |
| **recipe**: `MODEL_NAME=Kimi-K3` (the other Kimi-K3 recipe in [`models.yaml`](../scripts/vllm_dissag/models.yaml)) | `--kv-cache-memory-bytes 8000000000 → 40000000000`, `--max-model-len 320000 → 1000000`; the same stack, the same checks |
| **recipe value**: `EP_TP_SIZE=2` on MI355X (the recipe's documented fallback) | `[config] EP_TP_SIZE=2 (submit) over the recipe's 1`; `--data-parallel-size 16 → 8` |
| **best-known off**: `MAD_BEST_CONFIG=0` | the recipe as written, without the record laid over it |
| **stack**: the card's `MAD_STACK` (and its base), at build time | every build, per GPU -- [above](#4-the-stack-inherits-existing-stacks-and-changes-what-differs) |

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
| what an image holds | its stack ([`compat/stacks/`](../compat/stacks/README.md)) | the stack's owner |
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
affinity on Kubernetes) and verifies the nodes are CDNA 5. Until a stack and engine build exist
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
submit script and Dockerfile. The two cards run it on the shared layers and the `vllm-dsv4` stack, and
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

Every example card builds the one generic Dockerfile,
[`docker/mad_stack.ubuntu.amd.Dockerfile`](../docker/mad_stack.ubuntu.amd.Dockerfile), and names its
stack (`MAD_STACK`) and that stack's base (`BASE_DOCKER`):

| Stack | Examples | What it is |
|---|---|---|
| [`vllm-kimi-k3`](../compat/stacks/vllm-kimi-k3.yaml) | Kimi-K3, Kimi-K3 on Helios | extends `vllm-di`; a base per GPU (gfx942, gfx950); MoRI, AITER + FlyDSL, vLLM `862bfd8c@k3` (the Kimi-K3 fork commit), vllm-router, the rixl transport stack |
| [`vllm-mori121`](../compat/stacks/vllm-mori121.yaml) | Llama-3.1-405B | extends `vllm-di`; gfx942; the validated mori121 stack the DeepSeek-V3 and Llama cards run: the AITER release wheel, vLLM `1ba8a2a9@wide-ep` (Wide-EP WRITE mode), the same router and transports |
| [`vllm-per-gpu`](../compat/stacks/vllm-per-gpu.yaml) | DeepSeek-V3 MTP and DQ, Qwen3 replicas | `gpu_stacks`: `vllm-mori121` on gfx942, `vllm-kimi-k3` on gfx950. No build of its own |
| [`vllm-dsv4`](../compat/stacks/vllm-dsv4.yaml) | DeepSeek-V4 Flash and Pro | gfx942; the upstream vLLM ROCm 7.2 nightly as base (vLLM, AITER, MoRI from it), vllm-router `37b37a43@dsv4`, the four DeepSeek-V4 fixes baked into its vLLM (`vllm-dsv4-patches 64fe5a00@dsv4`, a declared delta). Does not extend `vllm-di`: nothing is built from source but the router |
| [`sglang-disagg`](../compat/stacks/sglang-disagg.yaml) | DeepSeek-R1, Qwen3-32B on SGLang | the SGLang release image per GPU, its pip packages, MoRI on gfx942 only (its build says `gpu_arch: [gfx942]`) |

The stacks inherit: [`vllm-di`](../compat/stacks/vllm-di.yaml) (`abstract: true`, not an image) holds
what every vLLM stack shares (build prerequisites, env, cache locations, the checks the finished
image must pass), and each stack adds its bases and the builds it installs, in order. The builds
themselves are in [`compat/rocm.yaml`](../compat/rocm.yaml) once and shared -- the vLLM stacks use one
vllm-router build and one transport stack. Every build that is not upstream's is a fork commit with
a `deltas:` entry; MAD holds no patch files. `vllm-per-gpu` shows how far sharing goes: a stack that
is two existing ones, chosen by the GPU the image is built for. Built for gfx942 it is exactly
`vllm-mori121`, for gfx950 exactly `vllm-kimi-k3` (same builds, base and steps; a test holds them
equal), so the recipe check knows what each image runs by its builds.

```bash
python3 scripts/common/stack/stack.py show vllm-per-gpu              # what it installs on each GPU
python3 scripts/common/stack/stack.py docker vllm-kimi-k3 --arch gfx950   # the plain docker build command
```

A built image says what it is: `/opt/mad/stack.json` (the stack, its builds, deltas, features and
the installed versions) and the generated scripts in `/opt/mad/stack/*.sh`. More:
[stacks.md](stacks.md).

## From a build to the matrix

madengine can generalize a hand-built image: `madengine build --emit-config DIR` (with the image
probe on) matches the image's packages to the matrix and drafts entries for builds the matrix lacks.
It still writes the result as an image spec over `compat/images/`, which MAD no longer has, so MAD
does not use that output today and its tests are out of MAD until madengine writes stacks (see the
note in [`test_e2e_examples.py`](../scripts/common/tests/test_e2e_examples.py)).

Until then a person does this step: add each new build under `components:` in
[`compat/rocm.yaml`](../compat/rocm.yaml) (with a `deltas:` entry if it is not upstream's), and name
it in a stack file in [`compat/stacks/`](../compat/stacks/README.md)
([A change, side by side](#a-change-side-by-side)). `stack.py check` confirms the matrix, the stacks
and the cards agree.

## From a card to its example

The same generation, from the existing card: [`emit.py`](../scripts/common/config/emit.py)
`vllm_dissag pyt_vllm_disagg_mori_kimi-k3-mxfp4` gives the example's layers and its values --

```yaml
defaults:
- ../../../common/workloads/family/kimi-k3.yaml   # wide EP, MoRI, local weights
- ../../../common/workloads/bench/niah.yaml       # NIAH and its context lengths
model:
  env: {MAD_STACK: vllm-kimi-k3, MODEL_NAME: Kimi-K3-MXFP4, xP: '2', yD: '2'}
```

-- everything else the card set is given by the layers or by the recipe on the GPU the card runs on
(`EP_TP_SIZE=2` is the gfx942 recipe's), and its image (the generic Dockerfile, its base and
stack) stays on the card. The example adds the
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
| image | [`docker/vllm_disagg_gfx942_inference.dsv4.ubuntu.amd.Dockerfile`](../docker/vllm_disagg_gfx942_inference.dsv4.ubuntu.amd.Dockerfile), built by hand, its tag passed with `--image` | the `vllm-dsv4` stack ([`compat/stacks/vllm-dsv4.yaml`](../compat/stacks/vllm-dsv4.yaml)), built with the generic Dockerfile; the image records itself in `/opt/mad/stack.json` |

The image, side by side. `develop`'s Dockerfile still exists. Both start from the same base and add
the same two things:

| Dockerfile | Stack | Build in [`compat/rocm.yaml`](../compat/rocm.yaml) |
|---|---|---|
| `ARG BASE_IMAGE=vllm/vllm-openai-rocm:nightly-rocm72-83c078d...` | `base: {gfx942: ...}` (the same tag) | -- |
| router: clone, check out `37b37a43`, `cargo +1.95 build`, install | `- vllm-router 37b37a43@dsv4` | `vllm-router` `37b37a43@dsv4`: the same steps |
| DeepSeek-V4 fixes: partial clone of the vLLM branch at `64fe5a00`, run `bake.sh` | `- vllm-dsv4-patches 64fe5a00@dsv4` | `vllm-dsv4-patches` `64fe5a00@dsv4`: a sparse checkout of that directory, then `bake.sh`; declared under `deltas:` with the upstream PRs |
| `ENV SKIP_RUNTIME_PATCH=1 HSA_ENABLE_IPC_MODE_LEGACY=0` and the cache directories | `env:` (the same values) | -- |
| writes `/app/versions.txt` | -- | the image writes `/opt/mad/stack.json`: the stack, its builds, deltas, features and installed versions |

The stack:

```yaml
# compat/stacks/vllm-dsv4.yaml
base:
  gfx942: vllm/vllm-openai-rocm:nightly-rocm72-83c078d955cd6e0c63d3b12abe669c8de936a370
system_packages: [git, curl, ca-certificates, libssl-dev, pkg-config]
setup: [...]                            # https apt sources; the base must bring mori, aiter, triton_kernels
components:
  - vllm-router 37b37a43@dsv4
  - vllm-dsv4-patches 64fe5a00@dsv4
env:
  SKIP_RUNTIME_PATCH: "1"               # the fixes are baked; the launcher applies none at boot
  HSA_ENABLE_IPC_MODE_LEGACY: "0"       # the base sets 1 for UCX rocm_ipc; MoRI-IO was validated with 0
  ...                                   # the cache directories
finish:
  - vllm-router --help 2>&1 | grep -q moriio
  - rm -rf /root/.mori /tmp/mori_jit_* && mkdir -p /root/.mori
```

`python3 scripts/common/stack/stack.py docker vllm-dsv4` prints the plain `docker build` command.
When another stack needs the same router, it names the same build.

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

`test_the_stack_is_the_dockerfile` (in the same test class) holds the stack equal to the
Dockerfile: the base, the router commit, the DeepSeek-V4 fixes' repository and commit, and the
runtime env. If the script changes, the test shows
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
- A new GPU needs no workload change: the recipe gains a variant, the catalog an entry, the stack a
  base for it (and, for a GPU with its own base, the generic Dockerfile its `BASE_DOCKER_<ARCH>`
  argument).
- A new stack is a few lines too: a file in `compat/stacks/` that extends `vllm-di` and lists its
  builds; a build that is new to the matrix is added under `components:` in `compat/rocm.yaml`, with
  a `deltas:` entry if it is not upstream's.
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
the same environment, directory and allocation. `PerGpuStack` holds `vllm-per-gpu` equal to the
stack of each GPU it is composed from. `DeepSeekV4BothPaths` runs `run_wideep.sh` and the DeepSeek-V4
cards side by side and holds them to the same containers and engine commands on every node, and
holds the `vllm-dsv4` stack equal to `develop`'s Dockerfile. `stack.py check` holds the matrix,
the stacks, their deltas and the cards' bases consistent.
