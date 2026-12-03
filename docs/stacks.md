# Stacks: one Dockerfile, the workload's base, AMD's builds in compat/rocm.yaml

This page explains how MAD's distributed-inference images are built, why, and how to use and change
them. For a walk-through with exercises, see [stacks-tutorial.md](stacks-tutorial.md). Read "Why" and "How a build works" first; the reference sections follow.

- [Why](#why)
- [How a build works](#how-a-build-works)
- [Wheels first; source builds when there is no wheel](#wheels-first-source-builds-when-there-is-no-wheel)
- [How a run uses it: features](#how-a-run-uses-it-features)
- [Deltas: specialization is allowed, never anonymous](#deltas-specialization-is-allowed-never-anonymous)
- [What stays the same](#what-stays-the-same)
- [Limits](#limits)
- [Build an image](#build-an-image)
- [Use it in a card](#use-it-in-a-card)
- [Add or change a stack](#add-or-change-a-stack)
- [Add a feature](#add-a-feature)
- [See every difference from upstream](#see-every-difference-from-upstream)
- [Track drift from upstream's recipes](#track-drift-from-upstreams-recipes)

## Why

MAD is a hub of recipes: AMD's out-of-the-box best-performance versions of how upstream builds and runs
each workload, easy to read, run and change, with or without madengine.

The distributed-inference images used to be one self-contained Dockerfile per model, GPU or family.
Each worked, but most of each file was the same as the next (clone MoRI, AITER, vLLM, the router, UCX,
RIXL, rocSHMEM, DeepEP; patch; build), and nobody could tell what differed from upstream, why, or when
the difference could go. A spec from which madengine generated the Dockerfile centralized that
knowledge but hid the recipe behind a tool many users do not run.

Stacks keep each image self-contained and generalize it across every axis:

| | Per-model Dockerfiles (before) | Stacks (now) |
|---|---|---|
| The Dockerfile | one per model / GPU / family, hundreds of lines each | **one**, [`docker/mad_stack.ubuntu.amd.Dockerfile`](../docker/mad_stack.ubuntu.amd.Dockerfile); it names no model, GPU or component |
| The base image | the workload's own | **the same**: the workload's own, known-working base, kept as is |
| What goes on the base | hard-coded in each file | **a stack, one small file in [`compat/stacks/`](../compat/stacks/README.md)**: builds from [`compat/rocm.yaml`](../compat/rocm.yaml), in order |
| How a component is installed | written out in each file | **wheels first**; a source build at a pinned commit when no wheel exists, its steps in the build entry |
| Changes not yet upstream | patches and `sed` in the Dockerfile | **a commit (any fork), declared as a delta** with why, the upstream PR, and what retires it |
| What the image can do | scripts guess from the model name | **features**: rules in `compat/rocm.yaml`; scripts ask "does this image have X?" |
| Needs | Docker (or madengine) | **Docker** (or madengine) |

The bases stay what each workload uses: they carry packages and settings the workloads need, and many
workloads share one. MAD adds AMD's builds on top of them.

## How a build works

A card gives the generic Dockerfile two things -- the base image and a stack name:

```
docker build -f docker/mad_stack.ubuntu.amd.Dockerfile -t mad/vllm-kimi-k3:gfx942 \
  --build-arg BASE_DOCKER=rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70... \
  --build-arg MAD_STACK=vllm-kimi-k3 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
```

The stack is one file, named for it, in [`compat/stacks/`](../compat/stacks/README.md):

```yaml
# compat/stacks/vllm-di.yaml -- what every vLLM DI stack shares
abstract: true
system_packages: [git, build-essential, cmake, ninja-build, ...]
setup: [touch /etc/pip-constraints.txt, pip install meson==0.64.0 'pybind11[global]' ...]
env: {PYTORCH_ROCM_ARCH: "{gpu_arch}", AITER_JIT_DIR: /opt/vllm_cache/aiter_jit, ...}
finish: ["python3 -c 'import mori ...'", vllm-router --help | grep -q moriio, ...]
```

```yaml
# compat/stacks/vllm-kimi-k3.yaml
extends: vllm-di
base: {gfx942: rocm/vllm-dev:ci_base-0fcd9b99...@sha256:..., gfx950: ...}
components:                   # "<component> <build>", installed in this order
  - mori fe12a11a@di
  - amd-aiter 68e42f5f@di
  - flydsl 0.2.4@di
  - vllm 862bfd8c@k3          # a fork commit: declared under deltas
  - vllm-router 82dc9811@di
  - ucx da3fac2a@di
  ...
```

Each build is an entry under `components:` in [`compat/rocm.yaml`](../compat/rocm.yaml), shared by
every stack -- the same entries madengine reads:

```yaml
components:
  vllm:
    862bfd8c@k3:
      source:
        repo: https://github.com/<owner>/vllm.git
        commit: 862bfd8ca4db78b9cbcbcf9ec6013638e3ae6543
        path: /tmp/vllm-src
        steps:
          - pip uninstall -y vllm 2>/dev/null || true
          - pip install --no-deps --no-build-isolation -v .
```

Inside the build:

```
1. resolve   (a throwaway stage on the base): scripts/common/stack/stack.py turns the stack into
             plain shell scripts -- env.sh, setup.sh, packages.sh, install.sh, finish.sh -- and
             refuses a base other than the stack's
2. the image (on the base): setup, system packages, the components in order, finish (checks the
             image must pass, cleanup), then /opt/mad/stack.json: the stack, its builds, deltas,
             features and the versions really installed
```

The scripts stay in the image under `/opt/mad/stack/`, so anyone can read exactly what was installed
and how. The stack's `env` reaches every bash in the image (`BASH_ENV`, `/etc/bash.bashrc`).

A component the stack does not list stays as the base ships it. The GPU comes from
`MAD_SYSTEM_GPU_ARCHITECTURE` (madengine passes it). It is required when a stack builds for several
GPUs -- an image built for the wrong one fails at run time -- and inferred when the stack has one base.
A stack can name a different base per GPU (SGLang does), change its builds or settings on one GPU
(`variants`), and a build that applies only to some GPUs says so itself (`gpu_arch: [gfx942]`) and is
skipped on the others.

## Wheels first; source builds when there is no wheel

A component goes in the cheapest reproducible way that exists, in this order:

1. **A wheel** (`url`, with `sha256` when known) or **a pinned requirement on an index** (`requirement`
   + `index`, e.g. TheRock's torch). A separate team builds ROCm wheels; when one exists for a build,
   the stack uses it.
2. **A source build at a pinned commit** (`source`: repo, commit, steps) when no wheel exists yet. The
   commit makes it reproducible; nothing has to be published or hosted.
3. **Steps** (`run`) for what is neither (a release tarball, a `pip install name==version`).

Moving a component from 2 to 1 is a one-line change in the stack (the build it names).

## How a run uses it: features

The launch scripts used to decide behaviour from the model name, e.g. "DeepSeek-V4 uses the multi-node
MoRI-IO layout". What that meant was "this image's vLLM reads peer hosts from its MoRI-IO config
(vLLM #65098)". A feature writes that down once:

```yaml
features:
  moriio.config_peer_hosts:
    why: the MoRI-IO connector reads peer hosts from kv_connector_extra_config (vllm-project/vllm#65098)
    min: {vllm: "0.34.0rc1.dev571"}         # any stack whose vLLM is at least this
  router.moriio_dp_size:
    why: vllm-router takes --moriio-dp-size (vllm-project/router#181)
    builds: ["vllm-router 82dc9811@di"]     # or a build that carries it before a release
```

The role script asks the real question (`_mad_feature moriio.config_peer_hosts`). A card names its
stack (`MAD_STACK`); the launcher computes its features and passes them to the containers
(`MAD_STACK_FEATURES`); the image also records them, re-evaluated on the versions it really holds, in
`/opt/mad/stack.json`. When a stack's vLLM moves past the release that adds a feature, every card on it
gets the behaviour, with no code change.

## Deltas: specialization is allowed, never anonymous

Best performance often needs something not yet upstream, and a model's first version in MAD often
needs specific builds. That is allowed; it must be declared. Every build from outside a project
organization (`organizations:` in `compat/rocm.yaml`) is a delta, and says:

- **where it lives**: read from its repository (upstream, or a personal fork -- allowed: engineers on
  other teams carry fixes there first);
- **why** it exists;
- **the upstream PR** that carries it (or "not yet proposed upstream");
- **what retires it** (a release).

MAD holds no patch files: a change lives as a commit, the way it will land upstream. `stack.py check`
fails on a fork build without a delta, and on any `patches`.

The direction over time is fewer deltas and more shared builds: a fix lands upstream or in a wheel, the
stack moves to that build, and the delta goes.

## What stays the same

- Cards (`models.json`), recipes (`models.yaml`) and the launchers work as before. A card on the
  generic Dockerfile has `"dockerfile": "../../docker/mad_stack"`, `"dockercontext": "."`, and its base
  and stack in `docker_build_arg` (plus `MAD_STACK` in `env_vars` for the launcher).
- Users run the same commands: `docker build` with build args, or madengine. Nobody has to run
  `stack.py`; it is for reading and maintaining stacks.
- Every card's per-node engine commands are unchanged (the snapshot harness checks it).
- madengine keeps working, and is optional.

## Limits

- **The environment reaches bash.** The launchers start every container with `bash -c`, which reads
  the stack's `env.sh`. A process started without bash (`docker run <image> python3 ...`) does not see
  it: run it through bash, or pass the variables yourself.
- **Builds with `exclude`** (a wheel installed without some of its declared dependencies) go in with
  `--no-deps` and then the wheel's other requirements.
- **A new GPU with its own base** needs two lines in the generic Dockerfile (its `BASE_DOCKER_<ARCH>`
  argument and stage); every other change is in `compat/stacks/` and `compat/rocm.yaml`.

## Build an image

From the MAD root, with Docker:

```bash
python3 scripts/common/stack/stack.py docker vllm-kimi-k3 --arch gfx942   # prints the docker build command
```

or through madengine, which reads the same card fields. To see what a stack is before building it:

```bash
python3 scripts/common/stack/stack.py show vllm-kimi-k3    # base, each build (wheel / source / steps), deltas, features
```

## Use it in a card

```json
"dockerfile": "../../docker/mad_stack",
"dockercontext": ".",
"docker_build_arg": {
    "BASE_DOCKER": "<the stack's base>",
    "MAD_STACK": "vllm-kimi-k3"
},
"env_vars": {"MAD_STACK": "vllm-kimi-k3", ...}
```

A stack with a different base per GPU also sets `BASE_DOCKER_GFX942` / `BASE_DOCKER_GFX950`. The
offline suite (`stack.py check`) keeps every card's bases equal to its stack's.

## Add or change a stack

A stack is a file in `compat/stacks/` (the file name is the stack's name); the builds, deltas and
features it uses are in `compat/rocm.yaml`, shared by every stack.

- **Change a component**: add its build under `components:` in `compat/rocm.yaml` (a wheel if there
  is one, else a source build at a commit with its steps) and name it in the stack's file. Nothing
  else moves.
- **A change not yet upstream**: build from the commit that carries it and add a `deltas:` entry (why,
  upstream, retires_when).
- **A new model on an existing stack**: nothing here; its card names the stack.
- **A new model that needs other builds**: a new stack file, usually `extends:` an existing one and listing
  its own components. Settings: `env` merges with the parent's, `system_packages` add up, any other
  key replaces the parent's.
- **A new workload on a new base**: a new stack file with its `base`.
- **Different builds on one GPU**: `variants: {gfx950: {components: [...], env: {...}}}`, merged over
  the stack by the same rule as `extends`.
- **One card, each GPU's own stack**: `gpu_stacks: {gfx942: vllm-mori121, gfx950: vllm-kimi-k3}` (the
  `vllm-per-gpu` stack): on each GPU the image is exactly that GPU's stack.

Then `bash scripts/common/tests/run_offline.sh` (includes `stack.py check` and the stack tests).

## Add a feature

Add one rule under `features:` (`min` versions, or `builds` that carry it before a release) and branch
on it in the role script with `_mad_feature <name>`. Every stack that matches gets it.

## See every difference from upstream

```bash
python3 scripts/common/stack/stack.py ledger    # every delta: where it lives, why, the upstream PR, what retires it, which stacks use it
python3 scripts/common/stack/stack.py check     # the matrix, stacks and cards are consistent
```

## Track drift from upstream's recipes

Deltas cover what MAD builds differently on purpose. Drift is what changes on its own: upstream's
recipe moves on (a newer AITER or MoRI, another base, other build arguments), or a delta's upstream
PR merges -- or closes without merging, and the delta has no way to retire. A stack can name the
upstream recipe it follows; this is optional, and only a stack that does is tracked:

```yaml
# compat/stacks/vllm-kimi-k3.yaml
upstream:
  recipe: {repo: https://github.com/vllm-project/vllm, path: docker/Dockerfile.rocm_base, ref: 9a7ae4b8...}
  track: main                                     # what "now" is: a branch or tag (default main)
  pins: {MORI_BRANCH: mori, AITER_BRANCH: amd-aiter}   # the recipe's build argument -> our component
```

`ref` is the upstream commit the stack follows (for vLLM, the commit its vLLM build sits on).
`stack.py drift` (online) reports, per stack: whether the recipe changed since `ref` and which
component arguments moved; for each pin, our build, what the recipe pinned at `ref` and what it pins
now; and for each delta with an upstream PR (`owner/repo#N` in its `upstream`), whether that PR is
open, merged (the delta can retire) or closed without merging (the delta has no path upstream).

```bash
python3 scripts/common/stack/stack.py drift                 # every stack with an upstream recipe
python3 scripts/common/stack/stack.py drift vllm-kimi-k3 --verbose --json
python3 scripts/common/stack/stack.py drift --fail          # exit 1 on any drift (for a scheduled job)
```

```
stack vllm-kimi-k3
  follows https://github.com/vllm-project/vllm docker/Dockerfile.rocm_base @ 9a7ae4b80866; compared with main: recipe changed
    ARG AITER_BRANCH: v0.1.19 -> v0.1.29.post1
    ARG MORI_BRANCH: v1.1.0 -> v1.2.4
    ...
  MORI_BRANCH      ours mori fe12a11a@di; upstream pinned v1.1.0 at the commit followed, v1.2.4 now: differs from upstream now
  delta vllm-router 82dc9811@di: vllm-project/router#181 closed without merging -- the delta has no path upstream
```

It reads recipe files from GitHub, resolves tags with `git ls-remote`, and asks the GitHub API for PR
states (60 requests an hour without a token; it uses `GITHUB_TOKEN` when set). It is a report: it
never changes a stack, and the offline suite does not run it (`stack.py check` only holds the
`upstream:` block to its shape). Moving a pin is a person's decision, made in the stack.

