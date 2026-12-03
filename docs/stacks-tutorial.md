# Stacks tutorial: for users and for developers

How MAD's distributed-inference images are built, in two parts:

- **[Part 1, users](#part-1-users-run-a-card-as-before)**: you run cards. Almost nothing changed for you; this part
  shows what is the same, the one thing to know under plain `sbatch`, and how to see what an image holds.
- **[Part 2, developers](#part-2-developers-change-what-an-image-holds)**: you add models, move a component to a
  new version, or carry a fix that is not upstream yet. Worked exercises, each with the real output.

The reference is [stacks.md](stacks.md); the key list is [compat/stacks/README.md](../compat/stacks/README.md).
Every command below runs from the MAD root, offline, unless it says otherwise.

## The picture

```
card (models.json)            names the base image and the stack
  "dockerfile": "../../docker/mad_stack", "docker_build_arg": {BASE_DOCKER, MAD_STACK}
        |
        v
compat/stacks/<MAD_STACK>.yaml   the base per GPU, and which builds to install on it, in order
        |
        v
compat/rocm.yaml               how each build is installed (a wheel, or a source commit + its steps),
                               which builds are not upstream's and why (deltas), what images can do (features)
        |
        v
docker/mad_stack.ubuntu.amd.Dockerfile   one Dockerfile for every image; names no model, GPU or component
        |
        v
image                          /opt/mad/stack/*.sh (exactly what was run), /opt/mad/stack.json (what it holds)
```

Before this, each image was its own hand-written Dockerfile (four of them, 1,114 lines, mostly the same
steps). Now the Dockerfile is one, and what differs between images is a few lines of data.

---

## Part 1, users: run a card as before

### 1.1 Running a card: unchanged

Through madengine, exactly as before:

```bash
madengine build --tags pyt_vllm_disagg_mori_kimi-k3 --registry <registry> \
  --additional-context '{"docker_build_arg": {"MAD_SYSTEM_GPU_ARCHITECTURE": "gfx942"}}'
```

then run it as you do today ([multinode-running.md](multinode-running.md)). The cards changed their image
fields, not how you call them. madengine reads `dockerfile`, `dockercontext` and `docker_build_arg` from the
card as it always has.

### 1.2 Building an image without madengine

Plain Docker works. `stack.py docker` prints the command, with the stack's base filled in:

```bash
$ python3 scripts/common/stack/stack.py docker vllm-glm51
docker build -f docker/mad_stack.ubuntu.amd.Dockerfile -t mad/vllm-glm51:gfx942 \
  --build-arg BASE_DOCKER=rocm/vllm-dev:ci_base-dedbf6be8b1afa17a6220473b9c8c98242ac1c03@sha256:c513ec5e374842bc85b6757dac120385303cad7cbf1882907eb26f2d33b66d56 \
  --build-arg MAD_STACK=vllm-glm51 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
```

Run it from the MAD root (the build reads `compat/`). Before, it was
`docker build -f docker/vllm_disagg_inference.glmv5.1.ubuntu.amd.Dockerfile .`; the difference is the three
`--build-arg`s, and you never have to write them yourself.

`MAD_SYSTEM_GPU_ARCHITECTURE` is required when a stack builds for more than one GPU (an image built for the
wrong GPU fails at run time, so the build refuses to guess); a stack with one base, like `vllm-glm51`,
builds for that GPU without it.

### 1.3 Under plain `sbatch`: export `MAD_STACK` too

madengine passes a card's `env_vars`, including `MAD_STACK`, for you. When you submit the launcher yourself,
export it with the image you built:

```bash
cd scripts/vllm_dissag
sbatch -N 4 --export=ALL,MODEL_NAME=Kimi-K3-MXFP4,CONNECTOR=moriio,WIDE_EP=1,xP=2,yD=2,MAD_STACK=vllm-kimi-k3,DOCKER_IMAGE_NAME=<your image> \
  run_xPyD_models.slurm
```

The vLLM disaggregated launcher uses it to learn what the image can do (its **features**, next section) and
passes them to the containers. Without it the run still works: a script that needs a feature reads it from
the image itself (`/opt/mad/stack.json`), and an image built some other way runs as it did before.

### 1.4 What can this image do? Features

```bash
$ python3 scripts/common/stack/stack.py features vllm-glm51
router.moriio_dp_size
```

The vLLM disaggregated launcher prints the same at start (`Stack vllm-glm51: features router.moriio_dp_size`)
and passes it to every container as `MAD_STACK_FEATURES`. Scripts check features, not model names: the
MoRI-IO connector uses the multi-node peer-host layout when the image has `moriio.config_peer_hosts` ("does
this image's vLLM read peer hosts from its config?") rather than asking "is this DeepSeek-V4?". The rules
are under `features:` in [compat/rocm.yaml](../compat/rocm.yaml). `moriio.config_peer_hosts` is the first a
script branches on; `router.moriio_dp_size` is recorded for the next.

### 1.5 What is in this image?

Before you build it:

```bash
$ python3 scripts/common/stack/stack.py show vllm-glm51
stack vllm-glm51

[gfx942] base rocm/vllm-dev:ci_base-dedbf6be8b1afa17a6220473b9c8c98242ac1c03@sha256:c513ec5e...
  mori           624002c8@di                      source https://github.com/ROCm/mori.git @ 624002c897a3
  amd-aiter      624e4358@glm51                   source https://github.com/raviguptaamd/aiter.git @ 624e43586bbd
  flydsl         0.3.1@di                         steps
  vllm           094820b5@glm51                   source https://github.com/raviguptaamd/vllm.git @ 094820b5deeb
  vllm-router    82dc9811@di                      source https://github.com/raviguptaamd/router.git @ 82dc9811af17
  features: router.moriio_dp_size

deltas:
  amd-aiter 624e4358@glm51 -- personal fork (raviguptaamd): AITER with the gqa64 fix GLM-5.1 needs; upstream ROCm/aiter#4957; ...
  ...
```

After it is built, the image says so itself:

```bash
$ docker run --rm --entrypoint bash <image> -c 'cat /opt/mad/stack.json'
{
  "stack": "vllm-kimi-k3",
  "gpu_arch": "gfx942",
  "base": "rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70...",
  "components": [
    {"name": "mori", "build": "fe12a11a@di", "kind": "source",
     "source": "https://github.com/ROCm/mori.git@fe12a11a7d6c6acd0771b772366ed9ed5e0d3d44"},
    {"name": "amd-aiter", "build": "68e42f5f@di", ...},
    ...
  ],
  "deltas": [{"build": "vllm 862bfd8c@k3", "lives_in": "personal fork (raviguptaamd)", "why": "...", ...}],
  "features": ["router.moriio_dp_size"],
  "installed": {"mori": "1.2.2", "amd-aiter": "0.1.19.dev77+g68e42f5f4", "flydsl": "0.2.4",
                "vllm": "0.16.0rc2.dev5744+g862bfd8ca.rocm723", "rixl": "0.8.0", ...},
  "python": "3.12.13",
  "rocm_version": "7.2.3"
}
$ docker run --rm --entrypoint bash <image> -c 'ls /opt/mad/stack'
env.sh  finish.sh  install.sh  packages.sh  plan.json  setup.sh  stack.py
```

`/opt/mad/stack/install.sh` is exactly what the build ran, as plain shell; read it to see how any component
was built. `installed` is read from the image, not from the plan.

### 1.6 The image's environment

The stack's environment (for example `PYTORCH_ROCM_ARCH`, `AITER_JIT_DIR`) is in `/opt/mad/stack/env.sh`, and
every bash in the image loads it (`BASH_ENV`, `/etc/bash.bashrc`). The launchers start containers with
`bash -c`, so this is automatic. If you start a process **without** bash
(`docker run <image> python3 ...`), run it through bash or set what you need yourself.

### 1.7 What did not change for users

| | |
|---|---|
| Card names, tags, launchers, recipes (`models.yaml`), connector env | unchanged |
| What each node runs (the engine command) | unchanged; the snapshot harness checks every card |
| `madengine build` / `run` | unchanged |
| Base images | the same bases as before |
| Images | the same software: Kimi-K3 built both ways has identical Python packages, binaries and libraries |

---

## Part 2, developers: change what an image holds

### 2.1 Where things live

| What | Where | Example |
|---|---|---|
| An image: its base per GPU and the builds it installs, in order | `compat/stacks/<name>.yaml` (file name = `MAD_STACK`) | `vllm-kimi-k3.yaml` |
| Settings several stacks share | an `abstract: true` stack they `extends:` | `vllm-di.yaml` |
| How one build is installed | `compat/rocm.yaml`, `components: <component>: <build key>:` | `amd-aiter: 68e42f5f@di:` |
| Why a build is not upstream's, and what retires it | `compat/rocm.yaml`, `deltas:` | `vllm 862bfd8c@k3` |
| What an image can do | `compat/rocm.yaml`, `features:` | `moriio.config_peer_hosts` |
| Which project owners count as upstream | `compat/rocm.yaml`, `organizations:` | `ROCm`, `vllm-project`, ... |
| The one Dockerfile | `docker/mad_stack.ubuntu.amd.Dockerfile` | (never edited per model) |
| The tool | `scripts/common/stack/stack.py` | `show`, `docker`, `ledger`, `check`, `drift` |

### 2.2 Read a stack

```yaml
# compat/stacks/vllm-glm51.yaml
extends: vllm-di                     # start from the shared vLLM DI settings
base:
  gfx942: rocm/vllm-dev:ci_base-dedbf6be...@sha256:c513ec5e...   # the workload's own base, by digest
components:                          # "<component> <build>", installed in this order
  - mori 624002c8@di
  - amd-aiter 624e4358@glm51
  - flydsl 0.3.1@di
  - vllm 094820b5@glm51
  - vllm-router 82dc9811@di
```

and what `vllm-di` gives it:

```yaml
# compat/stacks/vllm-di.yaml
abstract: true                       # settings for other stacks; not an image
system_packages: [git, build-essential, cmake, ninja-build, ccache, libssl-dev, pkg-config]
setup: [...]                         # pip constraints, build tools
env:
  PYTORCH_ROCM_ARCH: "{gpu_arch}"     # {gpu_arch} becomes the GPU being built for
  AITER_JIT_DIR: /opt/vllm_cache/aiter_jit
  ...
finish:                              # checks the finished image must pass, then cleanup
  - '... import mori ...; print("stack OK: vllm", m.version("vllm"), ...)'
  - vllm-router --help 2>&1 | grep -q moriio
  - rm -rf /root/.mori /tmp/mori_jit_* && mkdir -p /root/.mori
```

The merge rule for `extends` (and per-GPU `variants`): `env` merges, `system_packages` add up, any other key
the child gives replaces the parent's. So a child that lists `components` lists all of them.

Each name in `components` is a build in `compat/rocm.yaml`:

```yaml
components:
  vllm:
    094820b5@glm51:
      source:
        repo: https://github.com/raviguptaamd/vllm.git
        commit: 094820b5deeb1b93733586ca8942589e385a25dc
        path: /tmp/vllm-src
        submodules: false
        steps:
          - pip uninstall -y vllm 2>/dev/null || true
          - pip install --no-deps --no-build-isolation -v .
          - cd / && rm -rf /tmp/vllm-src
```

A build is one of: `url` (a wheel), `requirement` + `index` (a pinned requirement on an index, e.g. TheRock's
torch), `source` (a commit plus its steps), or `run` (steps only, e.g. `pip install flydsl==0.3.1`). Wheels
first; a source build when no wheel exists.

### 2.3 Exercise 1: a new model on an existing image

The model runs on builds a stack already has. Nothing in `compat/` changes. In its card:

```json
"dockerfile": "../../docker/mad_stack",
"dockercontext": ".",
"docker_build_arg": {
    "BASE_DOCKER": "<the stack's base: stack.py docker <stack> prints it>",
    "MAD_STACK": "vllm-kimi-k3"
},
"env_vars": {"MAD_STACK": "vllm-kimi-k3", "MODEL_NAME": "...", ...}
```

plus its recipe in `models.yaml`, as before ([adding-a-model.md](adding-a-model.md)). If the stack has no
base for a GPU, the card skips it (`"skip_gpu_arch": "gfx950"` for a gfx942-only stack).

### 2.4 Exercise 2: a model that needs other builds

Say we want GLM-5.1 with a newer AITER, to try it before moving `vllm-glm51` itself. Create the stack:

```yaml
# compat/stacks/vllm-glm51-aiter-next.yaml
# GLM-5.1 with a newer AITER, to try it before moving the vllm-glm51 stack.
extends: vllm-glm51
components:
  - mori 624002c8@di
  - amd-aiter 0.1.29.post1@aiter-release
  - flydsl 0.3.1@di
  - vllm 094820b5@glm51
  - vllm-router 82dc9811@di
```

`check` stops you: the build does not exist yet.

```
$ python3 scripts/common/stack/stack.py check
stack.py check: stack vllm-glm51-aiter-next: component 'amd-aiter 0.1.29.post1@aiter-release' is not a build in compat/rocm.yaml components
```

### 2.5 Exercise 3: add the build

Add it once under `components:` in `compat/rocm.yaml`; every stack can use it from then on. Prefer a wheel:

```yaml
  amd-aiter:
    0.1.29.post1@aiter-release:
      url: https://github.com/ROCm/aiter/releases/download/v0.1.29.post1/<wheel file>.whl
```

When there is no wheel, a source build at a full commit, with the steps that build it:

```yaml
  amd-aiter:
    0.1.29.post1@aiter-release:
      source:
        repo: https://github.com/<owner>/aiter.git
        commit: <full 40-character sha>
        path: /tmp/aiter-src
        steps:
          - pip uninstall -y amd_aiter amd-aiter aiter 2>/dev/null || true
          - pip install --no-build-isolation --no-deps -v .
          - cd / && rm -rf /tmp/aiter-src
```

Build keys are `<version or short commit>@<origin>`. The same version can have several builds (one per
stack that needs it built differently); each is its own key. Useful entry keys: `gpu_arch: [gfx942]` (skip
on other GPUs), `submodules: false`, `sparse: [path]`, `cherry_pick: [sha]`, `system_packages`, `env`,
`requires`, `note`. A commit that is on no branch is fetched by its hash.

### 2.6 Exercise 4: the build is from a fork

If the repository's owner is not in `organizations:` (a personal fork), `check` asks for a delta:

```
$ python3 scripts/common/stack/stack.py check
stack.py check: amd-aiter 0.1.29.post1@aiter-release: built from a personal fork (someone) but declares no delta
```

Personal forks are allowed: engineers on other teams carry fixes there first. They are never anonymous. Add
the delta under `deltas:`:

```yaml
deltas:
  amd-aiter 0.1.29.post1@aiter-release:
    why: AITER 0.1.29.post1 with the GLM-5.1 gqa64 fix, ahead of its release
    upstream: ROCm/aiter#5100                 # the PR that carries it upstream, or "not yet proposed upstream"
    retires_when: an AITER release that carries the fix
```

```
$ python3 scripts/common/stack/stack.py check
stack.py check: 5 stacks, their builds, deltas and cards are consistent
$ python3 scripts/common/stack/stack.py show vllm-glm51-aiter-next
stack vllm-glm51-aiter-next

[gfx942] base rocm/vllm-dev:ci_base-dedbf6be...
  mori           624002c8@di                      source https://github.com/ROCm/mori.git @ 624002c897a3
  amd-aiter      0.1.29.post1@aiter-release       source https://github.com/someone/aiter.git @ 111111111111
  ...
```

There are no patch files in MAD: a change not yet upstream is the commit that carries it, the way it will
land upstream. `check` fails on a build with `patches`.

### 2.7 Exercise 5: move an existing image

To move every card on `vllm-glm51` to the new AITER, change one line in `compat/stacks/vllm-glm51.yaml`:

```yaml
  - amd-aiter 0.1.29.post1@aiter-release     # was: amd-aiter 624e4358@glm51
```

Cards on other stacks do not move. A build no stack names any more can be deleted from
`compat/rocm.yaml`, with its delta; if a stack still names it, `check` fails and says which.

### 2.8 Exercise 6: one GPU needs something else

When a stack is right on one GPU but needs a different build or setting on another, add a per-GPU
`variants:` block (same merge rule as `extends`):

```yaml
variants:
  gfx950:
    env: {NVCC_THREADS: "8"}
```

When a card should run on each GPU with that GPU's own validated stack, a stack can be exactly that:

```yaml
# compat/stacks/vllm-per-gpu.yaml
gpu_stacks:
  gfx942: vllm-mori121
  gfx950: vllm-kimi-k3
```

A different base per GPU is just two `base:` entries; the card then gives both
(`BASE_DOCKER_GFX942`, `BASE_DOCKER_GFX950`; `sglang-disagg` is the example), and the build picks by
`MAD_SYSTEM_GPU_ARCHITECTURE`. A build that applies to one GPU only says so on itself: `gpu_arch: [gfx942]`
(the SGLang MoRI build). A GPU whose base is new to MAD needs two lines in the generic Dockerfile (its
`BASE_DOCKER_<ARCH>` argument and stage); nothing else does.

### 2.9 Exercise 7: a new feature

When a framework gains something a launch script should use, write it down once:

```yaml
features:
  moriio.config_peer_hosts:
    why: the MoRI-IO connector reads peer hosts from kv_connector_extra_config (vllm-project/vllm#65098)
    min: {vllm: "0.34.0rc1.dev571"}         # any stack whose vLLM is at least this
  router.moriio_dp_size:
    why: vllm-router takes --moriio-dp-size (vllm-project/router#181)
    builds: ["vllm-router 82dc9811@di"]     # or the builds that carry it before a release
```

and branch on it in the role script, as `scripts/vllm_dissag/connectors/moriio.sh` does:

```bash
if _mad_feature moriio.config_peer_hosts; then ...
```

`_mad_feature` reads `MAD_STACK_FEATURES` (the launcher's) or, when that is empty, the image's own
`/opt/mad/stack.json`.

Every stack that matches gets it, now and when its builds later move past the version. Never branch on the
model name for something that is a property of the image.

### 2.10 Build it and check it

```bash
python3 scripts/common/stack/stack.py docker vllm-glm51-aiter-next      # the command
docker build ...                                                        # run it
docker run --rm --entrypoint bash <image> -c 'cat /opt/mad/stack.json'   # what it holds
```

The build runs the stack's `finish` checks; a failing check fails the build. Checks run on a build host
that may have no GPU, so they import what does not touch the GPU (MoRI) and read the rest from package
metadata (`importlib.metadata.version("vllm")`): importing `aiter` or `vllm` probes the GPU and fails there.

The steps run as plain shell in `/opt/mad/stack/install.sh`; to debug one, resolve the stack and read it
without Docker:

```bash
python3 scripts/common/stack/stack.py resolve vllm-glm51 --arch gfx942 --out /tmp/glm51-stack
less /tmp/glm51-stack/install.sh
```

### 2.11 Before you open a PR

```bash
python3 scripts/common/stack/stack.py check           # stacks, builds, deltas, cards agree
bash scripts/common/tests/run_offline.sh              # everything, including check and the stack tests
```

`check` catches: a component that is not a build; a fork build without a delta; a delta missing why /
upstream / retires_when; a patch; a card whose base is not its stack's; a card that does not skip a GPU its
stack cannot build; a stack defined twice. The snapshot harness shows whether any card's per-node command
changed.

### 2.12 Seeing every difference from upstream

```bash
$ python3 scripts/common/stack/stack.py ledger
amd-aiter 624e4358@glm51
  lives in:     personal fork (raviguptaamd)  https://github.com/raviguptaamd/aiter.git@624e43586bbdb33617812ff1de5abce83d42db65
  why:          AITER with the gqa64 fix GLM-5.1 needs
  upstream:     ROCm/aiter#4957
  retires when: an AITER release with ROCm/aiter#4957
  used by:      vllm-glm51
...
```

### 2.13 Tracking drift from upstream (online)

A stack can name the upstream recipe it follows (optional):

```yaml
upstream:
  recipe: {repo: https://github.com/vllm-project/vllm, path: docker/Dockerfile.rocm_base, ref: <commit>}
  track: main
  pins: {MORI_BRANCH: mori, AITER_BRANCH: amd-aiter}
```

```
$ python3 scripts/common/stack/stack.py drift vllm-kimi-k3
stack vllm-kimi-k3
  follows https://github.com/vllm-project/vllm docker/Dockerfile.rocm_base @ 9a7ae4b80866; compared with main: recipe changed
    ARG AITER_BRANCH: v0.1.19 -> v0.1.29.post1
    ARG MORI_BRANCH: v1.1.0 -> v1.2.4
    ...
  MORI_BRANCH      ours mori fe12a11a@di; upstream pinned v1.1.0 at the commit followed, v1.2.4 now: differs from upstream now
  AITER_BRANCH     ours amd-aiter 68e42f5f@di; upstream pinned v0.1.19 at the commit followed, v0.1.29.post1 now: differs from upstream now
  delta vllm-router 82dc9811@di: vllm-project/router#181 closed without merging -- the delta has no path upstream
```

It tells you when upstream has moved, and when a delta can retire (its PR merged) or cannot (closed without
merging). Moving a pin stays your decision, made in the stack. It needs network access; set `GITHUB_TOKEN`
to lift GitHub's 60-requests-an-hour limit.

### 2.14 Rules of thumb

- New model: name an existing stack if one fits; otherwise a new stack that `extends:` the closest one.
- New version of a component: a new build once in `compat/rocm.yaml`, then one line per stack that wants it.
- A wheel beats a source build; a release beats a commit; upstream beats a fork. When you cannot, declare it.
- Never a new per-model Dockerfile, a patch file, or a branch on a model name.
- `check` and the offline suite before every PR.
