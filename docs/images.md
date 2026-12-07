# Images: one Dockerfile per framework, compatibility in compat/rocm.yaml

How MAD builds its vLLM and SGLang images, and how to use and change them. Three parts:

- [How it works](#how-it-works): the pieces and why.
- [Part 1, users](#part-1-users-build-and-run-as-before): almost nothing changed; what to know.
- [Part 2, developers](#part-2-developers-change-what-an-image-holds): worked exercises, each with
  real output.

## How it works

```
docker/vllm.ubuntu.amd.Dockerfile        one Dockerfile per framework, every command written out; a step
docker/sglang.ubuntu.amd.Dockerfile      per component, in build order; targets: single node, and DI on top
        |  each step installs what these values say
        v
/opt/mad/rocm.env  MORI_REPO=... MORI_COMMIT=... AITER_URL=... FLYDSL_REQUIREMENT=... VLLM_COMMIT=...
        ^  written once, early in the build, by scripts/common/rocm/rocm.py, from
        |
compat/rocm.yaml   releases.<rocm>.frameworks.<framework>   the base, and the default build of each component
                   components                               each build's values: a repo and commit, a URL,
                                                            or a pip requirement (and its note)
                   verified                                 the combinations a run has shown to work
        +
models.yaml        <model>.image                            what a model needs differently (optional)
        +
build arguments    MAD_SYSTEM_GPU_ARCHITECTURE, TARGET, MODEL, ROCM, and one per component: these win
```

**The Dockerfile says how; the yaml says what.** Each framework has one Dockerfile, written out step
by step: the environment, the build tools, then one `RUN` per component in build order, with the
commands that clone, build and install it. Single-node serving is one target (`vllm`, `sglang`);
disaggregated serving is a second target on top of it (`vllm-di`, `sglang-di`) that adds the router
and the KV transports. There is no Dockerfile per model, and none per GPU: the GPU is a build argument.
The steps read their values (which repository and commit, which wheel, which version) from plain
shell variables.

**`rocm.py` only reconciles values.** Early in the build, `scripts/common/rocm/rocm.py` reads
`compat/rocm.yaml`, the model's `image:` block and the build arguments, and writes those variables to
`/opt/mad/rocm.env`. It runs no build command and nobody runs it to build or launch anything. The
build prints the file, with whether a run has verified the combination, and it stays in the image.

**`compat/rocm.yaml` holds only what nothing else says.** Per ROCm release and framework: the base
image and the build of each component to use. Per build: its values (a repository and commit, a wheel
URL, or a pip requirement), what a wheel's metadata gets wrong (`requires`, `exclude`), and which
combinations runs have verified. A build from a fork says so in its `note`: why, the upstream PR, and
what retires it. There are no patch files.

**A model changes only what it needs.** A model's recipe in `models.yaml` can carry an `image:` block
that overrides components (or the base) for that model. Kimi-K3 builds vLLM from its fork commit and
AITER at a newer commit; everything else is the release's. When the fork's change lands upstream,
deleting the override line returns the model to the release's build.

**The order of precedence**, highest first: a build argument (a developer, by hand) > the model's
`image:` > the release's block for this GPU > the release's defaults. A build that no run in
`verified` covers says `NOT VERIFIED` and builds anyway; a release, model or build that does not exist
stops the build and says what exists.

---

## Part 1, users: build and run as before

### 1.1 Through madengine: unchanged

```bash
madengine build --tags pyt_vllm_disagg_mori_kimi-k3 --registry <registry> \
  --additional-context '{"docker_build_arg": {"MAD_SYSTEM_GPU_ARCHITECTURE": "gfx942"}}'
```

The cards carry their image fields (`dockerfile`, `dockercontext`, `docker_build_arg`); madengine reads
them as always. Run as you do today ([multinode-running.md](multinode-running.md)).

### 1.2 With plain Docker

From the MAD root:

```bash
# vLLM, disaggregated serving, the release's default builds (DeepSeek-V3/R1, Llama, gpt-oss cards)
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm-di:gfx942 \
  --build-arg TARGET=vllm-di --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .

# Kimi-K3's image: the same command and the model
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm-di:kimi-k3-gfx942 \
  --build-arg TARGET=vllm-di --build-arg MODEL=Kimi-K3 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .

# SGLang, disaggregated serving
docker build -f docker/sglang.ubuntu.amd.Dockerfile -t mad/sglang-di:gfx950 \
  --build-arg TARGET=sglang-di --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx950 .
```

A model whose recipe names its own base (GLM-5.1) also needs that base:
`--build-arg BASE_IMAGE=<the base in its image: block>`. `MAD_SYSTEM_GPU_ARCHITECTURE` is required:
an image built for the wrong GPU fails at run time.

The build prints the values it installs, and whether a run has verified them:

```
# vllm vllm-di on ROCm 7.2 for gfx942, MODEL=Kimi-K3
# base rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70...
# VERIFIED: 2P/2D NIAH 10K-900K (PR #193); ...
export MORI_BUILD=fe12a11a@di
export MORI_REPO=https://github.com/ROCm/mori.git
export MORI_COMMIT=fe12a11a7d6c6acd0771b772366ed9ed5e0d3d44
export AITER_BUILD=68e42f5f@di
export AITER_REPO=https://github.com/ROCm/aiter.git
export AITER_COMMIT=68e42f5f461556596ae294200f1a3f13378c8582
export FLYDSL_BUILD=0.2.4@di
export FLYDSL_REQUIREMENT=flydsl==0.2.4
export VLLM_BUILD=862bfd8c@k3
...
```

### 1.3 What is in an image

```bash
docker run --rm --entrypoint cat <image> /opt/mad/rocm.env
```

The same file: the framework, release, GPU, model and base; each component's build and its values;
and whether the combination was verified. What the build ran with them is the Dockerfile.

### 1.4 What did not change

| | |
|---|---|
| Card names, tags, launchers, recipes' serve flags and env | unchanged |
| What each node runs (the engine command) | unchanged; the snapshot harness checks every card |
| `madengine build` / `run` | unchanged |
| Base images and the software in the images | the same; each component installs as before |

---

## Part 2, developers: change what an image holds

### 2.1 Where things live

| What | Where |
|---|---|
| How a component installs (the commands) | its step in `docker/<framework>.ubuntu.amd.Dockerfile` |
| A release's base and default builds per framework | `compat/rocm.yaml` `releases.<rocm>.frameworks.<framework>` |
| A build's values (repo and commit, URL, requirement) | `compat/rocm.yaml` `components.<component>.<build key>` |
| What a model needs differently | `scripts/<launcher>/models.yaml` `<model>.image` |
| What runs have verified | `compat/rocm.yaml` `verified` |
| The check that they agree | `python3 scripts/common/rocm/rocm.py check` (in the offline suite) |

### 2.2 Read a release, a build, and its step

```yaml
# compat/rocm.yaml
releases:
  "7.2":
    frameworks:
      vllm:
        base: rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70...
        components:
          mori: e31d426a@di
          amd-aiter: 0.1.16.post3@aiter-release
          flydsl: 0.2.2@di
          vllm: 1ba8a2a9@wide-ep
          vllm-router: 82dc9811@di      # the vllm-di target
          ucx: da3fac2a@di
          ...
components:
  amd-aiter:
    0.1.16.post3@aiter-release:
      url: https://github.com/ROCm/aiter/releases/download/v0.1.16.post3/amd_aiter-0.1.16.post3%2Brocm7.2...whl
      note: the AITER release wheel
    68e42f5f@di:
      source:
        repo: https://github.com/ROCm/aiter.git
        commit: 68e42f5f461556596ae294200f1a3f13378c8582
      note: needs aiter.ops.triton.conv
```

```dockerfile
# docker/vllm.ubuntu.amd.Dockerfile
# AITER: a release wheel, or a commit built for this GPU.
RUN . /opt/mad/rocm.env; \
    if [ -n "${AITER_URL:-}" ]; then \
      pip uninstall -y amd_aiter amd-aiter aiter 2>/dev/null || true; \
      pip install --no-deps "$AITER_URL"; \
    elif [ -n "${AITER_COMMIT:-}" ]; then \
      git clone "$AITER_REPO" /tmp/aiter && cd /tmp/aiter; \
      ...
      GPU_ARCHS="$MAD_SYSTEM_GPU_ARCHITECTURE" pip install --no-build-isolation --no-deps -v .; \
    ...
```

A build is one of: `source` (`repo` and `commit`), `url` (a wheel, or an archive), or `requirement`
(e.g. `flydsl==0.2.4`). A value a step needs besides those goes in the build's `env` and reaches the
step as `<PREFIX>_<KEY>` (vllm-router's `RUST_TOOLCHAIN` is `ROUTER_RUST_TOOLCHAIN`; DeepEP's `NIC` is
`DEEPEP_NIC`). Each step installs the kinds it has commands for; `rocm.py` refuses any other kind
for that component, so the yaml cannot ask for something no step does.

A release can build differently on one GPU, still from the same Dockerfile: a `gfx950:` block inside
its framework entry overrides `components` (or `base`) on that GPU only. A release, its GPU block and a
model can each add `pip_constraints`, `build_env` and `checks`; they add up, in that order.

(madengine's own image specs, such as `scripts/kvcache_transfer_bench/image_spec.yaml`, use builds
that carry their steps in the yaml; madengine writes their Dockerfile. The framework Dockerfiles never
use those.)

### 2.3 Read a model's overrides

```yaml
# scripts/vllm_dissag/models.yaml
_kimi_k3_image: &kimi_k3_image
  components:
    mori: fe12a11a@di
    amd-aiter: 68e42f5f@di            # carries the Kimi-K3 tuned MoE configs and aiter.ops.triton.conv
    flydsl: 0.2.4@di
    vllm: 862bfd8c@k3                 # fork commit for Kimi-K3 serving
  pip_constraints: ["setuptools<80"]  # setuptools 80+ broke the MoRI wheel build
  build_env: {NVCC_THREADS: "8"}
  checks: [...]                       # checks the finished image must pass

Kimi-K3:
  image: *kimi_k3_image
  env: ...
```

Keys of `image:`: `base` (one, or one per GPU), `components` (a build key, or `null` to leave a
component out: its step then keeps what the base ships), `pip_constraints`, `build_env` (environment
for the build steps), `checks`. A model can only select builds of components its framework's
Dockerfile has a step for.

What a model needs at run time is its recipe's `env`, as always: the DeepSeek-V4 recipes set
`MORIIO_MULTINODE: "1"` (the multi-node MoRI-IO layout) there. Launch scripts read settings, never
model names.

### 2.4 Exercise 1: a new model on an existing image

Nothing in `compat/` changes. Its card:

```json
"dockerfile": "../../docker/vllm",
"dockercontext": ".",
"docker_build_arg": {"TARGET": "vllm-di"},
```

plus its recipe's serve flags in `models.yaml`, as before ([adding-a-model.md](adding-a-model.md)).

### 2.5 Exercise 2: a model that needs other builds

Give its recipe an `image:` block with only what differs, and name the model in its card. Recipes
that share one image block (the Kimi-K3 recipes, through a YAML anchor) share one `MODEL`, the recipe
the block belongs to, so they build one image:

```yaml
My-Model:
  image:
    components:
      vllm: <a build key under components.vllm>
  env: ...
```

```json
"docker_build_arg": {"TARGET": "vllm-di", "MODEL": "My-Model"}
```

`rocm.py check` tells you if a card on a model with an `image:` block does not name it, if a model's
own base is not passed as `BASE_IMAGE`, or if a build does not exist.

### 2.6 Exercise 3: add a build

Add it once under `components:`; any release or model can then name it. Prefer a wheel:

```yaml
  amd-aiter:
    0.1.29.post1@aiter-release:
      url: https://github.com/ROCm/aiter/releases/download/v0.1.29.post1/<wheel file>.whl
```

otherwise a `source` with its repo and commit. Keys are `<version or short commit>@<origin>`. A build
from a fork says in its `note` why it exists, the upstream PR, and what retires it.

### 2.7 Exercise 4: a build that installs differently

When a new build needs other commands (a flag, another build system), change the component's step in
the Dockerfile, where everyone reads it; if the old builds still need the old commands, the step
branches on a value (as AITER's does on `AITER_URL` or `AITER_COMMIT`, or DeepEP's on `DEEPEP_NIC`).
A new component is a new step, a build argument, and a line in `rocm.py`'s `COMPONENTS` table (the
offline tests fail until the three agree).

### 2.8 Exercise 5: try a component by hand, without editing anything

A build argument overrides one component for one build: a build key, `git+<repo>@<commit>` (built by
that component's step from another commit), a wheel URL, a pip requirement, or `none`.

```
$ docker build ... --build-arg TARGET=vllm-di --build-arg AITER=git+https://github.com/ROCm/aiter.git@1a2b3c4d ...
...
# NOT VERIFIED: no run in compat/rocm.yaml `verified` covers this selection (AITER=git+https://github.com/ROCm/aiter.git@1a2b3c4d (build argument))
export AITER_BUILD=git+https://github.com/ROCm/aiter.git@1a2b3c4d
export AITER_REPO=https://github.com/ROCm/aiter.git
export AITER_COMMIT=1a2b3c4d
```

It builds; the image's `/opt/mad/rocm.env` says what it holds, and nobody mistakes it for a verified one.

### 2.9 Exercise 6: move a model back to upstream

When the change a model's override carries reaches the release's build, delete the override line:

```yaml
_kimi_k3_image: &kimi_k3_image
  components:
    vllm: 862bfd8c@k3        # delete this line: Kimi-K3 then builds the release's vLLM
```

Everything else is unchanged. To move every model on a release at once, change the release's
default instead.

### 2.10 Exercise 7: a new release

Add `releases."<rocm>".frameworks.<framework>` with its base (pinned by digest) and default builds,
then build with `--build-arg ROCM=<rocm>` and that base. A release that does not exist stops the build
with what exists:

```
rocm.py: release 7.13 has no vllm defaults (releases with vllm: 7.2)
```

When a run verifies the combination, add it to `verified` (never edit an entry). To make the new
release the default, change the Dockerfile's `ROCM` and `BASE_IMAGE` defaults with it; `rocm.py
check` fails while they disagree.

### 2.11 Something unexpected in an image

Each component is its own `RUN` step, so the build log says which one installed it. Fix it where it
belongs, without a new mechanism:

| Cause | Where the fix goes |
|---|---|
| A component's install pulls it in, for every image | that component's step in the Dockerfile |
| A dependency resolves differently over time | `pip_constraints` of the release (or of its GPU block, or of the model, if only that one) |
| A model must have, or must not have, something | the model's `checks`: a failing check fails the build |
| The installed set changed in a way that matters | the combination is not `verified` until a run proves it |

An example: AITER built from source replaces the base's triton with builds from AMD's index (its
`setup.py` runs its own install script), so which triton an image got depended on that index on the
day. Release 7.2 pins them in its `pip_constraints`, and its `checks` fail the build if triton went
missing.

### 2.12 Debug a build

Without Docker, see the values a build would install:

```bash
python3 scripts/common/rocm/rocm.py resolve --framework vllm --recipes scripts/vllm_dissag/models.yaml \
  --rocm 7.2 --gfx gfx942 --model Kimi-K3 --target vllm-di --out /tmp/kimi-image
```

and read the steps in the Dockerfile with them. Final checks run on a build host that may have no GPU:
they import what does not touch it (MoRI) and read versions from package metadata; importing `aiter`
or `vllm` probes the GPU and fails there.

### 2.13 Before a PR

```bash
python3 scripts/common/rocm/rocm.py check      # Dockerfiles, releases, recipes, cards and the verified list agree
bash scripts/common/tests/run_offline.sh       # everything, including that check and the rocm.py tests
```

### 2.14 Rules of thumb

- A new model: an existing release's image if it fits; otherwise an `image:` block with only what differs.
- A new version of a component: a build once in `compat/rocm.yaml`, then name it where it is wanted.
- Commands in the Dockerfile, values in the yaml.
- A wheel beats a source build; upstream beats a fork; when you cannot, say why in the build's note.
- Never a Dockerfile per model or per GPU, a patch file, or a branch on a model name.
