# Images: one Dockerfile per framework, compatibility in compat/rocm.yaml

How MAD builds its framework images, what `compat/rocm.yaml` records about the stacks they run on, and
how to change what an image holds. One Dockerfile per framework and use:

| Dockerfile | Builds | `compat/rocm.yaml` block |
|---|---|---|
| `docker/vllm.ubuntu.amd.Dockerfile` | vLLM on one node | `releases."10.0".frameworks.vllm` |
| `docker/vllm_disagg.ubuntu.amd.Dockerfile` | vLLM disaggregated serving (router, KV transports) | `releases."7.2".frameworks.vllm_disagg` |
| `docker/sglang_disagg.ubuntu.amd.Dockerfile` | SGLang disaggregated serving | `releases."7.2".frameworks.sglang_disagg` |

The sections below use the single-node vLLM image; [Disaggregated serving](#disaggregated-serving)
covers what differs for the other two.

## How it works

```
docker/vllm.ubuntu.amd.Dockerfile        every command written out, a step per component
        |  each step installs what these values say
        v
/opt/mad/rocm.env  TORCH_REQUIREMENT=... TORCH_INDEX=... AITER_VERSION=... VLLM_COMMIT=...
        ^  written once, early in the build, by scripts/common/rocm/rocm.py, from
        |
compat/rocm.yaml   releases.<rocm>.frameworks.vllm        the default base image
                     images.<name>                         a named image: the release image that ships a
                                                           set of wheels, and those wheels (the versions)
                   indexes                                 where the wheels are
                   components                              each build's values: a pip requirement and its
                                                           index, a URL, or a repo and commit (and a note)
                   verified                                what is known to work, with what the image holds
        +
build arguments    BASE_DOCKER, IMAGE, ROCM, MAD_SYSTEM_GPU_ARCHITECTURE, and one per component
```

**The Dockerfile says how; the yaml says what.** One `RUN` per component (Python, the ROCm SDK, torch,
torchvision and torchaudio, Triton, FlashAttention, AITER, vLLM), each reading its
values (which wheel and index, which version, which repository and commit) from plain shell variables.

**`rocm.py` only reconciles values.** Early in the build it reads `compat/rocm.yaml` and the build
arguments, and writes those variables to `/opt/mad/rocm.env`, and the
selected wheels' versions to the pip constraints every later install uses (so no dependency swaps
torch or Triton for another build). It runs no install command. The build prints the file, with
whether the combination is verified, and the image keeps it.

**The order of precedence**, highest first: a build argument > the named image (`IMAGE`) > the release's
block for this GPU > the release's defaults. A combination `verified` does not
cover says `NOT VERIFIED` and builds anyway; a release, image or build that does not exist stops
the build and says what exists.

## The vLLM images, as docker images or as wheels

Each vLLM release image is a snapshot of packages that work together. `compat/rocm.yaml` records each
as a named image, its base (pinned by digest) and the wheels it is made of, from the index vLLM
publishes for that release:

```yaml
images:
  vllm-0.34:
    base: vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d2...
    components:
      rocm-sdk: 10.0.0@therock_stable
      torch: 2.13.0+rocm10.0.0@vllm-0.34.0-rocm100
      triton: 3.8.0+git669b31ac@vllm-0.34.0-rocm100
      flash-attn: 2.8.3@vllm-0.34.0-rocm100
      amd-aiter: 0.1.28.post1@vllm-0.34.0-rocm100
      vllm: 0.34.0+rocm100@vllm-0.34.0-rocm100
      ...
```

Every wheel step first compares the version the base already has, and skips it when it matches. So
"docker or wheels" is not a setting, it is the base you start from:

| You want | You pass | The build |
|---|---|---|
| vLLM 0.34 as it ships | `IMAGE=vllm-0.34` `BASE_DOCKER=<its base>` | installs nothing: the release image |
| another AITER on it | and `AITER=amd-aiter==<version>` (or a wheel URL, a build key, `git+<repo>@<commit>`) | only the AITER step installs |
| the same stack on a plain OS | `IMAGE=vllm-0.34` `BASE_DOCKER=ubuntu:22.04` `MAD_SYSTEM_GPU_ARCHITECTURE=gfx942` | Python 3.12, then every wheel, the same versions |
| both | both | both |

```bash
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm .                     # the cards' default
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm:0.34 \
  --build-arg IMAGE=vllm-0.34 --build-arg BASE_DOCKER=vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d2... .
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm:0.34-wheels \
  --build-arg IMAGE=vllm-0.34 --build-arg BASE_DOCKER=ubuntu:22.04 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
```

(Docker needs the base before anything reads the yaml, so a named image's base is passed as
`BASE_DOCKER` as well; a card that sets `IMAGE` sets both, and `rocm.py check` holds them equal.)

A wheels build installs the components the image lists. A release image holds more than its wheels
(system libraries, NIC drivers, connectors), so the wheels build is `NOT VERIFIED` until an entry for
it is added.

**Verified records what an image holds.** Each entry names the image and base, and the versions read
from the built image:

```yaml
- {rocm: "10.0", framework: vllm, image: vllm-0.34,
   base: "vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d2...",
   evidence: "the vLLM 0.34.0 release image",
   contents: {rocm-sdk: 10.0.0, python: "3.12", torch: 2.13.0+rocm10.0.0, triton: 3.8.0+git669b31ac,
              flash-attn: 2.8.3, amd-aiter: 0.1.28.post1, amd-mori: 1.2.3.post1, vllm: 0.34.0+rocm100}}
```

The built image prints its own entry:
`docker run --rm --entrypoint python3 <image> /opt/mad/rocm.py contents --rocm 10.0 --image vllm-0.34 --base <base>`.

## Build and run

Through madengine, as before: the cards carry `dockerfile`, `dockercontext` and `docker_build_arg`.

```bash
madengine run --tags pyt_vllm_llama-3.1-8b
```

The build prints what it installs, and the image keeps it (`/opt/mad/rocm.env`):

```
# vllm vllm on ROCm 10.0 for any GPU, IMAGE=vllm-0.34
# base vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d2...
# VERIFIED: the vLLM 0.34.0 release image
export TORCH_REQUIREMENT=torch==2.13.0+rocm10.0.0
export TORCH_INDEX=https://wheels.vllm.ai/rocm/0.34.0/rocm100/
...
```

`MAD_SYSTEM_GPU_ARCHITECTURE` is needed when the image is built for one GPU (a component built from
source); on a plain base it also picks the device libraries (gfx942 and gfx950 when left out).

## Change what an image holds

| What | Where |
|---|---|
| How a component installs (the commands) | its step in `docker/vllm.ubuntu.amd.Dockerfile` |
| A release's default base | `compat/rocm.yaml` `releases.<rocm>.frameworks.vllm.base` |
| A set of wheels that work together | `compat/rocm.yaml` `releases.<rocm>.frameworks.vllm.images.<name>` |
| A build's values | `compat/rocm.yaml` `components.<component>.<build key>` (and `indexes`) |
| What is known to work | `compat/rocm.yaml` `verified` |
| The check that they agree | `python3 scripts/common/rocm/rocm.py check` |

**Try a component by hand, editing nothing.** A build argument overrides one component for one build:
a build key from `compat/rocm.yaml`, a pip requirement (`AITER=amd-aiter==<version>`), a wheel URL,
`git+<repo>@<commit>` (built by that component's step), or `none`. It builds and says `NOT VERIFIED`.

**A card on another vLLM version.** Its `docker_build_arg` names the image and its base:
`{"IMAGE": "vllm-0.34", "BASE_DOCKER": "vllm/vllm-openai-rocm:v0.34.0@sha256:..."}` (`rocm.py check`
holds the two equal).

**Add a build.** Once under `components:`; any image can then name it. A build is one of
`requirement` (pip, with its `index` from `indexes`), `url` (a wheel), or `source` (`repo` and
`commit`); a value a step needs besides those goes in its `env` and reaches the step as
`<PREFIX>_<KEY>`. A build from a fork says in its `note` why, the upstream PR, and what retires it. MAD
holds no patch files.

**A build that installs differently.** Change the component's step in the Dockerfile, where everyone
reads it. A new component is a new step, a build argument, and a line in `rocm.py`'s `COMPONENTS`
table (the offline tests fail until the three agree).

**A new vLLM release.** `.github/workflows/update-vllm-base.yml` opens a PR when vLLM publishes a newer
ROCm release image. It adds the release as a new named image (`vllm-X.Y`): its base, its index, and the
versions its vLLM wheel pins (`rocm.py add-image`); the images before it stay. It also moves the
cards' default base to it. The new image builds `NOT VERIFIED` until its `verified` entry, printed by
`rocm.py contents` in the built image, is added. Add entries; never edit one.

**A new ROCm release.** Add `releases."<rocm>".frameworks.vllm` with its base and images; build with
`--build-arg ROCM=<rocm>`. To make it the default, change the Dockerfile's `ROCM` and `BASE_DOCKER`
defaults with it; `rocm.py check` fails while they disagree.

**Something unexpected in an image.** Each component is its own `RUN` step, so the build log says which
one installed it. A dependency resolving differently over time: `pip_constraints` of the release (or
of the model). A model that must have, or must not have, something: the model's `checks`.

## Disaggregated serving

The disaggregated-serving images work the same way, with their own Dockerfile and block: each named
image is a set of builds verified as a whole (release 7.2's `wide-ep`, `kimi-k3` and `glm-5.1` for
vLLM, `sglang-di` for SGLang), most of them source builds of a commit for one GPU. An image can
`extends` another and list only what differs; deleting a line returns to the parent's build.

A model's recipe (`scripts/vllm_dissag/models.yaml`, `scripts/sglang_disagg/models.yaml`) names the
image it runs on, and its cards build that image; `rocm.py check` holds the two equal:

```yaml
# scripts/vllm_dissag/models.yaml
Kimi-K3:
  image: kimi-k3
```

```json
"dockerfile": "../../docker/vllm_disagg", "dockercontext": ".",
"docker_build_arg": {"ROCM": "7.2", "IMAGE": "kimi-k3", "BASE_DOCKER": "rocm/vllm-dev:ci_base-...@sha256:..."}
```

```bash
docker build -f docker/vllm_disagg.ubuntu.amd.Dockerfile -t mad/vllm-disagg:kimi-k3 \
  --build-arg IMAGE=kimi-k3 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
docker build -f docker/sglang_disagg.ubuntu.amd.Dockerfile -t mad/sglang-disagg:gfx950 \
  --build-arg IMAGE=sglang-di --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx950 .
```

`MAD_SYSTEM_GPU_ARCHITECTURE` is required when an image builds from source. SGLang ships one release
image per GPU: `BASE_DOCKER_GFX942` and `BASE_DOCKER_GFX950` name them, and the GPU picks one.

**A workload that needs other builds.** Add a named image to the release, extending the closest one:

```yaml
# compat/rocm.yaml, releases."7.2".frameworks.vllm_disagg.images
kimi-k3:
  extends: wide-ep
  components:
    vllm: 862bfd8c@k3        # fork commit for Kimi-K3 serving
    amd-aiter: 68e42f5f@di
  pip_constraints: ["setuptools<80"]
```

then point the model's recipe at it (`image: kimi-k3`) and its cards (`"IMAGE": "kimi-k3"`). When a run
passes, add a `verified` entry for the image, GPU and base. When the fork's change reaches the parent's
build, delete the line; when nothing differs any more, delete the image and point the recipe at the
parent.

## Before a PR

```bash
python3 scripts/common/rocm/rocm.py check                     # the Dockerfiles, releases, recipes, cards and verified agree
python3 -m unittest discover -s scripts/common/rocm/tests     # rocm.py and the Dockerfiles
```

Rules of thumb: commands in the Dockerfile, values in the yaml; a wheel before a source build;
upstream before a fork, and when not, say why in the build's note; never a Dockerfile per model or per
GPU, a patch file, or a branch on a model name.
