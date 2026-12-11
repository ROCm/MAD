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
        |  each step installs what these values say (or skips what the base already has)
        v
/opt/mad/rocm.env  TORCH_REQUIREMENT=... TORCH_INDEX=... TORCH_VERSION=... AITER_VERSION=...
        ^  written once, early in the build, by scripts/common/rocm/rocm.py, from
        |
compat/rocm.yaml   releases.<rocm>.frameworks.vllm.images.<name>
                       base       the docker image vLLM ships for that release
                       index      where its wheels are
                       wheels     the version of each component that image holds
                   indexes        the wheel indexes
                   verified       what is known to work, with what the built image holds
        +
build arguments    BASE_DOCKER, IMAGE, MAD_SYSTEM_GPU_ARCHITECTURE, and one per component
```

**The Dockerfile says how; the yaml says what.** One `RUN` per component (Python, the ROCm SDK, torch,
torchvision and torchaudio, Triton, FlashAttention, AITER, FlyDSL, vLLM). Each step reads its values (which
wheel, from which index, which version) from plain shell variables, and skips the component when the
base already has that version.

**`rocm.py` only reconciles values.** Early in the build it reads `compat/rocm.yaml` and the build
arguments, and writes those variables to `/opt/mad/rocm.env`, and the selected wheels' versions to the
pip constraints every later install uses (so no dependency swaps torch or Triton for another build).
It runs no install command. At the end of the build it checks the finished image against `verified`
(below); the verdict goes into `/opt/mad/rocm.env`, which stays in the image.

## One entry per vLLM release

Each vLLM release image is a snapshot of packages that work together. `compat/rocm.yaml` records it
once: the image, where its wheels are, and their versions.

```yaml
images:
  vllm-0.34:
    base: vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d2...
    index: vllm-0.34.0-rocm100
    wheels:
      rocm-sdk: {version: 10.0.0, index: therock_stable}
      torch: 2.13.0+rocm10.0.0
      torchvision: 0.28.0+rocm10.0.0
      torchaudio: 2.11.0+rocm10.0.0
      triton: 3.8.0+git669b31ac
      flash-attn: 2.8.3
      amd-aiter: 0.1.28.post1
      vllm: 0.34.0+rocm100
```

## Picking a stack: the base

The base picks the stack. A vLLM release image is its own stack; a plain OS needs `IMAGE` to say
which stack to install from its wheels.

| You want | Plain docker, from the MAD root | The build |
|---|---|---|
| the default stack | `docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm .` | the Dockerfile's default base; nothing installs |
| vLLM 0.34 | `... --build-arg BASE_DOCKER=vllm/vllm-openai-rocm:v0.34.0` | that image; nothing installs |
| vLLM 0.34 from its wheels | `... --build-arg BASE_DOCKER=ubuntu:22.04 --build-arg IMAGE=vllm-0.34 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942` | Python and every wheel install |
| another AITER on either | add `--build-arg AITER=git+https://github.com/ROCm/aiter.git@<commit> --build-arg FLYDSL=flydsl==<the version it pins>` (and `MAD_SYSTEM_GPU_ARCHITECTURE`) | only the AITER and FlyDSL steps install |
| a vLLM image `rocm.yaml` does not record (a nightly, an older release) | `... --build-arg BASE_DOCKER=vllm/vllm-openai-rocm:<tag>` | that image as it ships; nothing installs; NOT VERIFIED |

Two combinations stop the build with the fix: `IMAGE=vllm-0.34` on another stack's image (it would mix
two stacks: pass `BASE_DOCKER=` its image, or a plain OS), and a plain OS without `IMAGE`.

On a plain OS the build also installs what the stack needs from the system: Python 3.12, a C compiler
(torch's compiler builds Triton's kernel launchers at run time) and libnuma. A release image holds
more than its wheels (system libraries, NIC drivers, connectors), so the wheels build is verified on
its own, per GPU.

Through madengine, as before, with the same build arguments:

```bash
madengine run --tags pyt_vllm_qwen3-8b                                      # the default stack
madengine run --tags pyt_vllm_qwen3-8b \
  --additional-context '{"docker_build_arg": {"BASE_DOCKER": "vllm/vllm-openai-rocm:v0.34.0"}}'
```

## Verified

```yaml
verified:
  - {rocm: "10.0", framework: vllm, image: vllm-0.34, base: "vllm/vllm-openai-rocm:v0.34.0@sha256:3cb7...",
     evidence: "the vLLM 0.34.0 release image; pyt_vllm_qwen3-8b through madengine on gfx942, 2026-12-08",
     contents: {python: "3.12", rocm-sdk: 10.0.0, torch: 2.13.0+rocm10.0.0, triton: 3.8.0+git669b31ac,
                flash-attn: 2.8.3, amd-aiter: 0.1.28.post1, amd-mori: 1.2.3.post1, flydsl: 0.4.2, vllm: 0.34.0+rocm100}}
```

A build is VERIFIED when an entry names its image, GPU (an entry without `gfx` covers any) and base (by
name: a tag is enough), no build argument replaced a component, and the finished image holds the same
`contents`. So an image re-pushed under the same tag with other packages is not verified, and a tag
that still holds them is. The build prints the verdict at the end:

```
VERIFIED: the vLLM 0.34.0 release image; pyt_vllm_qwen3-8b through madengine on gfx942, 2026-12-08
NOT VERIFIED: the image differs from the verified one: amd-aiter 0.1.30 (verified: 0.1.28.post1)
```

To add an entry, build the image and run `python3 /opt/mad/rocm.py contents --rocm 10.0 --image
vllm-0.34 --base <the base>` in it; it prints the entry with what the image holds. Add entries; never
edit one. `rocm.py check` fails when an entry's `contents` disagree with its image's `wheels`.

## A new vLLM release

`.github/workflows/update-vllm-base.yml` opens a PR when vLLM publishes a newer ROCm release image.
It reads what the release is made of from upstream (`.github/scripts/vllm_release.py`): the image's
digest, the ROCm it is built on (the folder of vLLM's wheel index: `rocm101` is 10.1), its Python
(the wheel's tag), the versions its vLLM wheel pins, the FlyDSL its AITER pins, and the ROCm SDK
(torch's), checking each is on its index. `rocm.py add-image` then writes the entry (`vllm-X.Y`)
under that ROCm's release, adding the release when it is the first image on that ROCm.

Not every vLLM release is built on every ROCm: each image is under the one it is built on, and the
build finds it from the base (`--build-arg BASE_DOCKER=vllm/vllm-openai-rocm:v0.35.0` builds release
10.1's `vllm-0.35`). The entries before it stay as they are, so the last releases stay buildable. The
new one builds `NOT VERIFIED` until its `verified` entry is added; the Dockerfile's default base
moves to it only then. Its wheels on a plain OS need its Python: `--build-arg PYTHON_VERSION=3.14`
(the build says so).

## Change what an image holds

| What | Where |
|---|---|
| How a component installs (the commands) | its step in `docker/vllm.ubuntu.amd.Dockerfile` |
| A vLLM release's image and wheels | `compat/rocm.yaml` `releases.<rocm>.frameworks.vllm.images.<name>` |
| A build that is no plain wheel (a commit, a URL) | `compat/rocm.yaml` `components.<component>.<build key>`, named in the image's `components` |
| What is known to work | `compat/rocm.yaml` `verified` |
| The check that they agree | `python3 scripts/common/rocm/rocm.py check` |

**Try a component by hand, editing nothing.** A build argument replaces one component for one build: a
pip requirement (`AITER=amd-aiter==<version>`), a wheel URL, `git+<repo>@<commit>` (built by that
component's step, for `MAD_SYSTEM_GPU_ARCHITECTURE`), a build key from `components`, or `none`. It
builds and says `NOT VERIFIED`. Components tied together move together: AITER pins the FlyDSL it is built
for, so another AITER takes its FlyDSL too (`FLYDSL=flydsl==<version>`); the build stops at the FlyDSL
step, naming the version, when they disagree.

**A build that installs differently.** Change the component's step in the Dockerfile, where everyone
reads it. A new component is a new step, a build argument, and a line in `rocm.py`'s `COMPONENTS`
table (the offline tests fail until the three agree).

**Something unexpected in an image.** Each component is its own `RUN` step, so the build log says which
one installed it. A dependency resolving differently over time: `pip_constraints` of the image.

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
python3 scripts/common/rocm/rocm.py check                     # the Dockerfiles, images, recipes, cards and verified agree
python3 -m unittest discover -s scripts/common/rocm/tests     # rocm.py and the Dockerfile
```

Rules of thumb: commands in the Dockerfile, values in the yaml; a wheel before a source build;
upstream before a fork, and when not, say why in the build's note; never a Dockerfile per model or per
GPU, a patch file, or a branch on a model name.
