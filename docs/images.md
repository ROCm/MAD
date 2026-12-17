# Images: one Dockerfile per framework, compatibility in compat/rocm.yaml

How MAD builds its framework images, what `compat/rocm.yaml` records about the stacks they run on, and
how to change what an image holds. One Dockerfile per framework and use:

| Dockerfile | Builds | Where its images are |
|---|---|---|
| `docker/vllm.ubuntu.amd.Dockerfile` | vLLM on one node | `compat/rocm-<rocm>.yaml` `frameworks.vllm` |
| `docker/vllm_disagg.ubuntu.amd.Dockerfile` | vLLM disaggregated serving (router, KV transports) | `compat/rocm-<rocm>.yaml` `frameworks.vllm_disagg` |
| `docker/sglang_disagg.ubuntu.amd.Dockerfile` | SGLang disaggregated serving | `compat/rocm-7.2.yaml` `frameworks.sglang_disagg` |

The sections below use the single-node vLLM image; [Disaggregated serving](#disaggregated-serving)
covers what differs for the other two.

## How it works

```
docker/vllm.ubuntu.amd.Dockerfile        every command written out, a step per component
        |  each step installs what these values say (or skips what the base already has)
        v
/opt/mad/rocm.env  TORCH_FILES=<exact urls> TORCH_VERSION=... AITER_FILES=... AITER_VERSION=...
/opt/mad/wheels.html  every exact file of the stack (pip reads it for every install)
        ^  written once, early in the build, by scripts/common/rocm/rocm.py, from
        |
compat/rocm.yaml   releases.<rocm>: rocm-<rocm>.yaml   one file per ROCm release, a sliding window of the latest
                   verified         one entry per image: what ran
compat/rocm-<rocm>.yaml
                     bases          the plain OS bases its stacks are supported on
                     frameworks.vllm.images.<name>
                       base         the docker image vLLM ships for that release, by digest
                       python       its Python
                       wheels       each foundational package: {package, version, ties, url}
        +
build arguments    BASE_DOCKER, IMAGE, MAD_SYSTEM_GPU_ARCHITECTURE, and one per component
```

**The Dockerfile says how; the yaml says what.** One `RUN` per component (Python, the ROCm SDK, torch,
torchvision and torchaudio, torch-c-dlpack-ext, Triton, FlashAttention, AITER, FlyDSL, amdsmi, TileLang,
Mooncake, vLLM). Each step reads its values (its
exact files and its version) from plain shell variables, installs those files, and skips the component
when the base already has that version. There is no index: every wheel of the stack comes from the url
`compat/rocm.yaml` records, so when a file changes upstream the build fails on that url, and
`rocm.py links` names it.

**`rocm.py` only reconciles values.** Early in the build it reads `compat/rocm.yaml` and the build
arguments, and writes those variables to `/opt/mad/rocm.env`, every exact file of the stack to
`/opt/mad/wheels.html` (pip reads it for every install, so a wheel requiring another of the stack, as
torch Triton or vLLM a device wheel, gets its recorded file; what the stack does not track comes from
PyPI), and the selected wheels' versions to the pip constraints every later install uses.
It runs no install command. At the end of the build it checks the finished image against `verified`
(below); the verdict goes into `/opt/mad/rocm.env`, which stays in the image.

## One entry per vLLM release

Each vLLM release image is a snapshot of packages that work together. `compat/rocm.yaml` records it
once, in the file of the ROCm release it is built on (`compat/rocm-10.0.yaml`): its base, by digest, its Python, and its wheels. Its wheels
are the stack the workloads run on: every foundational package, one that is built against, or tied to,
the ROCm SDK or torch. Each is one line: its package, its version, what it is tied to, and the exact url
of its file (a package's device wheels, one per GPU, are packages too). Every other package the stack
needs (numpy, transformers, ...) comes with these by dependency, from PyPI, and is not recorded.

- **ties**: the packages of the image it is tied to: one whose libraries it loads (its compiled
  libraries' `DT_NEEDED`), names to load while running (a library file name in its code), or pins
  exactly (its metadata). The ROCm SDK's parts are `rocm`, a torch device wheel `torch`. So when a
  file changes, the ties say what else it can break.
- **which Dockerfile step installs it**: from its package (`rocm.py`'s `STEPS`: `torch` and the
  `amd-torch-device-*` wheels in the torch step, `rocm` and the `rocm-sdk-*` wheels in the ROCm SDK's).
- **what the image supports**: its Python, the GPUs the ROCm SDK ships device libraries for (its
  `rocm-sdk-device-*` packages), and the ROCm release (the ROCm SDK's version, which must be the
  release it is under).

The release lists the plain OS bases its stacks are supported on (`bases`).

**How the entries are found: `rocm.py inspect`** (a developer tool). Run in a vLLM release image, it
reads what is installed and prints each wheel's entry as the image has it: its installed version and
its ties (from its libraries, its code and its metadata, by the three ways above). A library the
system has too, or that packages of more than one component ship (the ROCm SDK's copy of zlib,
FlyDSL's of MLIR's runtime), is a private copy, no tie. It also names each installed package tied to
the ROCm SDK or torch that the image does not record, so nothing the workloads load is left out:

```
docker run --rm -v "$PWD":/mad -w /mad --entrypoint python3 vllm/vllm-openai-rocm:v0.34.0 \
  scripts/common/rocm/rocm.py inspect --image vllm-0.34
```

What it names and the image leaves out is a choice: the disaggregated-inference packages (MoRI, NIXL,
LMCache and its cupy) belong to that layer, not the single-node stack; torchcodec and fastsafetensors
no MAD vLLM workload uses.

```yaml
releases:
  "10.0":
    bases: [ubuntu:22.04]
    frameworks:
      vllm:
        images:
          vllm-0.34:
            base: vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d2...
            python: "3.12"
            wheels:
              - {package: rocm, version: 10.0.0, ties: [], url: https://stable.repo.amd.com/rocm/core/whl-next/rocm/rocm-10.0.0.tar.gz}
              - {package: rocm-sdk-device-gfx942, version: 10.0.0, ties: [], url: https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-device-gfx942/...whl}
              - ...
              - {package: torch, version: 2.13.0+rocm10.0.0, ties: [rocm, triton], url: https://wheels.vllm.ai/rocm/62d4bc3c.../rocm100-wheels/torch-2.13.0%2Brocm10.0.0-...whl}
              - {package: amd-torch-device-gfx942, version: 2.13.0+rocm10.0.0, ties: [rocm], url: https://stable.repo.amd.com/rocm/pytorch/whl-next/amd-torch-device-gfx942/...whl}
              - ...
              - {package: amd-aiter, version: 0.1.28.post1, ties: [flydsl, rocm, torch], url: https://wheels.vllm.ai/rocm/62d4bc3c.../rocm100-wheels/amd_aiter-0.1.28.post1-...whl}
              - ...
              - {package: vllm, version: 0.34.0+rocm100, ties: [amd-aiter, amdsmi, flash-attn, rocm, tilelang, torch, torchaudio, torchvision, triton], url: https://wheels.vllm.ai/rocm/62d4bc3c.../rocm100-wheels/vllm-0.34.0%2Brocm100-...whl}
```

What ties the versions together is checked two ways:

- `rocm.py check` (offline): each entry is `{package, version, ties, url}`, one per package, installed
  by a step (a step's own package present); its url is a wheel or source archive of its version, for
  the image's Python; its ties are packages of the image; and the image is built on its release's ROCm
  (the ROCm SDK's version, torch's `+rocmX.Y.Z`, vLLM's `+rocmXY0`).
- `rocm.py links` (network): every url is there, and each version the stack's wheels pin is the one the
  image has, and among their ties: vLLM's wheel pins torch, torchvision, torchaudio, Triton,
  FlashAttention, AITER, amdsmi and TileLang (0.35's Mooncake too); torch's pins the ROCm SDK and Triton;
  AITER's pins FlyDSL. It prints only what is not ok, with the image, the package and the url (`--all`
  prints every row, `--image` one image):

```
vllm-0.34  rocm-sdk-device-gfx950  10.0.0                       BROKEN (404)                       https://.../rocm_sdk_device_gfx950-10.0.0-...whl
vllm-0.34  amd-aiter               vllm pins amd-aiter==0.1.29  MISMATCH: the image has 0.1.28.post1  https://.../vllm-0.34.0%2Brocm100-...whl
rocm.py links: 166 of 168 ok; 2 not (image, package, what, status, url above)
```

## Picking a stack: the base

The base picks the stack. A vLLM release image is its own stack; a plain OS needs `IMAGE` to say
which stack to install from its wheels' exact files. The stack is supported on its release image and on
the bases its release lists (`bases`).

| You want | Plain docker, from the MAD root | The build |
|---|---|---|
| the default stack | `docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm .` | the Dockerfile's default base; nothing installs |
| vLLM 0.34 | `... --build-arg BASE_DOCKER=vllm/vllm-openai-rocm:v0.34.0` | that image; nothing installs |
| vLLM 0.34 from its wheels | `... --build-arg BASE_DOCKER=ubuntu:22.04 --build-arg IMAGE=vllm-0.34 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942` | Python and every wheel install |
| another AITER on either | add `--build-arg AITER=git+https://github.com/ROCm/aiter.git@<commit> --build-arg FLYDSL=flydsl==<the version it pins>` (and `MAD_SYSTEM_GPU_ARCHITECTURE`) | only the AITER and FlyDSL steps install |
| a vLLM image `rocm.yaml` does not record (a nightly, an older release) | `... --build-arg BASE_DOCKER=vllm/vllm-openai-rocm:<tag>` | that image as it ships; nothing installs; NOT VERIFIED |

`rocm.py docker` prints the command for any image, as the build will select it, and says whether it
is verified: `python3 scripts/common/rocm/rocm.py docker --image vllm-0.34 [--base ubuntu:22.04]
[--gfx gfx942] [--set AITER=...]`.

Two combinations stop the build with the fix: `IMAGE=vllm-0.34` on another stack's image (it would mix
two stacks: pass `BASE_DOCKER=` its image, or a plain OS), and a plain OS without `IMAGE`.

On a plain OS the build also installs what the stack needs from the system: Python 3.12, a C compiler
(torch's compiler builds Triton's kernel launchers at run time) and libnuma. A release image holds more
than its wheels (system libraries, NIC drivers, connectors); its digest pins all of it.

Through madengine, as before, with the same build arguments:

```bash
madengine run --tags pyt_vllm_qwen3-8b                                      # the default stack
madengine run --tags pyt_vllm_qwen3-8b \
  --additional-context '{"docker_build_arg": {"BASE_DOCKER": "vllm/vllm-openai-rocm:v0.34.0"}}'
```

## Verified

```yaml
verified:
  - {rocm: "10.0", framework: vllm, image: vllm-0.34,
     evidence: "release image: pyt_vllm_qwen3-8b through madengine (2026-12-08), ...; from its wheels on ubuntu:22.04: ...; all on gfx942"}
```

One entry per image: which image, and what ran. What it supports and holds is its wheels', not
repeated here. A build of the image on its release image or a base its release lists, for a GPU it
supports, no build argument having replaced a component, is VERIFIED when the image has an entry, and
the finished image holds its wheels' versions (checked at the end of the build). So an image re-pushed
under the same tag with other packages is not verified, and a tag that still holds them is. `rocm.py check` refuses a second entry for
an image, and an entry with any other field. The build prints the verdict at the end:

```
VERIFIED: release image: pyt_vllm_qwen3-8b through madengine (2026-12-08), ...
NOT VERIFIED: the image differs from the verified one: amd-aiter 0.1.30 (its stack: 0.1.28.post1)
```

**Check an image's stack, without madengine.** Run `rocm.py stack` in the image, a vLLM release image
as it is or one MAD built:

```
docker run --rm -v "$PWD":/mad -w /mad --entrypoint python3 vllm/vllm-openai-rocm:v0.35.0 \
  scripts/common/rocm/rocm.py stack --image vllm-0.35
```

It prints the image's entry when it holds its stack, or each difference. Built from wheels, pass what
it was built on (`--base
ubuntu:22.04`); `--evidence` says what ran. When the image already has an entry, add the run to its
evidence instead.

## A new vLLM release

`.github/workflows/update-vllm-base.yml` opens a PR when vLLM publishes a newer ROCm release image
(it pushes the change to a fork's branch, `update_vllm_docker`, and keeps one PR from it up to date).
It reads what the release is made of from upstream (`.github/scripts/vllm_release.py`): the image's
digest, the ROCm it is built on (the folder of vLLM's wheel index: `rocm101` is 10.1), its Python, and
an entry for every package of its stack: each component `rocm.py` has a step for, reached from vLLM's
wheel through their requirements (vLLM requires torch, AITER, TileLang, ...; AITER FlyDSL; TileLang
torch-c-dlpack-ext), at the version required exactly, else the newest the requirement allows; the
ROCm SDK its torch is built on; and each device wheel their extras require for each GPU. `rocm.py
add-image` then writes the entry (`vllm-X.Y`: its base, its Python and those wheels) into that ROCm's
release file (`compat/rocm-<rocm>.yaml`), adding the file and its line in `compat/rocm.yaml` when it is
the first image on that ROCm (its `bases` empty until a plain OS is supported), and `rocm.py links`
checks it. Before it writes, the workflow pulls the release image and runs `rocm.py inspect` in it
(docker run, on the runner): each package's version and ties are what the image holds (what it loads,
names and pins; a version other than discovered gets that version's file), and the PR lists the
installed packages tied to the stack that the image's entry does not record.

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
| A vLLM release's image and wheels (exact urls) | `compat/rocm-<rocm>.yaml` `frameworks.vllm.images.<name>` |
| The plain OS bases a ROCm release's stacks are supported on | `compat/rocm-<rocm>.yaml` `bases` |
| The ROCm releases MAD supports (add one, retire one) | `compat/rocm.yaml` `releases`: `"<rocm>": rocm-<rocm>.yaml`, and the file |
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
reads it. A new component is a new step, a build argument, and its lines in `rocm.py`'s `COMPONENTS`
and `STEPS` tables (the offline tests fail until they agree); `rocm.py inspect` says when an image
holds one that is not recorded.

**Something unexpected in an image.** Each component is its own `RUN` step, so the build log says which
one installed it. A dependency resolving differently over time: `pip_constraints` of the image.

## Disaggregated serving

The disaggregated-serving images work the same way, with their own Dockerfile and block, and the same
entries: a base by digest, a Python, wheels as `{package, version, ties, url}`, and what is no wheel as
a build of a commit under `components` (with why, the upstream PR, and what retires it). One `verified`
entry per image. An image can `extends` another and list only what differs; deleting a line returns to
the parent's build.

**The DI layer on a vLLM release stack.** A DI image of a release that has a vLLM stack extends it:

```yaml
# compat/rocm-10.0.yaml, frameworks.vllm_disagg.images
vllm-0.34:
  extends: vllm/vllm-0.34          # that stack: its base, Python and wheels, stated once under vllm
  wheels:
    - {package: amd-mori, version: 1.2.3.post1, ties: [rocm, torch], url: https://files.pythonhosted.org/.../amd_mori-1.2.3.post1-cp312-...whl}
    - ...                          # LMCache, cupy, vllm-router
  components:
    nixl: 1.5.0@vllm-0.34          # no public file of its wheel: built from its commit (and UCX's) as vLLM's image builds it
```

It is built on that stack's image (its digest), which already holds these, so each step keeps the
base's version and nothing installs; the end of the build checks the image holds the vLLM stack and
the DI packages. A model adds only what is not upstream yet (`kimi-k3.1-pro` on release 10.1:
`extends: vllm/vllm-0.35`, a vLLM fork commit and a router PR).

**Release 7.2** holds the validated images on vLLM's CI base images (`wide-ep`, `kimi-k3`, `glm-5.1`,
`glm-5.3-flash` for vLLM, `sglang-di` for SGLang), most of them source builds of a commit for one GPU.
Those bases' stacks are built in vLLM's CI and have no public files, so they are built on their base
only (`bases: []`); each retires when its model runs on a vLLM release stack. SGLang's launcher
packages (the router, a profiler, flask, PyYAML) are not part of the stack: they are the launcher's
requirements, `scripts/sglang_disagg/requirements.txt`.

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
# compat/rocm-7.2.yaml, frameworks.vllm_disagg.images
kimi-k3:
  extends: wide-ep
  components:
    vllm: 862bfd8c@k3        # fork commit for Kimi-K3 serving
    amd-aiter: 68e42f5f@di
  pip_constraints: ["setuptools<80"]
```

then point the model's recipe at it (`image: kimi-k3`) and its cards (`"IMAGE": "kimi-k3"`). When a run
passes, add the image's `verified` entry (or the run to its evidence). When the fork's change reaches the parent's
build, delete the line; when nothing differs any more, delete the image and point the recipe at the
parent.

## Before a PR

```bash
python3 scripts/common/rocm/rocm.py check                     # the Dockerfiles, images, recipes, cards and verified agree
python3 scripts/common/rocm/rocm.py links                     # every recorded file is there, every pin agrees (network)
python3 -m unittest discover -s scripts/common/rocm/tests     # rocm.py and the Dockerfile
```

Rules of thumb: commands in the Dockerfile, values in the yaml; a wheel before a source build;
upstream before a fork, and when not, say why in the build's note; never a Dockerfile per model or per
GPU, a patch file, or a branch on a model name.
