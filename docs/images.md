# Images: one Dockerfile per framework, compatibility in compat/rocm.yaml

How MAD builds its vLLM and SGLang images, and how to change what they hold.

## How it works

```
docker/vllm.ubuntu.amd.Dockerfile        one Dockerfile per framework, every command written out,
docker/sglang.ubuntu.amd.Dockerfile      a step per component
        |  each step installs what these values say
        v
/opt/mad/rocm.env  VLLM_URL=... AITER_REPO=... AITER_COMMIT=... TYPER_REQUIREMENT=...
        ^  written once, early in the build, by scripts/common/rocm/rocm.py, from
        |
compat/rocm.yaml   releases.<rocm>.frameworks.<framework>   the base image, and the default build of each component
                   components                               each build's values: a repo and commit, a URL,
                                                            or a pip requirement (and its note)
                   verified                                 the combinations a run has shown to work
        +
models.yaml        <model>.image                            what a model needs differently (optional)
        +
build arguments    TARGET, MODEL, ROCM, MAD_SYSTEM_GPU_ARCHITECTURE, and one per component: these win
```

**The Dockerfile says how; the yaml says what.** Each framework has one Dockerfile with the commands
that install each component, one `RUN` per component. The steps read their values (which wheel, which
repository and commit, which version) from plain shell variables. With a release's defaults nothing
may be built at all: release 10.0's vLLM image is the vLLM release image as it ships, and its SGLang
image the SGLang release image plus the three packages the benchmark scripts need.

**`rocm.py` only reconciles values.** Early in the build, `scripts/common/rocm/rocm.py` reads
`compat/rocm.yaml`, the model's `image:` block and the build arguments, and writes those variables to
`/opt/mad/rocm.env`. It runs no install command, and nobody runs it to build or launch anything. The
build prints the file, with whether a run has verified the combination, and it stays in the image.

**The order of precedence**, highest first: a build argument > the model's `image:` > the release's
block for this GPU > the release's defaults. A combination no run in `verified` covers says
`NOT VERIFIED` and builds anyway; a release, model or build that does not exist stops the build and
says what exists.

## Build and run

Through madengine, as before: the cards carry `dockerfile`, `dockercontext` and `docker_build_arg`.

```bash
madengine run --tags pyt_vllm_llama-3.1-8b
```

With plain Docker, from the MAD root:

```bash
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm .
docker build -f docker/sglang.ubuntu.amd.Dockerfile -t mad/sglang .
```

The build prints what it installs:

```
# sglang sglang on ROCm 10.0 for any GPU
# base lmsysorg/sglang:v0.5.22-rocm10-mi35x@sha256:1438dd8b...
# VERIFIED: the pyt_sglang cards' image (docker/pyt_sglang, lmsysorg/sglang:v0.5.22-rocm10-mi35x)
export TYPER_BUILD=min-0.17.0@pypi
export TYPER_REQUIREMENT='typer>=0.17.0'
...
```

and the image keeps it: `docker run --rm --entrypoint cat <image> /opt/mad/rocm.env`.

`MAD_SYSTEM_GPU_ARCHITECTURE` is needed only when the image is built for one GPU (a component built
from source). The build says so when it is missing.

## Change what an image holds

| What | Where |
|---|---|
| How a component installs (the commands) | its step in `docker/<framework>.ubuntu.amd.Dockerfile` |
| A release's base and default builds per framework | `compat/rocm.yaml` `releases.<rocm>.frameworks.<framework>` |
| A build's values | `compat/rocm.yaml` `components.<component>.<build key>` |
| What a model needs differently | `scripts/<dir>/models.yaml` `<model>.image` |
| What runs have verified | `compat/rocm.yaml` `verified` |
| The check that they agree | `python3 scripts/common/rocm/rocm.py check` |

**Try a component by hand, editing nothing.** A build argument overrides one component for one build:
a build key from `compat/rocm.yaml`, `git+<repo>@<commit>` (built by that component's step), a wheel
URL, a pip requirement, or `none`.

```bash
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm:try \
  --build-arg VLLM=https://<host>/vllm-<version>-cp312-cp312-linux_x86_64.whl .
docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm:aiter \
  --build-arg AITER=git+https://github.com/ROCm/aiter.git@<commit> --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
```

It builds and says `NOT VERIFIED`; nobody mistakes it for a verified image.

**A model that needs something else.** Its recipe gets an `image:` block with only what differs, and
its card names it. The Muse-Spark card runs on its own SGLang build:

```yaml
# scripts/sglang/models.yaml
Muse-Spark-Open-816B-A42B:
  image:
    base: lmsysorg/sglang-rocm:muse-spark-open@sha256:72065dfc...
```

```json
"docker_build_arg": {"TARGET": "sglang", "MODEL": "Muse-Spark-Open-816B-A42B",
                     "BASE_DOCKER": "lmsysorg/sglang-rocm:muse-spark-open@sha256:72065dfc..."}
```

(Docker needs a base before anything reads the yaml, so a model's own base is also passed as a build
argument, `BASE_DOCKER`; `rocm.py check` holds the two equal.) Keys of `image:`: `base`,
`components` (a build key, or `null` to leave one out), `pip_constraints`, `build_env`, `checks`.
When the model's needs reach a release, delete the block.

**Add a build.** Once under `components:`; any release or model can then name it. A build is one of
`url` (a wheel), `source` (`repo` and `commit`), or `requirement` (pip); a value a step needs besides
those goes in its `env` and reaches the step as `<PREFIX>_<KEY>`. A build from a fork says in its
`note` why, the upstream PR, and what retires it. MAD holds no patch files.

**A build that installs differently.** Change the component's step in the Dockerfile, where everyone
reads it. A new component is a new step, a build argument, and a line in `rocm.py`'s `COMPONENTS`
table (the offline tests fail until the three agree).

**A new release.** Add `releases."<rocm>".frameworks.<framework>` with its base (pinned by digest) and
default builds; build with `--build-arg ROCM=<rocm>` and `--build-arg BASE_DOCKER=<that base>`. To make
it the default, change the Dockerfile's `ROCM` and `BASE_DOCKER` defaults with it; `rocm.py check` fails
while they disagree. When a run verifies a combination, add it to `verified` (never edit an entry),
with the base it ran on.

**The weekly vLLM base bump.** `.github/workflows/update-vllm-base.yml` opens a PR when vLLM publishes
a newer ROCm release image: it moves release 10.0's vLLM base (tag and digest) in `compat/rocm.yaml`
and the Dockerfile's default together. Because `verified` names the base a run used, the new image
builds `NOT VERIFIED` until a run on it passes and its entry is added.

**Something unexpected in an image.** Each component is its own `RUN` step, so the build log says which
one installed it. A component's install pulling it in for every image: that component's step. A
dependency resolving differently over time: `pip_constraints` of the release (or of the model). A
model that must have, or must not have, something: the model's `checks`.

## Before a PR

```bash
python3 scripts/common/rocm/rocm.py check                     # Dockerfiles, releases, recipes, cards and verified agree
python3 -m unittest discover -s scripts/common/rocm/tests     # rocm.py and the Dockerfiles
```

Rules of thumb: commands in the Dockerfile, values in the yaml; a wheel before a source build;
upstream before a fork, and when not, say why in the build's note; never a Dockerfile per model or per
GPU, a patch file, or a branch on a model name.
