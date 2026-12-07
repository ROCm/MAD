# Images: one Dockerfile per framework, compatibility in compat/rocm.yaml

How MAD builds its vLLM and SGLang images, and how to use and change them. Three parts:

- [How it works](#how-it-works): the pieces and why.
- [Part 1, users](#part-1-users-build-and-run-as-before): almost nothing changed; what to know.
- [Part 2, developers](#part-2-developers-change-what-an-image-holds): worked exercises, each with
  real output.

## How it works

```
docker/vllm.ubuntu.amd.Dockerfile        one readable Dockerfile per framework; a step per component,
docker/sglang.ubuntu.amd.Dockerfile      in build order; targets: single node, and DI on top of it
        |  reads, during the build
        v
compat/rocm.yaml   releases.<rocm>.frameworks.<framework>   the base, and the default build of each component
                   components                               how each build installs (a wheel, or a commit + steps)
                   verified                                 the combinations a run has shown to work
        +
models.yaml        <model>.image                            what a model needs differently (optional)
        +
build arguments    MAD_SYSTEM_GPU_ARCHITECTURE, TARGET, MODEL, ROCM, and one per component
        |
        v
image              /opt/mad/image.json: what was selected, what is installed, what it can do
```

**One Dockerfile per framework, readable.** Each framework has its own Dockerfile, written out step
by step: the environment, the build tools, then one `RUN` per component in build order. Single-node
serving is one target (`vllm`, `sglang`); disaggregated serving is a second target on top of it
(`vllm-di`, `sglang-di`) that adds the router and the KV transports. There is no Dockerfile per model,
and none per GPU: the GPU is a build argument.

**`compat/rocm.yaml` holds only what nothing else says.** Wheels declare their dependencies and the
indexes serve builds made for a release; MAD does not restate that. It records, per ROCm release and
framework, which base image and which build of each component to use; how a build installs when it
is not a plain wheel (a repository, a commit, the steps); what a wheel's metadata gets wrong
(`requires`, `exclude`); and which combinations runs have verified. A build from a fork says so in its
`note`: why, the upstream PR, and what retires it. There are no patch files.

**A model changes only what it needs.** A model's recipe in `models.yaml` can carry an `image:` block
that overrides components (or the base) for that model. Kimi-K3 builds vLLM from its fork commit and
AITER at a newer commit; everything else is the release's. When the fork's change lands upstream,
deleting the override line returns the model to the release's build.

**The order of precedence**, highest first: a build argument (a developer, by hand) > the model's
`image:` > the release's defaults. A build that no run in `verified` covers says
`NOT VERIFIED` and builds anyway; a release or model that does not exist stops the build and says
what exists.

**Nothing to run but `docker build`.** A few lines of Python inside the build
(`scripts/common/image/image.py`, on the base image's own Python) read the yaml and write each
component's install commands; nobody runs it to build or launch. The image records what it is in
`/opt/mad/image.json`.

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

The build prints what it selected and whether a run has verified it:

```
vllm on ROCm 7.2 for gfx942, model Kimi-K3: base rocm/vllm-dev:ci_base-0fcd9b99...@sha256:c08a4e70...
  mori         fe12a11a@di
  amd-aiter    68e42f5f@di
  flydsl       0.2.4@di
  vllm         862bfd8c@k3
  vllm-router  82dc9811@di
  ucx          da3fac2a@di
  ...
verified: 2P/2D NIAH 10K-900K (PR #193); ...
```

### 1.3 What is in an image

```bash
docker run --rm --entrypoint bash <image> -c 'cat /opt/mad/image.json'
```

It holds the selection (framework, release, GPU, model, base, each component's build and source
commit), whether it was verified, the versions really installed, and the image's features.
`/opt/mad/image/components/<component>.sh` is exactly what the build ran for each component.

### 1.4 What an image can do: features

Rules under `features:` in `compat/rocm.yaml` say what an image can do (a build that carries a change,
or a minimum version). The image records its features in `/opt/mad/image.json`, and the launch
scripts check them instead of model names: the MoRI-IO connector uses the multi-node peer-host layout
when the image has `moriio.config_peer_hosts`. `MORIIO_MULTINODE=1/0` forces it either way.

### 1.5 What did not change

| | |
|---|---|
| Card names, tags, launchers, recipes' serve flags and env | unchanged |
| What each node runs (the engine command) | unchanged; the snapshot harness checks every card |
| `madengine build` / `run` | unchanged |
| Base images and the software in the images | the same; each component installs exactly as before |

---

## Part 2, developers: change what an image holds

### 2.1 Where things live

| What | Where |
|---|---|
| How a framework image is built, step by step | `docker/<framework>.ubuntu.amd.Dockerfile` |
| A release's base and default builds per framework | `compat/rocm.yaml` `releases.<rocm>.frameworks.<framework>` |
| How one build installs | `compat/rocm.yaml` `components.<component>.<build key>` |
| What a model needs differently | `scripts/<launcher>/models.yaml` `<model>.image` |
| What runs have verified | `compat/rocm.yaml` `verified` |
| What an image can do | `compat/rocm.yaml` `features` |
| The check that they agree | `python3 scripts/common/image/image.py check` (in the offline suite) |

### 2.2 Read a release and a build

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
    68e42f5f@di:
      source:
        repo: https://github.com/ROCm/aiter.git
        commit: 68e42f5f461556596ae294200f1a3f13378c8582
        path: /tmp/aiter-src
        steps:
          - pip uninstall -y amd_aiter amd-aiter aiter 2>/dev/null || true
          - export GPU_ARCHS={gpu_arch}
          - pip install --no-build-isolation --no-deps -v .
          - cd / && rm -rf /tmp/aiter-src /opt/vllm_cache/aiter_jit /root/.aiter
```

A release can build differently on one GPU, still from the same Dockerfile: a `gfx950:` block inside
its framework entry overrides `components` (or `base`) on that GPU only. A release, its GPU block and a
model can each add `pip_constraints`, `build_env` and `checks`; they add up, in that order.

A build is one of: `url` (a wheel), `requirement` + `index` (a pinned requirement on an index),
`source` (a commit and its steps), or `run` (steps, e.g. `pip install flydsl==0.2.4`). Wheels first; a
source build when no wheel exists. `{gpu_arch}` becomes the GPU being built for.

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
component out), `pip_constraints`, `build_env` (environment for the build steps), `checks`. A
component no step of the Dockerfile names (a model's own extra build, such as fixes baked into the
installed vLLM) is installed right after vLLM by the `install --extras` step, in the order listed.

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

`image.py check` tells you if a card on a model with an `image:` block does not name it, if a model's
own base is not passed as `BASE_IMAGE`, or if a build does not exist.

### 2.6 Exercise 3: add a build

Add it once under `components:`; any release or model can then name it. Prefer a wheel:

```yaml
  amd-aiter:
    0.1.29.post1@aiter-release:
      url: https://github.com/ROCm/aiter/releases/download/v0.1.29.post1/<wheel file>.whl
```

otherwise a commit and the steps that build it (as in 2.2). Keys are `<version or short commit>@<origin>`.
A build from a fork says in its `note` why it exists, the upstream PR, and what retires it.

### 2.7 Exercise 4: try a component by hand, without editing anything

A build argument overrides one component for one build: a build key, a wheel URL,
`git+<repo>@<commit>` (built with that component's source steps), a pip requirement, or `none`.

```
$ docker build ... --build-arg TARGET=vllm-di --build-arg AITER=git+https://github.com/ROCm/aiter.git@1a2b3c4d ...
...
NOT VERIFIED: no run in compat/rocm.yaml `verified` covers this selection (amd-aiter=git+https://github.com/ROCm/aiter.git@1a2b3c4d (build argument))
```

It builds; the image records what it holds, and nobody mistakes it for a verified one.

### 2.8 Exercise 5: move a model back to upstream

When the change a model's override carries reaches the release's build, delete the override line:

```yaml
_kimi_k3_image: &kimi_k3_image
  components:
    vllm: 862bfd8c@k3        # delete this line: Kimi-K3 then builds the release's vLLM
```

Everything else is unchanged. To move every model on a release at once, change the release's
default instead.

### 2.9 Exercise 6: a new release

Add `releases."<rocm>".frameworks.<framework>` with its base and default builds, then build with
`--build-arg ROCM=<rocm>`. A release that does not exist stops the build with what exists:

```
image.py: release 7.13 has no vllm defaults (releases with vllm: 7.2)
```

When a run verifies the combination, add it to `verified` (never edit an entry).

### 2.10 Exercise 7: a new feature

```yaml
features:
  moriio.config_peer_hosts:
    why: the MoRI-IO connector reads peer hosts from kv_connector_extra_config (vllm-project/vllm#65098)
    min: {vllm: "0.34.0rc1.dev571"}          # any image whose installed vLLM is at least this
  router.moriio_dp_size:
    builds: ["vllm-router 82dc9811@di"]      # or the builds that carry it before a release
```

Branch on it in the role script (`_mad_feature <name>` in `connectors/moriio.sh`), never on a model name.

### 2.11 Debug a build

Each component is its own `RUN` step and its own script. Without Docker, write the scripts and read them:

```bash
python3 scripts/common/image/image.py select --framework vllm --recipes scripts/vllm_dissag/models.yaml \
  --rocm 7.2 --gfx gfx942 --model Kimi-K3 --target vllm-di --out /tmp/kimi-image
cat /tmp/kimi-image/components/amd-aiter.sh
```

```bash
# amd-aiter 68e42f5f@di
(
  rm -rf /tmp/aiter-src
  git clone https://github.com/ROCm/aiter.git /tmp/aiter-src
  git -C /tmp/aiter-src checkout --detach 68e42f5f... 2>/dev/null || { git -C /tmp/aiter-src fetch -q origin 68e42f5f... && ...; }
  git -C /tmp/aiter-src submodule update --init --recursive
  cd /tmp/aiter-src
  pip uninstall -y amd_aiter amd-aiter aiter 2>/dev/null || true
  export GPU_ARCHS=gfx942
  pip install --no-build-isolation --no-deps -v .
  cd / && rm -rf /tmp/aiter-src /opt/vllm_cache/aiter_jit /root/.aiter
)
```

Final checks run on a build host that may have no GPU: they import what does not touch it (MoRI) and
read versions from package metadata; importing `aiter` or `vllm` probes the GPU and fails there.

### 2.12 Before a PR

```bash
python3 scripts/common/image/image.py check     # releases, recipes, cards and the verified list agree
bash scripts/common/tests/run_offline.sh        # everything, including that check and the image tests
```

### 2.13 Rules of thumb

- A new model: an existing release's image if it fits; otherwise an `image:` block with only what differs.
- A new version of a component: a build once in `compat/rocm.yaml`, then name it where it is wanted.
- A wheel beats a source build; upstream beats a fork; when you cannot, say why in the build's note.
- Never a Dockerfile per model or per GPU, a patch file, or a branch on a model name.
