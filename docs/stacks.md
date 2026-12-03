# Stacks: upstream recipes, AMD builds, declared deltas

This page explains how MAD's distributed-inference images are built, why they are built this way,
and how to use and change them. Start with "Why", then "How a build works"; the reference sections
follow.

- [Why](#why)
- [How a build works](#how-a-build-works)
- [How a run uses it: features](#how-a-run-uses-it-features)
- [Deltas: specialization is allowed, never anonymous](#deltas-specialization-is-allowed-never-anonymous)
- [What stays the same](#what-stays-the-same)
- [Costs and limits](#costs-and-limits)
- [Build a stack](#build-a-stack)
- [Use it in a card](#use-it-in-a-card)
- [Add or change a stack](#add-or-change-a-stack)
- [Add a feature](#add-a-feature)
- [See every difference from upstream](#see-every-difference-from-upstream)
- [Update the mirrored recipe](#update-the-mirrored-recipe)

## Why

Every image MAD runs has to answer three questions:

1. **How is it built?** Which Dockerfile, which steps.
2. **What goes into it?** Which torch, AITER, MoRI, vLLM; and any change that is not upstream yet.
3. **What can it do?** Which features the launchers may rely on when they run it.

MAD has answered these three ways:

| | Per-model Dockerfiles (before) | Generated from a spec (tried, dropped) | Stacks (now) |
|---|---|---|---|
| How it is built | a hand-written Dockerfile per model (hundreds of lines: clone a dozen repositories, patch, build) | madengine generated a Dockerfile at build time | **upstream's own official recipe, copied verbatim, never edited** |
| What goes in | hard-coded inside each Dockerfile | a spec selecting builds from `compat/rocm.yaml` | **a stack in `compat/rocm.yaml`: values for upstream's own build arguments** |
| Changes not yet upstream | patches and `sed` inside Dockerfiles; patches applied at run time | patch files | **a commit on a branch (any fork), declared as a delta with what retires it** |
| What it can do | scripts guess from the model name, or probe `--help` | the same | **features: rules in `compat/rocm.yaml`; scripts ask "does this image have X?"** |
| Needs | Docker | madengine | Docker (and a small MAD script for maintainers) |

The per-model Dockerfiles held real knowledge, but it was scattered: each model's file was mostly the
same as the next, and nobody could tell what differed from upstream, why, or when the difference
could go. Generating the Dockerfile centralized the knowledge but hid the recipe: an image could not
be read or built without madengine. Stacks keep what was right about both: the recipe is visible
(it is upstream's own file) and the knowledge is in one place (`compat/rocm.yaml`).

**The principle:** MAD builds every image the way its framework officially builds it, and AMD's value
comes in through that recipe's own inputs -- the base image and the components (ROCm builds,
specific commits, wheels). Mirroring the official recipe keeps MAD in sync with how the software is
meant to work; the inputs are where AMD's hardware and framework optimizations live.

**Why upstream's recipe fits:** vLLM's official ROCm build (`docker/Dockerfile.rocm_base` and
`docker/Dockerfile.rocm` in the vLLM repository) already takes every component as a pair of build
arguments, builds each one into a wheel in its own stage, and can build vLLM from any repository
and commit:

```
ARG MORI_REPO=https://github.com/ROCm/mori.git      ARG MORI_BRANCH=v1.1.0
ARG AITER_REPO=https://github.com/ROCm/aiter.git    ARG AITER_BRANCH=v0.1.19
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git   ARG VLLM_BRANCH=main
(torch, triton, flash-attention, NIXL/UCX, rocSHMEM and DeepEP the same way)
```

So MAD does not need to write a recipe: a stack says "upstream's recipe, with MoRI at this commit,
AITER at that one, and vLLM from this commit". The wheels those components need are built by
upstream's own stages from the pinned commits: reproducible, nothing to publish or host. When a
ROCm-built wheel exists for a component, the stack uses it instead.

## How a build works

The `vllm-kimi-k3` stack, shortened:

```yaml
stacks:
  vllm-kimi-k3:
    upstream: {mirror: docker/upstream/vllm/MIRROR.yaml}     # vLLM's recipe at commit 9a7ae4b8
    source:                                                   # build vLLM from this commit
      repo: https://github.com/<owner>/vllm.git
      commit: 862bfd8c...
      delta: {why: Kimi-K3 serving fixes, upstream: not yet proposed, retires_when: ...}
    args:                                                     # upstream's own build arguments
      Dockerfile.rocm_base: {MORI_BRANCH: fe12a11a..., AITER_BRANCH: 68e42f5f...}
    extras:                                                   # what upstream's recipe does not build
      vllm-router: {pip: "git+...router.git@82dc9811...", delta: {upstream: vllm-project/router#181}}
      flydsl: {pip_index: flydsl==0.2.4}
    checks: ["vllm-router --help 2>&1 | grep -q moriio"]
```

It becomes three builds:

```
1. upstream's docker/Dockerfile.rocm_base   with MORI_BRANCH, AITER_BRANCH
     -> the base: torch, triton, AITER, MoRI ... each built by upstream's own stage
2. upstream's docker/Dockerfile.rocm        with BASE_IMAGE=<1>, VLLM_REPO/VLLM_BRANCH=<the source commit>
     -> upstream's vLLM image, built from that commit
3. MAD's docker/mad/overlay.Dockerfile      with UPSTREAM_IMAGE=<2>
     -> adds the extras (router, FlyDSL), runs the checks, writes /opt/mad/stack.json
```

Steps 1 and 2 are upstream's files, untouched. Step 3 is the only MAD-written Dockerfile, and it is
generic: no model, stack or GPU name in it; every stack uses it. Adding a model is a few lines of
`compat/rocm.yaml`, not a Dockerfile.

The image records what it is in `/opt/mad/stack.json`: the stack, its builds, features and deltas,
and the versions it really holds.

## How a run uses it: features

The launch scripts used to decide behaviour from the model name, for example "DeepSeek-V4 uses the
multi-node MoRI-IO layout". What that really meant is "DeepSeek-V4's image has a vLLM whose MoRI-IO
connector reads peer hosts from its config (vLLM #65098); the others do not yet". The model name was
standing in for a property of the image.

A feature writes that property down once:

```yaml
features:
  moriio.config_peer_hosts:
    why: the MoRI-IO connector reads peer hosts from kv_connector_extra_config (vllm-project/vllm#65098)
    min: {vllm: "0.34.0rc1.dev571"}        # any stack whose vLLM is at least this has it
```

and the script asks the real question (`_mad_feature moriio.config_peer_hosts`). A card names its
stack (`MAD_STACK`); the launcher computes the stack's features and passes them to the containers
(`MAD_STACK_FEATURES`); an image built from a stack also carries its own in `/opt/mad/stack.json`.

This is what lets MAD generalize over time: when an image's vLLM moves past the release that adds a
feature, every card on it gets the behaviour, with no code change and no new model-name rule. New
hardware features arriving in the wheels work the same way.

## Deltas: specialization is allowed, never anonymous

Best performance often needs something not yet upstream. That is allowed; it must be declared. Every
build that is not upstream's says:

- **where it lives**: upstream, an organization's fork, or a personal fork (allowed: engineers on other
  teams contribute their best versions; the ledger lists it so it is known);
- **why** it exists;
- **the upstream PR** that carries it (or "not yet proposed");
- **what retires it** (a release, or a feature in an upstream build).

MAD holds no patch files: a change lives as a commit on a branch, the way it will land upstream.
`stack.py ledger` lists every delta of every stack.

## What stays the same

- Cards (`models.json`), recipes (`models.yaml`) and the launchers work as before; a card gains
  `MAD_STACK`.
- Every card's per-node engine commands are unchanged (the snapshot harness checks it).
- madengine keeps working and becomes optional.

## Costs and limits

- **The first build is slow.** Following upstream's recipe exactly means building its base (torch
  included) from source the first time; Docker caches it after.
- **vLLM first.** SGLang has its own upstream recipe; it is mirrored the same way next.
- **Differences become visible.** Pieces not yet upstream still exist; the ledger now shows them.

## Build a stack

From the MAD root, with Docker:

```bash
python3 scripts/common/stack/stack.py plan vllm-kimi-k3     # the build, as plain docker commands
python3 scripts/common/stack/stack.py build vllm-kimi-k3    # run it (docker buildx bake)
```

`plan` prints the three builds above as plain `docker build` commands you can run or change by hand.

## Use it in a card

```json
"env_vars": {"MAD_STACK": "vllm-kimi-k3", ...}
```

`MAD_STACK_FEATURES` states features directly, for an image built some other way.

## Add or change a stack

In `compat/rocm.yaml` under `stacks:` (the full form is in the `vllm-kimi-k3` entry):

- Change a component's commit: change its argument. Nothing else moves.
- A change not yet upstream: point the source (or the extra) at the commit that carries it and fill
  in its `delta`.
- A component the wheel team builds: use its wheel instead of a source build.
- A piece upstream's recipe does not build: add it under `extras` (a pinned commit or a pinned
  version), with a `delta` when it is not upstream's.

## Add a feature

Add one rule under `features:` (`min` versions, or `builds` that carry it before a release) and
branch on it in the role script with `_mad_feature <name>`. Every stack that matches gets it.

## See every difference from upstream

```bash
python3 scripts/common/stack/stack.py ledger         # every delta: what, where it lives, why, what retires it
python3 scripts/common/stack/stack.py check-mirror   # the mirrored recipes are still verbatim (--online: and upstream's)
```

The offline suite runs the stack tests (`scripts/common/stack/tests`), including the mirror check.

## Update the mirrored recipe

Copy upstream's files at the new commit into `docker/upstream/<framework>/`, update `MIRROR.yaml`
(commit and sha256), and rebuild the stacks that use it.
