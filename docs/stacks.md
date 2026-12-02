# Stacks: upstream recipes, AMD wheels, declared deltas

A stack is what an image is. MAD builds every image the way its framework officially builds it, and
puts AMD's pieces in through that recipe's own build arguments:

- **How to build and run** is upstream's official recipe, mirrored verbatim under `docker/upstream/`
  (for vLLM: `Dockerfile.rocm_base` and `Dockerfile.rocm`). MAD never edits these files.
- **What goes into it** is the stack in [`compat/rocm.yaml`](../compat/rocm.yaml): the values of the
  recipe's own build arguments (which commit of MoRI, AITER, vLLM ...) and the few builds the recipe
  does not cover, which the one generic [`docker/mad/overlay.Dockerfile`](../docker/mad/overlay.Dockerfile)
  adds from pinned commits.
- **What the image can do** is its features (rules in `compat/rocm.yaml`). The launchers branch on
  features, never on model names.

Everything that differs from upstream is a **delta**: it says where it lives (upstream, an org fork, or
a personal fork -- allowed, never hidden), why it exists, the upstream PR that carries it, and what
retires it.

## Build a stack

From the MAD root, with Docker:

```bash
python3 scripts/common/stack/stack.py plan vllm-kimi-k3     # the build, as plain docker commands
python3 scripts/common/stack/stack.py build vllm-kimi-k3    # run it (docker buildx bake)
```

`plan` prints three builds: upstream's base recipe, upstream's main recipe (on the stack's source
commit), and the MAD overlay. Each is a plain `docker build` you can run or change by hand. The image
records what it is in `/opt/mad/stack.json`: the stack, its builds, features and deltas, and the
versions it really holds.

The first build of a stack builds upstream's base from source (torch and the libraries it pins), so it
takes a while; Docker caches it for the next.

## Use it in a card

A card names its stack, and the launcher resolves the stack's features for the role scripts:

```json
"env_vars": {"MAD_STACK": "vllm-kimi-k3", ...}
```

`MAD_STACK_FEATURES` states features directly (for an image built some other way).

## Add or change a stack

In `compat/rocm.yaml` under `stacks:`:

```yaml
  vllm-kimi-k3:
    framework: vllm
    upstream: {mirror: docker/upstream/vllm/MIRROR.yaml}       # which official recipe, at which commit
    source:                                                    # the framework source it builds
      repo: https://github.com/<owner>/vllm.git
      commit: <full sha>
      delta: {why: ..., upstream: <PR or "not yet proposed">, retires_when: {vllm: <release>}}
    args:                                                      # the recipe's own build arguments
      Dockerfile.rocm_base: {MORI_BRANCH: <sha>, AITER_BRANCH: <sha>}
      Dockerfile.rocm: {REMOTE_VLLM: "1"}
    extras:                                                    # what the recipe does not build
      vllm-router: {build: <key>, pip: "git+https://...@<sha>", delta: {...}}
      flydsl: {pip_index: flydsl==0.2.4}
    checks: ["vllm-router --help 2>&1 | grep -q moriio"]      # required of the finished image
```

- Change a component's commit: change its argument. Nothing else moves.
- A change not yet upstream: point the source (or the extra) at the commit that carries it and fill in
  its `delta`. MAD holds no patch files.
- A component the wheel team builds: use its wheel instead of a source build.

## Add a feature

When a framework gains something a launcher should use, add one rule under `features:` and branch on
it in the role script (`_mad_feature <name>`):

```yaml
features:
  moriio.config_peer_hosts:
    why: the MoRI-IO connector reads peer hosts from kv_connector_extra_config (vllm-project/vllm#65098)
    min: {vllm: "0.34.0rc1.dev571"}      # any stack whose vLLM is at least this has it
    builds: ["<build key>"]              # or a build that carries it before a release
```

Every stack that matches gets the feature; when its wheel moves past the release, the card moves with
it, with no code change.

## See every difference from upstream

```bash
python3 scripts/common/stack/stack.py ledger         # every delta: what, where it lives, why, what retires it
python3 scripts/common/stack/stack.py check-mirror   # the mirrored recipes are still verbatim (--online: and upstream's)
```

The offline suite runs `check-mirror` and the stack tests (`scripts/common/stack/tests`).

## Update the mirrored recipe

Copy upstream's files at the new commit into `docker/upstream/<framework>/`, update `MIRROR.yaml`
(commit and sha256), and rebuild the stacks that use it.
