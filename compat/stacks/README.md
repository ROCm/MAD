# Stacks

One file per image MAD builds with the generic
[`docker/mad_stack.ubuntu.amd.Dockerfile`](../../docker/mad_stack.ubuntu.amd.Dockerfile). The file
name is the stack name: `vllm-kimi-k3.yaml` is `MAD_STACK=vllm-kimi-k3`. Why and how:
[docs/stacks.md](../../docs/stacks.md).

A stack keeps its workload's own base image -- bases are known to work and carry packages and
settings the workloads need -- and installs on it, in order, builds from `components:` in
[`../rocm.yaml`](../rocm.yaml): a wheel when one exists, otherwise a source build at a pinned commit
with its steps in the build entry. A component a stack does not list stays as the base ships it.
The builds, their `deltas:` and the `features:` stay in `rocm.yaml`, shared by every stack.

| Key | What it holds |
|---|---|
| `base` | the base image per GPU architecture (the card's `BASE_DOCKER` must equal it) |
| `extends` | another stack whose settings this one starts from |
| `abstract: true` | settings for other stacks to extend; not an image (`vllm-di`) |
| `system_packages` | apt packages installed before the components (with the builds' own) |
| `setup` | shell steps before the components (e.g. pip constraints) |
| `env` | environment for the build steps and for every bash in the running image |
| `components` | `"<component> <build>"` in install order; a build whose `gpu_arch` excludes the target is skipped |
| `finish` | shell steps after the components: checks the finished image must pass, then cleanup |
| `variants` | per GPU, settings that differ on it (`{gfx950: {components: [...]}}`) |
| `gpu_stacks` | instead of everything above: each GPU's own stack (`{gfx942: vllm-mori121, gfx950: vllm-kimi-k3}`), for a card that runs on either GPU with that GPU's validated stack |
| `upstream` | optional: the upstream recipe the stack follows (`recipe: {repo, path, ref}`, `track`, `pins`: recipe build argument -> our component), so `stack.py drift` can report how far the stack has moved from it |

`extends` and `variants` merge by one rule: `env` merges, `system_packages` add up, any other key
given replaces the parent's. `{gpu_arch}` anywhere becomes the target architecture. MAD holds no
patch files: a change not yet upstream is a commit (any fork) declared under `deltas:`.

```bash
python3 scripts/common/stack/stack.py show vllm-kimi-k3     # what it installs, its deltas and features
python3 scripts/common/stack/stack.py docker vllm-kimi-k3   # the plain docker build command
python3 scripts/common/stack/stack.py check                 # every stack, build, delta and card agree
python3 scripts/common/stack/stack.py drift                 # (online) drift from the upstream recipes the stacks follow
```
