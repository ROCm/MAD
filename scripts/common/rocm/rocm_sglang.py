#!/usr/bin/env python3
"""rocm.py for SGLang: the same commands, run by the same functions (rocm.py main), with --framework
sglang as the default. This file holds only what differs for SGLang: its Dockerfile and its components.

SGLang builds its image from commits (SGLang, AITER, Mooncake, TileLang, ...), so there is no file to
record: an SGLang image (frameworks.sglang.images.<name> of compat/rocm-<rocm>.yaml) is its base, by
digest, its Python and its `gpus`. It has no `wheels`, and it builds only on its own base. What the
build adds to it are its release's `components`: what the benchmark scripts need besides SGLang.

  rocm_sglang.py resolve [--rocm R] [--gfx G] [--image NAME] [--base IMAGE] [--set PREFIX=VALUE ...] --out DIR
  rocm_sglang.py check
  rocm_sglang.py add-image --rocm R --name sglang-X.Y.Z-mi35x --base IMAGE@sha256:... --python X.Y --gpus gfx950
  rocm_sglang.py verify --out DIR
  rocm_sglang.py stack --image NAME [--base IMAGE] [--evidence TEXT]
"""

import sys

import rocm

FRAMEWORK = "sglang"
DOCKERFILE = "docker/sglang.ubuntu.amd.Dockerfile"

# What the Dockerfile has a step for, as in rocm.py COMPONENTS.

COMPONENTS = {
    "typer": ("TYPER", ("requirement", "url")),
    "pytorch-fid": ("PYTORCH_FID", ("requirement", "url")),
    "pillow": ("PILLOW", ("requirement", "url")),
}

# SGLang's entry in each table of rocm.py. STEPS is empty because no step installs a wheel, which is how
# rocm.py knows that an SGLang image has none.

TABLES = ((rocm.DOCKERFILES, {FRAMEWORK: DOCKERFILE}), (rocm.COMPONENTS, {FRAMEWORK: COMPONENTS}),
          (rocm.STEPS, {FRAMEWORK: {}}), (rocm.CONTENTS, {FRAMEWORK: (FRAMEWORK,)}))

if __name__ == "__main__":
    for table, sglang_entry in TABLES:
        table.update(sglang_entry)
    sys.exit(rocm.main(framework=FRAMEWORK))
