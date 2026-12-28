#!/usr/bin/env python3
"""rocm.py for SGLang: the same commands, run by the same functions (rocm.py main), with --framework
sglang as the default. This file holds only what differs for SGLang: its Dockerfile, its components and
the packages of its stack.

An SGLang image (frameworks.sglang.images.<name> of compat/rocm-<rocm>.yaml) is its base, by digest, its
Python, its `gpus` and its `wheels`: the ROCm SDK, torch and Triton by the url of their file, and what
SGLang builds from a commit (SGLang, AITER, Mooncake, TileLang, ...) by git+<repo>@<commit>. SGLang
patches some of those sources before it builds them, so the wheels are a record that is checked, and the
image builds only on its own base. What the build adds to it are its release's `components`: what the
benchmark scripts need besides SGLang.

  rocm_sglang.py resolve [--rocm R] [--gfx G] [--image NAME] [--base IMAGE] [--set PREFIX=VALUE ...] --out DIR
  rocm_sglang.py check
  rocm_sglang.py add-image --rocm R --name sglang-X.Y.Z-mi35x --base IMAGE@sha256:... --python X.Y --gpus gfx950 [--wheels FILE]
  rocm_sglang.py links [--image NAME] [--all]
  rocm_sglang.py inspect --image NAME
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

# The packages of the stack an SGLang image records, by component, as in rocm.py STEPS.

STACK = {
    "rocm-sdk": ("rocm-sdk-core", "rocm-sdk-"),
    "torch": ("torch", "amd-torch-device-"),
    "torchvision": ("torchvision", "amd-torchvision-device-"),
    "torchaudio": ("torchaudio",), "triton": ("triton",), "amd-aiter": ("amd-aiter",), "mooncake": ("mooncake",),
    "tilelang": ("tilelang",), "fast-hadamard-transform": ("fast-hadamard-transform",), "mori": ("amd-mori",),
    "nixl": ("nixl-rocm",), "sglang": ("sglang",),
}

# The distributions that hold those components in an SGLang image, where they differ from rocm.py CONTENTS.

STACK_CONTENTS = {"rocm-sdk": ("rocm-sdk-core",), "mori": ("amd-mori", "amd_mori", "mori"), "nixl": ("nixl-rocm", "nixl_rocm", "nixl"),
                  "fast-hadamard-transform": ("fast-hadamard-transform", "fast_hadamard_transform"), "sglang": ("sglang",)}

# SGLang's entry in each table of rocm.py.

TABLES = ((rocm.DOCKERFILES, {FRAMEWORK: DOCKERFILE}), (rocm.COMPONENTS, {FRAMEWORK: COMPONENTS}), (rocm.STEPS, {FRAMEWORK: STACK}),
          (rocm.BUILDS_ONLY_ON_OWN_BASE, {FRAMEWORK: True}), (rocm.CONTENTS, STACK_CONTENTS))

if __name__ == "__main__":
    for table, sglang_entry in TABLES:
        table.update(sglang_entry)
    sys.exit(rocm.main(framework=FRAMEWORK))
