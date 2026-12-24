# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
###############################################################################
#
# MIT License
#
# Copyright (c) 2025 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
#################################################################################
# SGLang on one node, as MAD builds it. docs/images.md explains it all.
#
# Every command is below. What they install comes from compat/ (rocm.yaml, and one file per ROCm
# release): one entry per SGLang image (sglang-0.5.22-mi35x, sglang-0.5.22-mi30x, ...), the docker image
# SGLang ships, its Python and the GPUs it is built for. The base picks the stack: an SGLang image is
# its own stack (SGLang builds it from commits, so no wheels are recorded and it builds only on its
# own base), and the build adds what the benchmark scripts need besides SGLang (typer, pytorch-fid,
# pillow). A build argument overrides one of those. From the MAD root:
#
#   docker build -f docker/sglang.ubuntu.amd.Dockerfile -t mad/sglang .                  # the default stack (gfx950)
#   ... --build-arg BASE_DOCKER=lmsysorg/sglang:v0.5.22-rocm10-mi30x                      # the gfx942 image
#   ... --build-arg TYPER=typer==<version>                                                # another typer
#   ... --build-arg BASE_DOCKER=<an SGLang image rocm.yaml does not record>              # as it ships, not verified

ARG BASE_DOCKER=lmsysorg/sglang:v0.5.22-rocm10-mi35x@sha256:1438dd8b9000adaefb5828edb1cc5713992815d4296f4ad1a1e98dee4e9c7e5f

FROM ${BASE_DOCKER}
ARG BASE_DOCKER

# The ROCm release in compat/rocm.yaml: by default the one that records the base (or IMAGE).

ARG ROCM=
ARG MAD_SYSTEM_GPU_ARCHITECTURE=
ARG IMAGE=

# Overrides, one per component: a build key from compat/rocm.yaml, a pip requirement, a wheel URL, or
# "none" (keep the base's).

ARG TYPER= PYTORCH_FID= PILLOW=

# bash runs the steps: the component loop below reads each variable of /opt/mad/rocm.env by its name.

SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
USER root

# What to install: the release's components, the image the base names (or IMAGE), then the build
# arguments above, as plain variables in /opt/mad/rocm.env (TYPER_REQUIREMENT, ...). The build prints
# them, and whether this combination is verified (compat/rocm.yaml `verified`). rocm_sglang.py is the
# SGLang equivalent of rocm.py, and reads compat/ with it.

COPY compat/rocm.yaml compat/rocm-*.yaml /opt/mad/compat/
COPY scripts/common/rocm/rocm.py scripts/common/rocm/rocm_sglang.py /opt/mad/
RUN set -e; python3 -c 'import yaml' 2>/dev/null || pip install -q --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /opt/mad/rocm_sglang.py resolve --matrix /opt/mad/compat/rocm.yaml --out /opt/mad \
      --rocm "$ROCM" --gfx "$MAD_SYSTEM_GPU_ARCHITECTURE" --image "$IMAGE" --base "$BASE_DOCKER" --set TYPER="$TYPER" --set PYTORCH_FID="$PYTORCH_FID" --set PILLOW="$PILLOW"; \
    rm -rf /tmp/pyyaml

# What the benchmark scripts need besides SGLang, one component per pass of the loop, in this order:
# typer (the hf CLI of huggingface_hub 1.x needs 0.17 or newer), and pytorch-fid and pillow (the
# image-generation benchmarks). A pass runs pip install of the component's wheel URL, and pip install
# of its pip requirement; one left out ("none") has neither and keeps what the base has. The base's
# own pip constraints (its ENV PIP_CONSTRAINT, which pins its torch) stay in force, with the image's
# (compat/rocm.yaml `pip_constraints`) after them.

RUN set -e; . /opt/mad/rocm.env; export PIP_CONSTRAINT="${PIP_CONSTRAINT:+$PIP_CONSTRAINT }/opt/mad/pip-constraints.txt"; \
    for component_prefix in TYPER PYTORCH_FID PILLOW; do \
      component_url_variable="${component_prefix}_URL"; \
      component_requirement_variable="${component_prefix}_REQUIREMENT"; \
      if [ -n "${!component_url_variable:-}" ]; then pip install --no-cache-dir "${!component_url_variable}"; fi; \
      if [ -n "${!component_requirement_variable:-}" ]; then pip install --no-cache-dir "${!component_requirement_variable}"; fi; \
    done

# The image's checks (compat/rocm.yaml `checks`), and whether it holds what was verified (the verdict
# also goes into /opt/mad/rocm.env, which stays in the image: what it was built with).

RUN set -e; cat /opt/mad/checks.sh; bash /opt/mad/checks.sh; pip3 list; python3 /opt/mad/rocm_sglang.py verify --out /opt/mad
ENV WORKSPACE_DIR=/workspace
RUN mkdir -p $WORKSPACE_DIR
WORKDIR $WORKSPACE_DIR
