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
# SGLang, as MAD builds it: target sglang (single node). docs/images.md explains it all.
#
# Every command is below. What they install comes from compat/rocm.yaml (the release's defaults for
# SGLang) and, for a model whose recipe needs something else, its `image:` block in
# scripts/sglang/models.yaml; a build argument overrides either. From the MAD root:
#
#   docker build -f docker/sglang.ubuntu.amd.Dockerfile -t mad/sglang .
#   ... --build-arg MODEL=Muse-Spark-Open-816B-A42B --build-arg BASE_IMAGE_GFX950=<its base> \
#       --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx950                    # a model with its own base
#
# A release can ship one SGLang image per GPU; MAD_SYSTEM_GPU_ARCHITECTURE picks it (gfx942 when unset).

ARG BASE_IMAGE_GFX942=lmsysorg/sglang:v0.5.22-rocm10-mi35x@sha256:1438dd8b9000adaefb5828edb1cc5713992815d4296f4ad1a1e98dee4e9c7e5f
ARG BASE_IMAGE_GFX950=lmsysorg/sglang:v0.5.22-rocm10-mi35x@sha256:1438dd8b9000adaefb5828edb1cc5713992815d4296f4ad1a1e98dee4e9c7e5f
ARG MAD_SYSTEM_GPU_ARCHITECTURE=
ARG TARGET=sglang
FROM ${BASE_IMAGE_GFX942} AS base-gfx942
FROM ${BASE_IMAGE_GFX950} AS base-gfx950

# ---------------------------------------------------------------------------------- single node
FROM base-${MAD_SYSTEM_GPU_ARCHITECTURE:-gfx942} AS sglang
ARG BASE_IMAGE_GFX942
ARG BASE_IMAGE_GFX950
ARG TARGET
ARG ROCM=10.0
ARG MAD_SYSTEM_GPU_ARCHITECTURE
ARG MODEL=
# Overrides, one per component: a build key from compat/rocm.yaml, a wheel URL, a pip requirement,
# or "none" (leave it out).
ARG TYPER= PYTORCH_FID= PILLOW=
# Settings for the build steps only (an ARG is in the steps' environment, not the image's).
ARG PIP_BREAK_SYSTEM_PACKAGES=1 PIP_CONSTRAINT=/etc/pip-constraints.txt
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
USER root

# What to install: the release's defaults, the model's image: block, then the build arguments above,
# as plain variables in /opt/mad/rocm.env (TYPER_REQUIREMENT, ...). The build prints them, and whether
# a run has verified this combination (compat/rocm.yaml `verified`).
COPY compat/rocm.yaml /opt/mad/compat/rocm.yaml
COPY scripts/sglang/models.yaml /opt/mad/models/sglang.yaml
COPY scripts/sglang_disagg/models.yaml /opt/mad/models/sglang_disagg.yaml
COPY scripts/common/rocm/rocm.py /opt/mad/rocm.py
RUN case "$MAD_SYSTEM_GPU_ARCHITECTURE" in gfx950) base="$BASE_IMAGE_GFX950" ;; *) base="$BASE_IMAGE_GFX942" ;; esac; \
    python3 -c 'import yaml' 2>/dev/null || pip install -q --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /opt/mad/rocm.py resolve --framework sglang \
      --matrix /opt/mad/compat/rocm.yaml --recipes /opt/mad/models/sglang.yaml \
      --recipes /opt/mad/models/sglang_disagg.yaml --out /opt/mad \
      --rocm "$ROCM" --gfx "$MAD_SYSTEM_GPU_ARCHITECTURE" --model "$MODEL" --target "$TARGET" \
      --base "$base" \
      --set TYPER="$TYPER" --set PYTORCH_FID="$PYTORCH_FID" --set PILLOW="$PILLOW"; \
    rm -rf /tmp/pyyaml; \
    cp /opt/mad/pip-constraints.txt /etc/pip-constraints.txt

# What the benchmark scripts need besides SGLang.
RUN . /opt/mad/rocm.env; \
    if [ -n "${TYPER_URL:-${TYPER_REQUIREMENT:-}}" ]; then pip install "${TYPER_URL:-$TYPER_REQUIREMENT}"; fi; \
    if [ -n "${PYTORCH_FID_URL:-${PYTORCH_FID_REQUIREMENT:-}}" ]; then pip install --no-cache-dir "${PYTORCH_FID_URL:-$PYTORCH_FID_REQUIREMENT}"; fi; \
    if [ -n "${PILLOW_URL:-${PILLOW_REQUIREMENT:-}}" ]; then pip install --no-cache-dir "${PILLOW_URL:-$PILLOW_REQUIREMENT}"; fi

# ---------------------------------------------------------------------------------- the image
FROM ${TARGET}
# The model's own checks (its image: block). /opt/mad/rocm.env stays in the image: what it was built
# with, and whether that was verified.
RUN cat /opt/mad/checks.sh; bash /opt/mad/checks.sh; pip3 list
ENV WORKSPACE_DIR=/workspace
RUN mkdir -p $WORKSPACE_DIR
WORKDIR $WORKSPACE_DIR
