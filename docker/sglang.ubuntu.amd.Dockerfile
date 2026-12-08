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
# SGLang, as MAD builds it: target sglang (single node: the SGLang release image) and target sglang-di
# (disaggregated serving: the router, the launcher's runtime dependencies and MoRI on top).
# docs/images.md explains it all.
#
# Every command is below. What they install comes from compat/rocm.yaml (per ROCm release, the base
# image and its named images), a model's `image:` block, and build arguments, which win. From the MAD
# root:
#
#   docker build -f docker/sglang.ubuntu.amd.Dockerfile -t mad/sglang .
#   docker build -f docker/sglang.ubuntu.amd.Dockerfile -t mad/sglang-di:gfx950 \
#     --build-arg TARGET=sglang-di --build-arg ROCM=7.2 --build-arg IMAGE=sglang-di \
#     --build-arg BASE_DOCKER_GFX950=<release 7.2's SGLang base for gfx950> --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx950 .
#
# The base is BASE_DOCKER; where a release ships one SGLang image per GPU, BASE_DOCKER_GFX942 and
# BASE_DOCKER_GFX950 name them and MAD_SYSTEM_GPU_ARCHITECTURE picks one (gfx942 when unset).

ARG BASE_DOCKER=lmsysorg/sglang:v0.5.22-rocm10-mi35x@sha256:1438dd8b9000adaefb5828edb1cc5713992815d4296f4ad1a1e98dee4e9c7e5f
ARG BASE_DOCKER_GFX942=${BASE_DOCKER}
ARG BASE_DOCKER_GFX950=${BASE_DOCKER}
ARG MAD_SYSTEM_GPU_ARCHITECTURE=
ARG TARGET=sglang
FROM ${BASE_DOCKER_GFX942} AS base-gfx942
FROM ${BASE_DOCKER_GFX950} AS base-gfx950

# ---------------------------------------------------------------------------------- single node
FROM base-${MAD_SYSTEM_GPU_ARCHITECTURE:-gfx942} AS sglang
ARG BASE_DOCKER_GFX942
ARG BASE_DOCKER_GFX950
ARG TARGET
ARG ROCM=10.0
ARG MAD_SYSTEM_GPU_ARCHITECTURE
ARG IMAGE=
ARG MODEL=
# Overrides, one per component: a build key from compat/rocm.yaml, a wheel URL, a pip requirement,
# or "none" (leave it out).
ARG TYPER= PYTORCH_FID= PILLOW= SGLANG_ROUTER= PY_SPY= FLASK= PYYAML= MORI=
# Settings for the build steps only (an ARG is in the steps' environment, not the image's).
ARG PIP_BREAK_SYSTEM_PACKAGES=1 PIP_CONSTRAINT=/etc/pip-constraints.txt
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
USER root

# What to install: the release's defaults, the named image (IMAGE), the model's image: block, then the
# build arguments above,
# as plain variables in /opt/mad/rocm.env (TYPER_REQUIREMENT, ...). The build prints them, and whether
# a run has verified this combination (compat/rocm.yaml `verified`).
COPY compat/rocm.yaml /opt/mad/compat/rocm.yaml
COPY scripts/sglang/models.yaml /opt/mad/models/sglang.yaml
COPY scripts/sglang_disagg/models.yaml /opt/mad/models/sglang_disagg.yaml
COPY scripts/common/rocm/rocm.py /opt/mad/rocm.py
RUN case "$MAD_SYSTEM_GPU_ARCHITECTURE" in gfx950) base="$BASE_DOCKER_GFX950" ;; *) base="$BASE_DOCKER_GFX942" ;; esac; \
    python3 -c 'import yaml' 2>/dev/null || pip install -q --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /opt/mad/rocm.py resolve --framework sglang \
      --matrix /opt/mad/compat/rocm.yaml --recipes /opt/mad/models/sglang.yaml \
      --recipes /opt/mad/models/sglang_disagg.yaml --out /opt/mad \
      --rocm "$ROCM" --gfx "$MAD_SYSTEM_GPU_ARCHITECTURE" --image "$IMAGE" --model "$MODEL" --target "$TARGET" \
      --base "$base" \
      --set TYPER="$TYPER" --set PYTORCH_FID="$PYTORCH_FID" --set PILLOW="$PILLOW" \
      --set SGLANG_ROUTER="$SGLANG_ROUTER" --set PY_SPY="$PY_SPY" --set FLASK="$FLASK" \
      --set PYYAML="$PYYAML" --set MORI="$MORI"; \
    rm -rf /tmp/pyyaml; \
    cp /opt/mad/pip-constraints.txt /etc/pip-constraints.txt

# What the benchmark scripts need besides SGLang.
RUN . /opt/mad/rocm.env; \
    if [ -n "${TYPER_URL:-${TYPER_REQUIREMENT:-}}" ]; then pip install "${TYPER_URL:-$TYPER_REQUIREMENT}"; fi; \
    if [ -n "${PYTORCH_FID_URL:-${PYTORCH_FID_REQUIREMENT:-}}" ]; then pip install --no-cache-dir "${PYTORCH_FID_URL:-$PYTORCH_FID_REQUIREMENT}"; fi; \
    if [ -n "${PILLOW_URL:-${PILLOW_REQUIREMENT:-}}" ]; then pip install --no-cache-dir "${PILLOW_URL:-$PILLOW_REQUIREMENT}"; fi

# The single-node image's place to work, as the release image cards expect.
ENV WORKSPACE_DIR=/workspace
RUN mkdir -p $WORKSPACE_DIR
WORKDIR $WORKSPACE_DIR

# ------------------------------------------------------------------------- disaggregated serving
FROM sglang AS sglang-di
# The disaggregated-serving images' environment, as they were validated.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONPATH=$PYTHONPATH:/sgl-workspace/mori:/sgl-workspace/aiter:
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list; \
    apt-get update -y; \
    apt-get install -y --no-install-recommends ca-certificates curl git jq wget libatomic1 libgomp1 \
      ibverbs-utils libibverbs-dev openmpi-bin libopenmpi-dev libpci-dev libdw1 locales \
      libgrpc-dev libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc cmake

# The router and the launcher's runtime dependencies, at the versions the validated image has.
RUN . /opt/mad/rocm.env; \
    if [ -n "${SGLANG_ROUTER_URL:-${SGLANG_ROUTER_REQUIREMENT:-}}" ]; then pip install "${SGLANG_ROUTER_URL:-$SGLANG_ROUTER_REQUIREMENT}"; fi; \
    if [ -n "${PY_SPY_URL:-${PY_SPY_REQUIREMENT:-}}" ]; then pip install "${PY_SPY_URL:-$PY_SPY_REQUIREMENT}"; fi; \
    if [ -n "${FLASK_URL:-${FLASK_REQUIREMENT:-}}" ]; then pip install "${FLASK_URL:-$FLASK_REQUIREMENT}"; fi; \
    if [ -n "${PYYAML_URL:-${PYYAML_REQUIREMENT:-}}" ]; then pip install "${PYYAML_URL:-$PYYAML_REQUIREMENT}"; fi

# MoRI, editable in /sgl-workspace/mori (gfx942; gfx950's base ships the MoRI it needs).
RUN . /opt/mad/rocm.env; \
    if [ -z "${MORI_COMMIT:-}" ]; then echo "MoRI: the base's"; exit 0; fi; \
    rm -rf /sgl-workspace/mori; \
    git clone "$MORI_REPO" /sgl-workspace/mori && cd /sgl-workspace/mori; \
    git checkout --detach "$MORI_COMMIT" || { git fetch -q origin "$MORI_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    git submodule update --init --recursive; \
    pip install -r requirements-build.txt; \
    pip install -e .
RUN python3 -c 'import importlib.metadata as m, sglang, mori; print("sglang", m.version("sglang"))'
WORKDIR /sgl-workspace

# ---------------------------------------------------------------------------------- the image
FROM ${TARGET}
# The image's own checks (its image: block and release). /opt/mad/rocm.env stays in the image: what it
# was built with, and whether that was verified.
RUN cat /opt/mad/checks.sh; bash /opt/mad/checks.sh; pip3 list
