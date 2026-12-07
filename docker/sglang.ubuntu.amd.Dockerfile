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
# SGLang, as MAD builds it: single node (target sglang, the SGLang release image as it ships) and
# disaggregated serving (target sglang-di: the router, the launcher's runtime dependencies and MoRI).
# docs/images.md explains it all.
#
# Every command is below. What they install comes from compat/rocm.yaml (the release's defaults for
# SGLang) and, for a model whose recipe needs other builds, its `image:` block in
# scripts/sglang_disagg/models.yaml; a build argument overrides either. From the MAD root:
#
#   docker build -f docker/sglang.ubuntu.amd.Dockerfile -t mad/sglang-di:gfx942 \
#     --build-arg TARGET=sglang-di --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
#
# SGLang ships one release image per GPU; MAD_SYSTEM_GPU_ARCHITECTURE picks it.

ARG BASE_IMAGE_GFX942=lmsysorg/sglang:v0.5.12.post1-rocm720-mi30x@sha256:c57e916022622cd9ce00da1ab95314f531abc55de8146bf226dd8f4d938e5d5a
ARG BASE_IMAGE_GFX950=rocm/sgl-dev:v0.5.20-rocm720-mi35x-20260924@sha256:baadaba198e23c46c1dd651b5edefae8000bd5430943bd10b246b563905b3ecf
ARG MAD_SYSTEM_GPU_ARCHITECTURE
ARG TARGET=sglang
FROM ${BASE_IMAGE_GFX942} AS base-gfx942
FROM ${BASE_IMAGE_GFX950} AS base-gfx950

# ---------------------------------------------------------------------------------- single node
FROM base-${MAD_SYSTEM_GPU_ARCHITECTURE:-gfx942} AS sglang
ARG BASE_IMAGE_GFX942
ARG BASE_IMAGE_GFX950
ARG TARGET
ARG ROCM=7.2
ARG MAD_SYSTEM_GPU_ARCHITECTURE
ARG MODEL=
# Overrides, one per component: a build key from compat/rocm.yaml, git+<repo>@<commit>, a wheel URL,
# a pip requirement, or "none" (keep the base's, or leave it out).
ARG SGLANG_ROUTER= PY_SPY= FLASK= PYYAML= MORI=
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONPATH=$PYTHONPATH:/sgl-workspace/mori:/sgl-workspace/aiter:

# What to install: the release's defaults, the model's image: block, then the build arguments above,
# as plain variables in /opt/mad/rocm.env (SGLANG_ROUTER_REQUIREMENT, MORI_REPO, MORI_COMMIT, ...).
# The build prints them, and whether a run has verified this combination (compat/rocm.yaml `verified`).
COPY compat/rocm.yaml /opt/mad/compat/rocm.yaml
COPY scripts/sglang_disagg/models.yaml /opt/mad/models.yaml
COPY scripts/common/rocm/rocm.py /opt/mad/rocm.py
RUN case "$MAD_SYSTEM_GPU_ARCHITECTURE" in gfx950) base="$BASE_IMAGE_GFX950" ;; *) base="$BASE_IMAGE_GFX942" ;; esac; \
    python3 -c 'import yaml' 2>/dev/null || pip install -q --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /opt/mad/rocm.py resolve --framework sglang \
      --matrix /opt/mad/compat/rocm.yaml --recipes /opt/mad/models.yaml --out /opt/mad \
      --rocm "$ROCM" --gfx "$MAD_SYSTEM_GPU_ARCHITECTURE" --model "$MODEL" --target "$TARGET" \
      --base "$base" \
      --set SGLANG_ROUTER="$SGLANG_ROUTER" --set PY_SPY="$PY_SPY" --set FLASK="$FLASK" \
      --set PYYAML="$PYYAML" --set MORI="$MORI"; \
    rm -rf /tmp/pyyaml

# ------------------------------------------------------------------------- disaggregated serving
FROM sglang AS sglang-di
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

# ---------------------------------------------------------------------------------- the image
FROM ${TARGET}
# The model's own checks (its image: block). /opt/mad/rocm.env stays in the image: what it was built
# with, and whether that was verified.
RUN cat /opt/mad/checks.sh; bash /opt/mad/checks.sh
WORKDIR /sgl-workspace
