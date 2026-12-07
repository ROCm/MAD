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
# What goes in comes from compat/rocm.yaml (the release's defaults for SGLang) and, for a model whose
# recipe needs other builds, its `image:` block in scripts/sglang_disagg/models.yaml. Any component
# can be overridden here with a build argument. From the MAD root:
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
# Developer overrides, one per component: a build key from compat/rocm.yaml, a wheel URL,
# git+<repo>@<commit>, a pip requirement, or "none".
ARG SGLANG_ROUTER= PY_SPY= FLASK= PYYAML= MORI=
SHELL ["/bin/bash", "-c"]
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONPATH=$PYTHONPATH:/sgl-workspace/mori:/sgl-workspace/aiter:

# Which build of each component: the release's defaults, the model's recipe, then the build arguments
# above. Prints the selection, and whether a run has verified it (compat/rocm.yaml `verified`).
COPY compat/rocm.yaml /mad/compat/rocm.yaml
COPY scripts/sglang_disagg/models.yaml /mad/recipes.yaml
COPY scripts/common/image/image.py /opt/mad/image.py
RUN set -e; case "${MAD_SYSTEM_GPU_ARCHITECTURE}" in \
      gfx950) base="${BASE_IMAGE_GFX950}" ;; *) base="${BASE_IMAGE_GFX942}" ;; esac; \
    python3 -c 'import yaml' 2>/dev/null || pip install -q --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /opt/mad/image.py select --framework sglang \
      --matrix /mad/compat/rocm.yaml --recipes /mad/recipes.yaml --out /opt/mad/image \
      --rocm "${ROCM}" --gfx "${MAD_SYSTEM_GPU_ARCHITECTURE}" --model "${MODEL}" --target "${TARGET}" \
      --base "${base}" \
      --named sglang-router,py-spy,flask,pyyaml,mori \
      --set sglang-router="${SGLANG_ROUTER}" --set py-spy="${PY_SPY}" --set flask="${FLASK}" \
      --set pyyaml="${PYYAML}" --set mori="${MORI}"; \
    rm -rf /tmp/pyyaml

# ------------------------------------------------------------------------- disaggregated serving
FROM sglang AS sglang-di
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list
RUN apt-get update -y && apt-get install -y --no-install-recommends \
      ca-certificates curl git jq wget libatomic1 libgomp1 \
      ibverbs-utils libibverbs-dev openmpi-bin libopenmpi-dev libpci-dev libdw1 locales \
      libgrpc-dev libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc cmake \
      $(cat /opt/mad/image/packages.txt)
# The components, in build order. MoRI is built on gfx942 only; gfx950's base ships the MoRI it needs.
RUN bash /opt/mad/image/install sglang-router
RUN bash /opt/mad/image/install py-spy
RUN bash /opt/mad/image/install flask
RUN bash /opt/mad/image/install pyyaml
RUN bash /opt/mad/image/install mori
RUN bash /opt/mad/image/install --extras
RUN python3 -c 'import importlib.metadata as m, sglang, mori; print("sglang", m.version("sglang"))'

# ---------------------------------------------------------------------------------- the image
FROM ${TARGET}
RUN bash /opt/mad/image/checks
# What the image holds: /opt/mad/image.json (the selection, the versions installed, its features).
RUN python3 /opt/mad/image.py record /opt/mad/image
WORKDIR /sgl-workspace
