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
# vLLM, as MAD builds it: single node (target vllm) and disaggregated serving (target vllm-di: the
# single-node image plus the router and the KV transport stack). docs/images.md explains it all.
#
# What goes in comes from compat/rocm.yaml (the release's defaults for vLLM) and, for a model whose
# recipe needs other builds, its `image:` block in scripts/vllm_dissag/models.yaml. Any component can
# be overridden here with a build argument. From the MAD root:
#
#   docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm-di:gfx942 \
#     --build-arg TARGET=vllm-di --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
#   ... --build-arg MODEL=Kimi-K3                      # that model's image
#   ... --build-arg AITER=git+https://github.com/ROCm/aiter.git@<commit>   # one component, by hand
#
# A model whose recipe names another base (GLM-5.1) also needs --build-arg BASE_IMAGE=<that base>.

ARG BASE_IMAGE=rocm/vllm-dev:ci_base-0fcd9b99cc9d63202da4c858d8ebc6582c9e2491@sha256:c08a4e70734b41c8f5a876af07d8b3f705cecd262d21e5f6483ad48ca554d298
ARG TARGET=vllm

# ---------------------------------------------------------------------------------- single node
FROM ${BASE_IMAGE} AS vllm
ARG BASE_IMAGE
ARG TARGET
ARG ROCM=7.2
ARG MAD_SYSTEM_GPU_ARCHITECTURE
ARG MODEL=
# Developer overrides, one per component: a build key from compat/rocm.yaml, a wheel URL,
# git+<repo>@<commit>, a pip requirement, or "none".
ARG MORI= AITER= FLYDSL= VLLM= ROUTER= UCX= GOOGLETEST= RIXL= ROCSHMEM= DEEPEP=
SHELL ["/bin/bash", "-c"]

ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_CONSTRAINT=/etc/pip-constraints.txt \
    VLLM_TARGET_DEVICE=rocm \
    PYTORCH_ROCM_ARCH=${MAD_SYSTEM_GPU_ARCHITECTURE} \
    MORI_GPU_ARCHS=${MAD_SYSTEM_GPU_ARCHITECTURE} \
    BUILD_UMBP=OFF \
    BUILD_UMBP_SPDK=OFF \
    MAX_JOBS=32 \
    AITER_JIT_DIR=/opt/vllm_cache/aiter_jit \
    VLLM_CACHE_ROOT=/opt/vllm_cache/vllm \
    TRITON_CACHE_DIR=/opt/vllm_cache/triton \
    COMGR_CACHE_DIR=/opt/vllm_cache/comgr
WORKDIR /app

# Which build of each component: the release's defaults, the model's recipe, then the build arguments
# above. Prints the selection, and whether a run has verified it (compat/rocm.yaml `verified`).
COPY compat/rocm.yaml /mad/compat/rocm.yaml
COPY scripts/vllm_dissag/models.yaml /mad/recipes.yaml
COPY scripts/common/image/image.py /opt/mad/image.py
RUN set -e; python3 -c 'import yaml' 2>/dev/null || pip install -q --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /opt/mad/image.py select --framework vllm \
      --matrix /mad/compat/rocm.yaml --recipes /mad/recipes.yaml --out /opt/mad/image \
      --rocm "${ROCM}" --gfx "${MAD_SYSTEM_GPU_ARCHITECTURE}" --model "${MODEL}" --target "${TARGET}" \
      --base "${BASE_IMAGE}" \
      --named mori,amd-aiter,flydsl,vllm,vllm-router,ucx,googletest,rixl,rocshmem,deepep \
      --set mori="${MORI}" --set amd-aiter="${AITER}" --set flydsl="${FLYDSL}" --set vllm="${VLLM}" \
      --set vllm-router="${ROUTER}" --set ucx="${UCX}" --set googletest="${GOOGLETEST}" \
      --set rixl="${RIXL}" --set rocshmem="${ROCSHMEM}" --set deepep="${DEEPEP}"; \
    rm -rf /tmp/pyyaml

# Build tools and the system packages the selected builds need.
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list 2>/dev/null || true; \
    sed -i 's|http://|https://|g' /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources 2>/dev/null || true; \
    cp /opt/mad/image/pip-constraints.txt /etc/pip-constraints.txt; \
    pip install meson==0.64.0 'pybind11[global]' tqdm prettytable
RUN apt-get update -y && apt-get install -y --no-install-recommends \
      ca-certificates curl git jq wget libatomic1 libgomp1 \
      build-essential cmake ninja-build ccache libssl-dev pkg-config \
      $(cat /opt/mad/image/packages.txt)

# The components, in build order (each from compat/rocm.yaml: a wheel, or a commit and its steps).
RUN bash /opt/mad/image/install mori
RUN bash /opt/mad/image/install amd-aiter
RUN bash /opt/mad/image/install flydsl
RUN bash /opt/mad/image/install vllm
# Any other build the selection holds (a model's own, e.g. fixes baked into vLLM), in its order.
RUN bash /opt/mad/image/install --extras

# ------------------------------------------------------------------------- disaggregated serving
FROM vllm AS vllm-di
ENV LD_LIBRARY_PATH=/usr/local/ucx/lib:/usr/local/lib:/usr/local/RIXL/install/lib:${LD_LIBRARY_PATH} \
    PATH=/usr/local/ucx/bin:${PATH}
RUN bash /opt/mad/image/install vllm-router
RUN bash /opt/mad/image/install ucx
RUN bash /opt/mad/image/install googletest
RUN bash /opt/mad/image/install rixl
RUN bash /opt/mad/image/install rocshmem
RUN bash /opt/mad/image/install deepep

# ---------------------------------------------------------------------------------- the image
FROM ${TARGET}
ARG TARGET
# Checks the image must pass. No `import aiter` or `import vllm` here: they probe the GPU, and a build
# host may have none; MoRI imports, the others are read from their installed metadata.
RUN bash /opt/mad/image/checks && \
    python3 -c 'import importlib.metadata as m, mori, mori.io, mori.ops; print("vllm", m.version("vllm"), "amd-aiter", m.version("amd-aiter"))' && \
    rm -rf /root/.mori /tmp/mori_jit_* && mkdir -p /root/.mori
# What the image holds: /opt/mad/image.json (the selection, the versions installed, its features).
RUN python3 /opt/mad/image.py record /opt/mad/image
ENTRYPOINT []
