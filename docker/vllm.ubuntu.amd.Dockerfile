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
# vLLM on one node, as MAD builds it. docs/images.md explains it all.
#
# Every command is below. What they install comes from compat/ (rocm.yaml, and one file per ROCm
# release): one entry per vLLM release (vllm-0.33, vllm-0.34, ...), its docker image and the wheels it
# is made of. The base picks the stack: a vLLM release image is its own stack, and each step skips
# what the base already has, so nothing installs; on a plain OS (with IMAGE naming the stack) the
# wheels install. A build argument overrides one component. From the MAD root:
#
#   docker build -f docker/vllm.ubuntu.amd.Dockerfile -t mad/vllm .                      # the default stack
#   ... --build-arg BASE_DOCKER=vllm/vllm-openai-rocm:v0.34.0                             # vLLM 0.34
#   ... --build-arg BASE_DOCKER=ubuntu:22.04 --build-arg IMAGE=vllm-0.34 \
#       --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942                                    # the same stack, from its wheels
#   ... --build-arg AITER=git+https://github.com/ROCm/aiter.git@<commit> \
#       --build-arg FLYDSL=flydsl==<the version it pins>                                  # another AITER, with its FlyDSL
#   ... --build-arg BASE_DOCKER=<a vLLM image rocm.yaml does not record>                 # as it ships, not verified

ARG BASE_DOCKER=vllm/vllm-openai-rocm:v0.33.0@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba

FROM ${BASE_DOCKER}
ARG BASE_DOCKER
# The ROCm release in compat/rocm.yaml: by default the one that records the base (or IMAGE).
ARG ROCM=
ARG MAD_SYSTEM_GPU_ARCHITECTURE=
ARG IMAGE=
# Overrides, one per component: a build key from compat/rocm.yaml, a pip requirement (a pinned wheel),
# a wheel URL, git+<repo>@<commit>, or "none" (keep the base's).
ARG ROCM_SDK= TORCH= TORCHVISION= TORCHAUDIO= TORCH_C_DLPACK_EXT= TRITON= FLASH_ATTN= AITER= FLYDSL= AMDSMI= TILELANG= MOONCAKE= VLLM=
# Settings for the build steps only (an ARG is in the steps' environment, not the image's).
# PIP_FIND_LINKS: the exact files of the stack (rocm.py writes the page); every pip install takes a
# wheel of the stack from there, so a wheel requiring another (torch Triton, vLLM a device wheel) gets
# its recorded file. What the stack does not track comes from PyPI.
ARG PIP_BREAK_SYSTEM_PACKAGES=1 PIP_CONSTRAINT=/etc/pip-constraints.txt PIP_FIND_LINKS=/opt/mad/wheels.html
ARG VLLM_TARGET_DEVICE=rocm MAX_JOBS=32
ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.12
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
USER root

# Python, when the base has none (a plain OS base: the stack then comes from the wheels below), as the
# vLLM release images install it, and the system packages the stack needs at run time there: a C compiler
# (torch's compiler builds Triton's kernel launchers; it brings libgomp) and libnuma. A base whose Python
# holds vLLM keeps its Python, whatever its version. PYTHON_VERSION: the one the image's wheels are built
# for (compat/rocm.yaml `python`; the build says so when it differs).
RUN if python3 -c 'import vllm' >/dev/null 2>&1; then echo "Python $(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])'): the base's, with vLLM"; exit 0; fi; \
    if command -v "python${PYTHON_VERSION}" >/dev/null 2>&1; then echo "Python ${PYTHON_VERSION}: the base's"; exit 0; fi; \
    apt-get update -y; \
    apt-get install -y software-properties-common curl git; \
    add-apt-repository -y ppa:deadsnakes/ppa; \
    apt-get update -y; \
    apt-get install -y "python${PYTHON_VERSION}" "python${PYTHON_VERSION}-dev" "python${PYTHON_VERSION}-venv" python-is-python3 \
      build-essential libnuma1; \
    update-alternatives --install /usr/bin/python3 python3 "/usr/bin/python${PYTHON_VERSION}" 1; \
    curl -sS https://bootstrap.pypa.io/get-pip.py | PIP_CONSTRAINT= PIP_FIND_LINKS= "python${PYTHON_VERSION}"

# Where the ROCm SDK wheels put ROCm, when the base sets none (a base with its own ROCm keeps its own;
# ROCM_HOME follows ROCM_PATH, as torch's does when a base sets only ROCM_PATH).
ENV ROCM_PATH=${ROCM_PATH:-/usr/local/lib/python${PYTHON_VERSION}/dist-packages/_rocm_sdk_devel}
ENV ROCM_HOME=${ROCM_HOME:-$ROCM_PATH} \
    LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/usr/local/lib/python${PYTHON_VERSION}/dist-packages/_rocm_sdk_devel/lib:/usr/local/lib/python${PYTHON_VERSION}/dist-packages/_rocm_sdk_core/lib}

# What to install: the release's defaults, the named image (IMAGE), then the
# build arguments above, as plain variables in /opt/mad/rocm.env (TORCH_FILES, TORCH_VERSION,
# AITER_REPO, ...), and every exact file of the stack on /opt/mad/wheels.html. The build prints them, and whether this combination is verified
# (compat/rocm.yaml `verified`). The selected wheels' versions also constrain every later install.
COPY compat/rocm.yaml compat/rocm-*.yaml /opt/mad/compat/
COPY scripts/common/rocm/rocm.py /opt/mad/rocm.py
RUN python3 -c 'import yaml' 2>/dev/null || PIP_CONSTRAINT= PIP_FIND_LINKS= pip install -q --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /opt/mad/rocm.py resolve --framework vllm \
      --matrix /opt/mad/compat/rocm.yaml --out /opt/mad \
      --rocm "$ROCM" --gfx "$MAD_SYSTEM_GPU_ARCHITECTURE" --image "$IMAGE" --base "$BASE_DOCKER" \
      --set ROCM_SDK="$ROCM_SDK" --set TORCH="$TORCH" --set TORCHVISION="$TORCHVISION" \
      --set TORCHAUDIO="$TORCHAUDIO" --set TORCH_C_DLPACK_EXT="$TORCH_C_DLPACK_EXT" --set TRITON="$TRITON" --set FLASH_ATTN="$FLASH_ATTN" \
      --set AITER="$AITER" --set FLYDSL="$FLYDSL" --set AMDSMI="$AMDSMI" --set TILELANG="$TILELANG" --set MOONCAKE="$MOONCAKE" \
      --set VLLM="$VLLM"; \
    rm -rf /tmp/pyyaml; \
    cp /opt/mad/pip-constraints.txt /etc/pip-constraints.txt

# Each wheel of the stack: its exact files (compat/rocm.yaml; a device wheel for each GPU the image supports),
# unless the base has this version. A build argument replaces it: a wheel URL, or a pip requirement.

# The ROCm SDK (TheRock: rocm and its parts).
RUN . /opt/mad/rocm.env; \
    if [ -n "${ROCM_SDK_REQUIREMENT:-}" ]; then pip install "$ROCM_SDK_REQUIREMENT"; \
    elif [ -z "${ROCM_SDK_FILES:-}" ]; then echo "ROCm SDK: the base's"; exit 0; \
    elif [ "$(pip show rocm 2>/dev/null | sed -n 's/^Version: //p')" = "$ROCM_SDK_VERSION" ]; then echo "ROCm SDK ${ROCM_SDK_VERSION}: the base's"; exit 0; \
    else pip install $ROCM_SDK_FILES; fi; \
    rocm-sdk init

# torch, with its device wheels.
RUN . /opt/mad/rocm.env; \
    if [ -n "${TORCH_URL:-}" ]; then pip install "$TORCH_URL"; \
    elif [ -n "${TORCH_FILES:-}" ]; then \
      if [ "$(pip show torch 2>/dev/null | sed -n 's/^Version: //p')" = "$TORCH_VERSION" ]; then echo "torch ${TORCH_VERSION}: the base's"; \
      else pip install $TORCH_FILES; fi; \
    elif [ -n "${TORCH_REQUIREMENT:-}" ]; then pip install "$TORCH_REQUIREMENT"; \
    else echo "torch: the base's"; fi

# torchvision (with its device wheels) and torchaudio.
RUN . /opt/mad/rocm.env; \
    if [ -n "${TORCHVISION_URL:-}" ]; then pip install "$TORCHVISION_URL"; \
    elif [ -n "${TORCHVISION_FILES:-}" ]; then \
      if [ "$(pip show torchvision 2>/dev/null | sed -n 's/^Version: //p')" = "$TORCHVISION_VERSION" ]; then echo "torchvision ${TORCHVISION_VERSION}: the base's"; \
      else pip install $TORCHVISION_FILES; fi; \
    elif [ -n "${TORCHVISION_REQUIREMENT:-}" ]; then pip install "$TORCHVISION_REQUIREMENT"; \
    else echo "torchvision: the base's"; fi; \
    if [ -n "${TORCHAUDIO_URL:-}" ]; then pip install "$TORCHAUDIO_URL"; \
    elif [ -n "${TORCHAUDIO_FILES:-}" ]; then \
      if [ "$(pip show torchaudio 2>/dev/null | sed -n 's/^Version: //p')" = "$TORCHAUDIO_VERSION" ]; then echo "torchaudio ${TORCHAUDIO_VERSION}: the base's"; \
      else pip install $TORCHAUDIO_FILES; fi; \
    elif [ -n "${TORCHAUDIO_REQUIREMENT:-}" ]; then pip install "$TORCHAUDIO_REQUIREMENT"; \
    else echo "torchaudio: the base's"; fi

# torch's C DLPack extension, built for this torch.
RUN . /opt/mad/rocm.env; \
    if [ -n "${TORCH_C_DLPACK_EXT_URL:-}" ]; then pip install "$TORCH_C_DLPACK_EXT_URL"; \
    elif [ -n "${TORCH_C_DLPACK_EXT_FILES:-}" ]; then \
      if [ "$(pip show torch-c-dlpack-ext 2>/dev/null | sed -n 's/^Version: //p')" = "$TORCH_C_DLPACK_EXT_VERSION" ]; then echo "torch-c-dlpack-ext ${TORCH_C_DLPACK_EXT_VERSION}: the base's"; \
      else pip install $TORCH_C_DLPACK_EXT_FILES; fi; \
    elif [ -n "${TORCH_C_DLPACK_EXT_REQUIREMENT:-}" ]; then pip install "$TORCH_C_DLPACK_EXT_REQUIREMENT"; \
    else echo "torch-c-dlpack-ext: the base's"; fi

# Triton, the build torch, vLLM and AITER are made for.
RUN . /opt/mad/rocm.env; \
    if [ -n "${TRITON_URL:-}" ]; then pip install "$TRITON_URL"; \
    elif [ -n "${TRITON_FILES:-}" ]; then \
      if [ "$(pip show triton 2>/dev/null | sed -n 's/^Version: //p')" = "$TRITON_VERSION" ]; then echo "Triton ${TRITON_VERSION}: the base's"; \
      else pip install $TRITON_FILES; fi; \
    elif [ -n "${TRITON_REQUIREMENT:-}" ]; then pip install "$TRITON_REQUIREMENT"; \
    else echo "Triton: the base's"; fi

# FlashAttention.
RUN . /opt/mad/rocm.env; \
    if [ -n "${FLASH_ATTN_URL:-}" ]; then pip install "$FLASH_ATTN_URL"; \
    elif [ -n "${FLASH_ATTN_FILES:-}" ]; then \
      if [ "$(pip show "$FLASH_ATTN_PACKAGE" 2>/dev/null | sed -n 's/^Version: //p')" = "$FLASH_ATTN_VERSION" ]; then echo "FlashAttention ${FLASH_ATTN_VERSION}: the base's"; \
      else pip install $FLASH_ATTN_FILES; fi; \
    elif [ -n "${FLASH_ATTN_REQUIREMENT:-}" ]; then pip install "$FLASH_ATTN_REQUIREMENT"; \
    else echo "FlashAttention: the base's"; fi

# Build tools, when something is built from source.
RUN if ! grep -q '_COMMIT=' /opt/mad/rocm.env; then echo "nothing built from source: no build tools"; exit 0; fi; \
    sed -i 's|http://|https://|g' /etc/apt/sources.list /etc/apt/sources.list.d/*.list \
      /etc/apt/sources.list.d/*.sources 2>/dev/null || true; \
    pip install meson==0.64.0 'pybind11[global]' tqdm prettytable; \
    apt-get update -y; \
    apt-get install -y --no-install-recommends ca-certificates curl git jq wget libatomic1 libgomp1 \
      build-essential cmake ninja-build ccache libssl-dev pkg-config

# AITER: its exact file (unless the base has this version), or a commit built for this GPU. A commit build keeps
# the stack's Triton (AITER's setup would remove it for its own, which --no-deps never installs).
RUN . /opt/mad/rocm.env; \
    if [ -n "${AITER_URL:-}" ]; then \
      pip uninstall -y amd_aiter amd-aiter aiter 2>/dev/null || true; \
      pip install --no-deps "$AITER_URL"; \
    elif [ -n "${AITER_FILES:-}" ]; then \
      if [ "$(pip show "$AITER_PACKAGE" 2>/dev/null | sed -n 's/^Version: //p')" = "$AITER_VERSION" ]; then echo "AITER ${AITER_VERSION}: the base's"; exit 0; fi; \
      pip install $AITER_FILES; \
    elif [ -n "${AITER_REQUIREMENT:-}" ]; then \
      pip install "$AITER_REQUIREMENT"; \
    elif [ -n "${AITER_COMMIT:-}" ]; then \
      git clone "$AITER_REPO" /tmp/aiter && cd /tmp/aiter; \
      git checkout --detach "$AITER_COMMIT" || { git fetch -q origin "$AITER_COMMIT" && git checkout --detach FETCH_HEAD; }; \
      git submodule update --init --recursive; \
      pip uninstall -y amd_aiter amd-aiter aiter 2>/dev/null || true; \
      AITER_USE_SYSTEM_TRITON=1 PYTORCH_ROCM_ARCH="$MAD_SYSTEM_GPU_ARCHITECTURE" GPU_ARCHS="$MAD_SYSTEM_GPU_ARCHITECTURE" \
        pip install --no-build-isolation --no-deps -v .; \
      cd / && rm -rf /tmp/aiter; \
    else echo "AITER: the base's"; exit 0; fi; \
    rm -rf /opt/vllm_cache/aiter_jit /root/.aiter

# FlyDSL, the version AITER pins (after AITER), unless the base has this version. Then AITER's pin is
# checked: another AITER (FLYDSL= not moved with it) stops here, not when vLLM starts.
RUN . /opt/mad/rocm.env; \
    if [ -n "${FLYDSL_URL:-}" ]; then pip install --no-deps --force-reinstall "$FLYDSL_URL"; \
    elif [ -n "${FLYDSL_FILES:-}" ]; then \
      if [ "$(pip show flydsl 2>/dev/null | sed -n 's/^Version: //p')" = "$FLYDSL_VERSION" ]; then echo "FlyDSL ${FLYDSL_VERSION}: the base's"; \
      else pip install --no-deps --force-reinstall $FLYDSL_FILES; fi; \
    elif [ -n "${FLYDSL_REQUIREMENT:-}" ]; then pip install --no-deps --force-reinstall "$FLYDSL_REQUIREMENT"; \
    else echo "FlyDSL: the base's"; fi; \
    bad=$(pip check 2>/dev/null | grep -i 'requirement flydsl' || true); \
    if [ -n "$bad" ]; then echo "$bad" >&2; echo "pass --build-arg FLYDSL=flydsl==<the version AITER needs>" >&2; exit 1; fi

# amdsmi, the build vLLM pins (ROCm's SMI library, built for the stack's ROCm).
RUN . /opt/mad/rocm.env; \
    if [ -n "${AMDSMI_URL:-}" ]; then pip install "$AMDSMI_URL"; \
    elif [ -n "${AMDSMI_FILES:-}" ]; then \
      if [ "$(pip show amdsmi 2>/dev/null | sed -n 's/^Version: //p')" = "$AMDSMI_VERSION" ]; then echo "amdsmi ${AMDSMI_VERSION}: the base's"; \
      else pip install $AMDSMI_FILES; fi; \
    elif [ -n "${AMDSMI_REQUIREMENT:-}" ]; then pip install "$AMDSMI_REQUIREMENT"; \
    else echo "amdsmi: the base's"; fi

# TileLang, the version vLLM pins.
RUN . /opt/mad/rocm.env; \
    if [ -n "${TILELANG_URL:-}" ]; then pip install "$TILELANG_URL"; \
    elif [ -n "${TILELANG_FILES:-}" ]; then \
      if [ "$(pip show tilelang 2>/dev/null | sed -n 's/^Version: //p')" = "$TILELANG_VERSION" ]; then echo "TileLang ${TILELANG_VERSION}: the base's"; \
      else pip install $TILELANG_FILES; fi; \
    elif [ -n "${TILELANG_REQUIREMENT:-}" ]; then pip install "$TILELANG_REQUIREMENT"; \
    else echo "TileLang: the base's"; fi

# Mooncake's transfer engine, the ROCm build vLLM requires.
RUN . /opt/mad/rocm.env; \
    if [ -n "${MOONCAKE_URL:-}" ]; then pip install "$MOONCAKE_URL"; \
    elif [ -n "${MOONCAKE_FILES:-}" ]; then \
      if [ "$(pip show mooncake-transfer-engine-rocm 2>/dev/null | sed -n 's/^Version: //p')" = "$MOONCAKE_VERSION" ]; then echo "Mooncake ${MOONCAKE_VERSION}: the base's"; \
      else pip install $MOONCAKE_FILES; fi; \
    elif [ -n "${MOONCAKE_REQUIREMENT:-}" ]; then pip install "$MOONCAKE_REQUIREMENT"; \
    else echo "Mooncake: the base's"; fi

# vLLM: its exact file (unless the base has this version), or a commit built from source for this GPU.
RUN . /opt/mad/rocm.env; \
    if [ -n "${VLLM_URL:-}" ]; then \
      pip uninstall -y vllm 2>/dev/null || true; \
      pip install --no-deps "$VLLM_URL"; \
    elif [ -n "${VLLM_FILES:-}" ]; then \
      if [ "$(pip show vllm 2>/dev/null | sed -n 's/^Version: //p')" = "$VLLM_VERSION" ]; then echo "vLLM ${VLLM_VERSION}: the base's"; exit 0; fi; \
      pip install $VLLM_FILES; \
    elif [ -n "${VLLM_REQUIREMENT:-}" ]; then \
      pip install "$VLLM_REQUIREMENT"; \
    elif [ -n "${VLLM_COMMIT:-}" ]; then \
      git clone "$VLLM_REPO" /tmp/vllm && cd /tmp/vllm; \
      git checkout --detach "$VLLM_COMMIT" || { git fetch -q origin "$VLLM_COMMIT" && git checkout --detach FETCH_HEAD; }; \
      pip uninstall -y vllm 2>/dev/null || true; \
      PYTORCH_ROCM_ARCH="$MAD_SYSTEM_GPU_ARCHITECTURE" pip install --no-deps --no-build-isolation -v .; \
      cd / && rm -rf /tmp/vllm; \
    else echo "vLLM: the base's"; fi

# The image's checks (compat/rocm.yaml `checks`), and whether it holds what was verified (the verdict
# also goes into /opt/mad/rocm.env, which stays in the image: what it was built with).
RUN cat /opt/mad/checks.sh; bash /opt/mad/checks.sh; pip3 list; \
    python3 /opt/mad/rocm.py verify --out /opt/mad
ENV WORKSPACE_DIR=/workspace
RUN mkdir -p $WORKSPACE_DIR
WORKDIR $WORKSPACE_DIR
ENTRYPOINT [""]
