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
###############################################################################
# One Dockerfile for every MAD stack (docs/stacks.md). It names no model, GPU or component: the card
# gives it the workload's own base image and a stack from compat/rocm.yaml, and the stack says what to
# install on that base -- wheels first, source builds at pinned commits otherwise, in order -- with
# its environment and the checks the finished image must pass.
#
#   docker build -f docker/mad_stack.ubuntu.amd.Dockerfile -t mad/vllm-kimi-k3:gfx942 \
#     --build-arg BASE_DOCKER=<the stack's base> \
#     --build-arg MAD_STACK=vllm-kimi-k3 --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
#
# Build from the MAD root (the context must hold compat/ and scripts/common/stack/).
# `python3 scripts/common/stack/stack.py docker <stack>` prints this command with the right base.
# What was installed, and how, stays readable in the image: /opt/mad/stack/*.sh and /opt/mad/stack.json.

# The GPU to build for. No default: a stack with one base builds for that base's GPU; a stack with a
# base per GPU (or the same base for several) needs it, because an image built for the wrong GPU
# fails at run time. madengine passes it.
ARG MAD_SYSTEM_GPU_ARCHITECTURE
# The workload's base. A card that runs on several GPUs with a different base on each sets the
# per-architecture one; the stack check (stack.py check) keeps these equal to the stack's `base`.
ARG BASE_DOCKER
ARG BASE_DOCKER_GFX942=${BASE_DOCKER}
ARG BASE_DOCKER_GFX950=${BASE_DOCKER}

FROM ${BASE_DOCKER_GFX942} AS base-gfx942
FROM ${BASE_DOCKER_GFX950} AS base-gfx950

# Resolve the stack into plain shell scripts, in a stage of its own so the image never carries the
# resolver's dependencies. It runs on the base's own python; PyYAML goes to a scratch directory only
# when the base lacks it.
FROM base-${MAD_SYSTEM_GPU_ARCHITECTURE:-gfx942} AS resolve
ARG MAD_SYSTEM_GPU_ARCHITECTURE
ARG MAD_STACK
ARG BASE_DOCKER
ARG BASE_DOCKER_GFX942
ARG BASE_DOCKER_GFX950
COPY compat/rocm.yaml /mad/compat/rocm.yaml
COPY scripts/common/stack/stack.py /mad/scripts/common/stack/stack.py
RUN set -e; \
    test -n "${MAD_STACK}" || { echo "MAD_STACK is required: --build-arg MAD_STACK=<a stack in compat/rocm.yaml>"; exit 1; }; \
    case "${MAD_SYSTEM_GPU_ARCHITECTURE}" in \
      gfx942) base="${BASE_DOCKER_GFX942}" ;; gfx950) base="${BASE_DOCKER_GFX950}" ;; *) base="${BASE_DOCKER}" ;; \
    esac; \
    python3 -c 'import yaml' 2>/dev/null || pip install --quiet --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /mad/scripts/common/stack/stack.py \
      resolve "${MAD_STACK}" --arch "${MAD_SYSTEM_GPU_ARCHITECTURE}" --base "${base}" --out /stack; \
    cp /mad/scripts/common/stack/stack.py /stack/stack.py

FROM base-${MAD_SYSTEM_GPU_ARCHITECTURE:-gfx942}
ARG MAD_STACK
LABEL org.amd.mad.stack="${MAD_STACK}"
SHELL ["/bin/bash", "-c"]
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# The install first, then the finish checks and the record in their own layers: a change to a check
# does not rebuild the components.
COPY --from=resolve /stack/env.sh /stack/setup.sh /stack/packages.sh /stack/install.sh /opt/mad/stack/
RUN bash /opt/mad/stack/setup.sh
RUN bash /opt/mad/stack/packages.sh
RUN bash /opt/mad/stack/install.sh
COPY --from=resolve /stack /opt/mad/stack
RUN bash /opt/mad/stack/finish.sh

# The stack's environment reaches every bash in the image: non-interactive (BASH_ENV: the launchers
# run `bash -c`) and interactive (/etc/bash.bashrc).
ENV BASH_ENV=/opt/mad/stack/env.sh
RUN echo '. /opt/mad/stack/env.sh' >> /etc/bash.bashrc && \
    python3 /opt/mad/stack/stack.py record /opt/mad/stack

ENTRYPOINT []
