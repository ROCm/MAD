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
# vLLM for disaggregated serving (prefill and decode on separate nodes), as MAD builds it: the stack
# a named image of compat/ (compat/rocm-<rocm>.yaml frameworks.vllm_disagg.images) lists, the router,
# and the KV transport stack. Single-node vLLM is docker/vllm.ubuntu.amd.Dockerfile. docs/images.md
# explains it all.
#
# Every command is below; what they install comes from compat/rocm.yaml, and build arguments win. A
# model's recipe (scripts/vllm_dissag/models.yaml `image:`) names its image, and its card passes it.
# From the MAD root:
#
#   docker build -f docker/vllm_disagg.ubuntu.amd.Dockerfile -t mad/vllm-disagg:wide-ep \
#     --build-arg IMAGE=wide-ep --build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 .
#   ... --build-arg AITER=git+https://github.com/ROCm/aiter.git@<commit>   # one component, by hand
#
# A source build is for one GPU (MAD_SYSTEM_GPU_ARCHITECTURE); an image with its own base (glm-5.1)
# also needs BASE_DOCKER.

ARG BASE_DOCKER=rocm/vllm-dev:ci_base-0fcd9b99cc9d63202da4c858d8ebc6582c9e2491@sha256:c08a4e70734b41c8f5a876af07d8b3f705cecd262d21e5f6483ad48ca554d298
FROM ${BASE_DOCKER}
ARG BASE_DOCKER
ARG ROCM=
ARG MAD_SYSTEM_GPU_ARCHITECTURE=
ARG IMAGE=
# Overrides, one per component: a build key from compat/rocm.yaml, git+<repo>@<commit>, a wheel URL,
# a pip requirement, or "none" (keep the base's).
ARG MORI= AITER= FLYDSL= LMCACHE= CUPY= VLLM= VLLM_FIXES= ROUTER= UCX= NIXL= GOOGLETEST= RIXL= ROCSHMEM= DEEPEP=
# Settings for the build steps only (an ARG is in the steps' environment, not the image's).
# PIP_FIND_LINKS: the exact files of the image (rocm.py writes the page); a wheel requiring another of
# them gets its recorded file.
ARG PIP_BREAK_SYSTEM_PACKAGES=1 PIP_CONSTRAINT=/etc/pip-constraints.txt PIP_FIND_LINKS=/opt/mad/wheels.html \
    VLLM_TARGET_DEVICE=rocm MAX_JOBS=32
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
USER root

# What to install: the release's defaults, the named image (IMAGE), then the build arguments above,
# as plain variables in /opt/mad/rocm.env (VLLM_URL, AITER_REPO, AITER_COMMIT, ...). The build prints
# them, and whether a run has verified this combination (compat/rocm.yaml `verified`).
COPY compat/rocm.yaml compat/rocm-*.yaml /opt/mad/compat/
COPY scripts/common/rocm/rocm.py /opt/mad/rocm.py
RUN python3 -c 'import yaml' 2>/dev/null || PIP_CONSTRAINT= PIP_FIND_LINKS= pip install -q --no-cache-dir --target /tmp/pyyaml pyyaml; \
    PYTHONPATH=/tmp/pyyaml python3 /opt/mad/rocm.py resolve --framework vllm_disagg \
      --matrix /opt/mad/compat/rocm.yaml --out /opt/mad \
      --rocm "$ROCM" --gfx "$MAD_SYSTEM_GPU_ARCHITECTURE" --image "$IMAGE" --base "$BASE_DOCKER" \
      --set MORI="$MORI" --set AITER="$AITER" --set FLYDSL="$FLYDSL" --set LMCACHE="$LMCACHE" --set CUPY="$CUPY" \
      --set VLLM="$VLLM" --set VLLM_FIXES="$VLLM_FIXES" --set ROUTER="$ROUTER" --set UCX="$UCX" --set NIXL="$NIXL" \
      --set GOOGLETEST="$GOOGLETEST" --set RIXL="$RIXL" \
      --set ROCSHMEM="$ROCSHMEM" --set DEEPEP="$DEEPEP"; \
    rm -rf /tmp/pyyaml; \
    cp /opt/mad/pip-constraints.txt /etc/pip-constraints.txt

# Build tools, when something is built from source.
RUN if ! grep -q '_COMMIT=' /opt/mad/rocm.env; then echo "nothing built from source: no build tools"; exit 0; fi; \
    sed -i 's|http://|https://|g' /etc/apt/sources.list /etc/apt/sources.list.d/*.list \
      /etc/apt/sources.list.d/*.sources 2>/dev/null || true; \
    pip install meson==0.64.0 'pybind11[global]' tqdm prettytable; \
    apt-get update -y; \
    apt-get install -y --no-install-recommends ca-certificates curl git jq wget libatomic1 libgomp1 \
      build-essential cmake ninja-build ccache libssl-dev pkg-config

# MoRI: its wheel, or a commit built for this GPU (UMBP off: it needs gRPC, unrelated to EP).
RUN . /opt/mad/rocm.env; \
    if [ -n "${MORI_FILES:-}" ]; then \
      if [ "$(pip show amd-mori 2>/dev/null | sed -n 's/^Version: //p')" = "${MORI_VERSION}" ]; then echo "MoRI ${MORI_VERSION}: the base's"; \
      else pip install --no-deps $MORI_FILES; fi; exit 0; fi; \
    if [ -z "${MORI_COMMIT:-}" ]; then echo "MoRI: the base's"; exit 0; fi; \
    git clone "$MORI_REPO" /tmp/mori && cd /tmp/mori; \
    git checkout --detach "$MORI_COMMIT" || { git fetch -q origin "$MORI_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    git submodule update --init --recursive; \
    pip uninstall -y amd_mori amd-mori amd-mori-nightly mori 2>/dev/null || true; \
    PYTORCH_ROCM_ARCH="$MAD_SYSTEM_GPU_ARCHITECTURE" MORI_GPU_ARCHS="$MAD_SYSTEM_GPU_ARCHITECTURE" BUILD_UMBP=OFF BUILD_UMBP_SPDK=OFF pip install .; \
    cd / && rm -rf /tmp/mori

# AITER: its wheel, a release wheel, or a commit built for this GPU.
RUN . /opt/mad/rocm.env; \
    if [ -n "${AITER_FILES:-}" ]; then \
      if [ "$(pip show amd-aiter 2>/dev/null | sed -n 's/^Version: //p')" = "${AITER_VERSION}" ]; then echo "AITER ${AITER_VERSION}: the base's"; exit 0; fi; \
      pip uninstall -y amd_aiter amd-aiter aiter 2>/dev/null || true; \
      pip install --no-deps $AITER_FILES; \
    elif [ -n "${AITER_URL:-}" ]; then \
      pip uninstall -y amd_aiter amd-aiter aiter 2>/dev/null || true; \
      pip install --no-deps "$AITER_URL"; \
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

# FlyDSL, the version AITER expects (after AITER), unless the base has this version.
RUN . /opt/mad/rocm.env; \
    if [ -n "${FLYDSL_FILES:-}" ]; then \
      if [ "$(pip show flydsl 2>/dev/null | sed -n 's/^Version: //p')" = "${FLYDSL_VERSION}" ]; then echo "FlyDSL ${FLYDSL_VERSION}: the base's"; \
      else pip install --no-deps --force-reinstall $FLYDSL_FILES; fi; exit 0; fi; \
    if [ -z "${FLYDSL_URL:-}${FLYDSL_REQUIREMENT:-}" ]; then echo "FlyDSL: the base's"; exit 0; fi; \
    pip install --no-deps --force-reinstall "${FLYDSL_URL:-$FLYDSL_REQUIREMENT}"

# LMCache and cupy (its GPU arrays), the KV cache offload: their wheels, unless the base has them.
RUN . /opt/mad/rocm.env; \
    if [ -z "${LMCACHE_FILES:-}" ]; then echo "LMCache: the base's"; \
    elif [ "$(pip show lmcache 2>/dev/null | sed -n 's/^Version: //p')" = "${LMCACHE_VERSION}" ]; then echo "LMCache ${LMCACHE_VERSION}: the base's"; \
    else pip install --no-deps $LMCACHE_FILES; fi; \
    if [ -z "${CUPY_FILES:-}" ]; then echo "cupy: the base's"; \
    elif [ "$(pip show cupy-rocm-7-0 2>/dev/null | sed -n 's/^Version: //p')" = "${CUPY_VERSION}" ]; then echo "cupy ${CUPY_VERSION}: the base's"; \
    else pip install --no-deps $CUPY_FILES; fi

# vLLM: a wheel, or a commit built from source for this GPU.
RUN . /opt/mad/rocm.env; \
    if [ -n "${VLLM_URL:-}" ]; then \
      pip uninstall -y vllm 2>/dev/null || true; \
      pip install --no-deps "$VLLM_URL"; \
    elif [ -n "${VLLM_COMMIT:-}" ]; then \
      git clone "$VLLM_REPO" /tmp/vllm && cd /tmp/vllm; \
      git checkout --detach "$VLLM_COMMIT" || { git fetch -q origin "$VLLM_COMMIT" && git checkout --detach FETCH_HEAD; }; \
      pip uninstall -y vllm 2>/dev/null || true; \
      PYTORCH_ROCM_ARCH="$MAD_SYSTEM_GPU_ARCHITECTURE" pip install --no-deps --no-build-isolation -v .; \
      cd / && rm -rf /tmp/vllm; \
    else echo "vLLM: the base's"; fi

# Fixes not in a vLLM release yet, baked into the installed vLLM: a directory of a repository (at a
# commit) whose bake.sh applies them. Selected by a model whose base vLLM needs them.
RUN . /opt/mad/rocm.env; \
    if [ -z "${VLLM_FIXES_COMMIT:-}" ]; then echo "vLLM fixes: none"; exit 0; fi; \
    git clone --no-checkout --filter=blob:none "$VLLM_FIXES_REPO" /tmp/vllm-fixes && cd /tmp/vllm-fixes; \
    git sparse-checkout set --cone "$VLLM_FIXES_PATH"; \
    git checkout --detach "$VLLM_FIXES_COMMIT" || { git fetch -q origin "$VLLM_FIXES_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    test -f "$VLLM_FIXES_PATH/bake.sh"; \
    rm -rf "$VLLM_FIXES_DEST" && mkdir -p "$VLLM_FIXES_DEST" && cp -a "$VLLM_FIXES_PATH/." "$VLLM_FIXES_DEST/"; \
    cd / && rm -rf /tmp/vllm-fixes; \
    bash "$VLLM_FIXES_DEST/bake.sh"

# WORKSPACE_DIR, as the single-node image sets it (the launcher works in /app, below).
ENV WORKSPACE_DIR=/workspace
RUN mkdir -p $WORKSPACE_DIR

# The disaggregated-serving images' environment, as they were validated: build settings, the GPU,
# the caches, and the transports' paths.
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
    COMGR_CACHE_DIR=/opt/vllm_cache/comgr \
    LD_LIBRARY_PATH=/usr/local/ucx/lib:/usr/local/lib:/usr/local/RIXL/install/lib:${LD_LIBRARY_PATH} \
    PATH=/usr/local/ucx/bin:${PATH}
WORKDIR /app

# vllm-router, with the MoRI-IO options the launcher uses, built with the Rust toolchain its build
# names (cargo needs more open files than the default 1024).
RUN . /opt/mad/rocm.env; \
    if [ -n "${ROUTER_FILES:-}" ]; then \
      if [ "$(pip show vllm-router 2>/dev/null | sed -n 's/^Version: //p')" = "${ROUTER_VERSION}" ]; then echo "vllm-router ${ROUTER_VERSION}: the base's"; \
      else pip install --no-deps $ROUTER_FILES; fi; \
      vllm-router --help 2>&1 | grep -q moriio; exit 0; fi; \
    if [ -z "${ROUTER_COMMIT:-}" ]; then echo "vllm-router: none"; exit 0; fi; \
    rust="${ROUTER_RUST_TOOLCHAIN:-stable}"; \
    command -v rustup >/dev/null 2>&1 || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --default-toolchain "$rust"; \
    export PATH=/root/.cargo/bin:$PATH; \
    rustup toolchain install "$rust"; \
    ulimit -n 1048576 || ulimit -n 65536 || true; \
    git clone "$ROUTER_REPO" /tmp/vllm-router && cd /tmp/vllm-router; \
    git checkout --detach "$ROUTER_COMMIT" || { git fetch -q origin "$ROUTER_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    cargo +"$rust" build --release; \
    install -m 755 target/release/vllm-router /usr/local/bin/vllm-router; \
    cd / && rm -rf /tmp/vllm-router; \
    vllm-router --help 2>&1 | grep -q moriio

# UCX (for RIXL), and the RDMA packages it builds against (with their recommended packages, as the
# validated images have them: iproute2 among them).
RUN . /opt/mad/rocm.env; \
    if [ -z "${UCX_COMMIT:-}" ]; then echo "UCX: none"; exit 0; fi; \
    apt-get update -y; \
    apt-get install -y autoconf automake libtool autogen m4 gcc make \
      librdmacm-dev rdmacm-utils infiniband-diags ibverbs-utils perftest ethtool libibverbs-dev rdma-core \
      strace libgflags-dev libaio-dev liburing-dev libcpprest-dev libgrpc-dev libgrpc++-dev \
      libprotobuf-dev protobuf-compiler-grpc; \
    git clone "$UCX_REPO" /tmp/ucx && cd /tmp/ucx; \
    git checkout --detach "$UCX_COMMIT" || { git fetch -q origin "$UCX_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    ./autogen.sh; \
    mkdir -p build && cd build; \
    ../configure --prefix=/usr/local/ucx/ --with-rocm=/opt/rocm --disable-go --disable-java \
      --disable-assertions --enable-mt; \
    make -j && make install; \
    cd / && rm -rf /tmp/ucx; \
    test -x /usr/local/ucx/bin/ucx_info

# NIXL, built as vLLM's image builds it (on the UCX its build names), unless the base has this version.
RUN . /opt/mad/rocm.env; \
    if [ -z "${NIXL_COMMIT:-}" ]; then echo "NIXL: none"; exit 0; fi; \
    if [ "$(pip show nixl-rocm 2>/dev/null | sed -n 's/^Version: //p')" = "${NIXL_VERSION}" ]; then echo "NIXL ${NIXL_VERSION}: the base's"; exit 0; fi; \
    apt-get update -y; \
    apt-get install -y autoconf libtool pkg-config libgrpc-dev libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc \
      libcpprest-dev libaio-dev librdmacm1 librdmacm-dev libibverbs1 libibverbs-dev ibverbs-utils rdmacm-utils ibverbs-providers; \
    pip install meson meson-python pyyaml auditwheel build patchelf tomlkit; \
    git clone "$NIXL_UCX_REPO" /tmp/ucx && cd /tmp/ucx; \
    git checkout --detach "$NIXL_UCX_COMMIT" || { git fetch -q origin "$NIXL_UCX_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    ./autogen.sh && mkdir -p build && cd build; \
    ../configure --prefix=/usr/local/ucx --enable-shared --disable-static --disable-doxygen-doc --enable-optimizations \
      --enable-devel-headers --with-rocm=/opt/rocm --with-verbs --with-dm --enable-mt; \
    make -j"$(nproc)" && make install; cd / && rm -rf /tmp/ucx; \
    git clone "$NIXL_REPO" /opt/nixl && cd /opt/nixl; \
    git checkout --detach "$NIXL_COMMIT" || { git fetch -q origin "$NIXL_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    meson setup build --prefix=/usr/local/nixl -Ducx_path=/usr/local/ucx -Dwheel_variant=rocm -Dbuild_tests=false \
      -Dbuild_examples=false; \
    cd build && ninja && ninja install && cd /opt/nixl; \
    echo "/usr/local/nixl/lib/$(uname -m)-linux-gnu" > /etc/ld.so.conf.d/nixl.conf; \
    echo "/usr/local/nixl/lib/$(uname -m)-linux-gnu/plugins" >> /etc/ld.so.conf.d/nixl.conf; ldconfig; \
    pip install --no-deps --config-settings=setup-args=-Ducx_path=/usr/local/ucx \
      --config-settings=setup-args=-Dwheel_variant=rocm .; \
    cd / && rm -rf /opt/nixl

# googletest (RIXL's tests build against it).
RUN . /opt/mad/rocm.env; \
    if [ -z "${GOOGLETEST_URL:-}" ]; then echo "googletest: none"; exit 0; fi; \
    cd /tmp && wget -q -O googletest.tar.gz "$GOOGLETEST_URL"; \
    mkdir -p googletest && tar -xzf googletest.tar.gz -C googletest --strip-components=1; \
    cd googletest && mkdir -p build && cd build && cmake -DBUILD_SHARED_LIBS=on .. && make -j && make install; \
    rm -rf /tmp/googletest /tmp/googletest.tar.gz

# RIXL (NIXL for ROCm): the library, and its Python package.
RUN . /opt/mad/rocm.env; \
    if [ -z "${RIXL_COMMIT:-}" ]; then echo "RIXL: none"; exit 0; fi; \
    git clone "$RIXL_REPO" /tmp/RIXL && cd /tmp/RIXL; \
    git checkout --detach "$RIXL_COMMIT" || { git fetch -q origin "$RIXL_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    meson setup build/ --prefix=/usr/local/RIXL/install -Ducx_path=/usr/local/ucx/ -Ddisable_gds_backend=true \
      -Dcudapath_inc=/opt/rocm/include -Dcudapath_lib=/opt/rocm/lib; \
    cd build && ninja && ninja install && cd /tmp/RIXL; \
    pip install --config-settings=setup-args=-Dcudapath_inc=/opt/rocm/include \
      --config-settings=setup-args=-Dcudapath_lib=/opt/rocm/lib --config-settings=setup-args=-Ducx_path=/usr/local/ucx/ \
      --config-settings=setup-args=-Ddisable_gds_backend=true .

# rocSHMEM (for DeepEP), from its directory of rocm-systems.
RUN . /opt/mad/rocm.env; \
    if [ -z "${ROCSHMEM_COMMIT:-}" ]; then echo "rocSHMEM: none"; exit 0; fi; \
    git clone --no-checkout --filter=blob:none "$ROCSHMEM_REPO" /tmp/rocm-systems && cd /tmp/rocm-systems; \
    git sparse-checkout set --cone projects/rocshmem; \
    git checkout --detach "$ROCSHMEM_COMMIT" || { git fetch -q origin "$ROCSHMEM_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    mkdir -p /tmp/rocshmem-build && cd /tmp/rocshmem-build; \
    /tmp/rocm-systems/projects/rocshmem/scripts/build_configs/all_backends -DUSE_EXTERNAL_MPI=OFF \
      -DGPU_TARGETS="$MAD_SYSTEM_GPU_ARCHITECTURE"; \
    rm -rf /tmp/rocm-systems /tmp/rocshmem-build

# DeepEP, for this GPU and NIC.
RUN . /opt/mad/rocm.env; \
    if [ -z "${DEEPEP_COMMIT:-}" ]; then echo "DeepEP: none"; exit 0; fi; \
    git clone "$DEEPEP_REPO" /tmp/DeepEP && cd /tmp/DeepEP; \
    git checkout --detach "$DEEPEP_COMMIT" || { git fetch -q origin "$DEEPEP_COMMIT" && git checkout --detach FETCH_HEAD; }; \
    PYTORCH_ROCM_ARCH="$MAD_SYSTEM_GPU_ARCHITECTURE" CFLAGS='-O3 -fPIC' \
      CXXFLAGS="-O3 -fPIC --offload-arch=$MAD_SYSTEM_GPU_ARCHITECTURE" HIP_CXX_FLAGS='-O3 -fPIC' \
      python3 setup.py --variant rocm --nic "${DEEPEP_NIC:-cx7}" build develop

# MoRI imports (it does not probe the GPU), no stale MoRI JIT state ships in the image, and the caches'
# directory is there.
RUN python3 -c 'import importlib.metadata as m, mori, mori.io, mori.ops; print("vllm", m.version("vllm"), "amd-aiter", m.version("amd-aiter"))'; \
    rm -rf /root/.mori /tmp/mori_jit_* && mkdir -p /root/.mori /opt/vllm_cache
ENTRYPOINT []

# The image's own checks (compat/rocm.yaml `checks`). /opt/mad/rocm.env stays in the image: what it
# was built with, and whether that was verified.
RUN cat /opt/mad/checks.sh; bash /opt/mad/checks.sh; pip3 list
