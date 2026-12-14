# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
# =============================================================================
# Octave KV disaggregated (1P1D, MoRIIO) serving image for AMD Instinct gfx950 (MI355X).
#   base    vllm/vllm-openai-rocm nightly (vLLM g899943466, ROCm 10.1, torch 2.14, Triton 3.8),
#           pinned by digest; ships released amd-aiter 0.1.30.post2 and FlyDSL 0.5.3 (asserted below)
#   vLLM    vllm-project/vllm main @ VLLM_REF + the Octave KV series in
#           scripts/vllm_dissag/octavekv/patches (applied with `git am`, listed in `series`),
#           compiled for gfx950 (the series changes csrc/attention/octave_*)
#   adds    octave3_mla (3-bit sparse-MLA latent; GLM-5.3, Kimi-K3.1), its decode-context-parallel
#           path, MoRI-IO transfer of packed latent rows, and octave_k3v3 for MiniMax-M3 sparse attention
# Build from the MAD repo root (the series is COPYed from scripts/):
#   docker build --ulimit nofile=1048576:1048576 \
#     -f docker/vllm_disagg_inference.octavekv.gfx950.ubuntu.amd.Dockerfile -t <image> .
# Serving: models.yaml entries *-gfx950 (stock KV) and *-gfx950-octavekv (Octave KV).
# =============================================================================
ARG BASE_IMAGE=vllm/vllm-openai-rocm@sha256:ae33d5e7466ab2ca373570f3b81bf6555272dddf74b650e965611e435ea897a3
# vllm-router for the 1P1D proxy (connectors/moriio.sh), pinned by digest: the router the results were measured with.
ARG ROUTER_IMAGE=vllm/vllm-router@sha256:a658297ef1aac9f9d1be2b90015f0ac6a2de02f8fe1973a7ab7f3f66607976ea
FROM ${ROUTER_IMAGE} AS router
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
COPY --from=router /usr/local/bin/vllm-router /usr/local/bin/vllm-router
RUN vllm-router --help | grep -q -- --kv-connector
ARG VLLM_REPO=https://github.com/vllm-project/vllm.git
ARG VLLM_REF=88e8042d437a726dce07ccf65ccfbbf2ee082335
# Not named PYTORCH_ROCM_ARCH: the base image sets ENV PYTORCH_ROCM_ARCH (all archs), and ENV beats ARG.
ARG OCTAVEKV_ROCM_ARCH=gfx950
ARG MAX_JOBS=64
ARG OCTAVEKV_VERSION=0.35.0rc2.dev0+octavekv
ENTRYPOINT []
WORKDIR /app
COPY scripts/vllm_dissag/octavekv/patches /tmp/octavekv-patches
# vLLM main can need newer Python deps than the nightly base: install only the unmet ones.
COPY scripts/vllm_dissag/octavekv/unmet_requirements.py /tmp/unmet_requirements.py
RUN set -euo pipefail; \
    python3 -c "import importlib.metadata as m; \
v = {p: m.version(p) for p in ('amd-aiter', 'flydsl')}; print(v); \
assert v == {'amd-aiter': '0.1.30.post2', 'flydsl': '0.5.3'}, v"; \
    apt-get update -qq && apt-get install -y -qq --no-install-recommends git >/dev/null; rm -rf /var/lib/apt/lists/*; \
    git clone -q --filter=blob:none --no-checkout "$VLLM_REPO" /opt/vllm-src; cd /opt/vllm-src; \
    git -c advice.detachedHead=false checkout -q "$VLLM_REF"; \
    while read -r p; do \
      git -c user.name=octavekv -c user.email=octavekv@localhost am -q --keep-cr "/tmp/octavekv-patches/$p"; \
    done < /tmp/octavekv-patches/series; \
    git log --oneline "$VLLM_REF"..HEAD > /opt/vllm-src/OCTAVEKV_SERIES.txt; \
    export VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH="$OCTAVEKV_ROCM_ARCH" MAX_JOBS="$MAX_JOBS" \
           SETUPTOOLS_SCM_PRETEND_VERSION="$OCTAVEKV_VERSION"; \
    python3 setup.py build_ext --inplace > /tmp/build_ext.log 2>&1 || { grep -E "error|Error" /tmp/build_ext.log | tail -30; exit 1; }; \
    grep -E "HIP architectures" /tmp/build_ext.log || true; rm -f /tmp/build_ext.log; \
    SP=$(python3 -c "import vllm, os; print(os.path.dirname(vllm.__file__))"); \
    for f in "$SP"/_rust_*.so "$SP"/vllm-rs; do [ -e "$f" ] && cp -a "$f" vllm/; done; \
    printf '__version__ = version = "%s"\n__version_tuple__ = version_tuple = (0, 35, 0, "rc2", "octavekv")\n' "$OCTAVEKV_VERSION" > vllm/_version.py; \
    unmet=$(python3 /tmp/unmet_requirements.py /opt/vllm-src); \
    if [ -n "$unmet" ]; then echo "installing: $unmet"; echo "$unmet" | xargs -d '\n' pip install -q --no-cache-dir; fi; \
    python3 /tmp/unmet_requirements.py /opt/vllm-src --check; \
    rm -rf build .deps .git /tmp/octavekv-patches /tmp/unmet_requirements.py; \
    cd / && PYTHONPATH=/opt/vllm-src python3 -c "import torch, vllm, vllm._C; \
assert vllm.__file__.startswith('/opt/vllm-src'), vllm.__file__; \
assert torch.ops._C.octave_cache_store and torch.ops._C.octave_decode; \
print('OCTAVEKV_BUILD_OK', vllm.__version__)"; \
    echo "BASE_IMAGE=${BASE_IMAGE} VLLM_REF=${VLLM_REF} ARCH=${OCTAVEKV_ROCM_ARCH}" > /opt/vllm-src/OCTAVEKV_BUILD.txt
ENV PYTHONPATH=/opt/vllm-src
# vLLM main initializes single-node workers over a FileStore. amd-aiter 0.1.30.post2's custom
# all-reduce asserts a TCPStore for its IPC handle exchange; v0.1.31.post1 (vLLM main's pin) also
# accepts a FileStore. Backport that one check so the AITER custom all-reduce stays enabled.
RUN set -eu; \
    f=$(python3 -c "import importlib.util as u, os; print(os.path.join(os.path.dirname(u.find_spec('aiter').origin), 'dist', 'device_communicators', 'custom_all_reduce.py'))"); \
    python3 -c "import sys; p = sys.argv[1]; s = open(p).read(); \
o = 'assert isinstance(s, dist.TCPStore), ('; assert s.count(o) == 1, (p, s.count(o)); \
open(p, 'w').write(s.replace(o, 'assert isinstance(s, (dist.TCPStore, dist.FileStore)), (')); \
print('AITER_FILESTORE_BACKPORT_OK', p)" "$f"; \
    rm -f "$(dirname "$f")"/__pycache__/custom_all_reduce.*.pyc; \
    grep -q "dist.TCPStore, dist.FileStore" "$f"
