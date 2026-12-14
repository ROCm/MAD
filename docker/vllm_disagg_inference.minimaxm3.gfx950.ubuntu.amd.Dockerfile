# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
# =============================================================================
# MiniMax-M3.1-Flash (native NVFP4) and MiniMax-M3-NVFP4 (ModelOpt) disaggregated serving image for
# AMD Instinct MI355X (gfx950). The routed experts stay in their shipped NVFP4 format on every leg and run
# on AITER moe_nvfp4 (exact in-register decode of the e2m1 codes and E4M3 block-16 scales, f16 MFMA,
# activations not quantized); no online re-quantization.
#
# Components (all pinned):
#   base    rocm/vllm-dev:nightly-aiter-93e1cb6-vllm-a7969e71 (digest below)
#           = vLLM a7969e711d compiled for gfx950, AITER 93e1cb6 (contains aiter.ops.moe_nvfp4,
#             ROCm/aiter#7606), MoRI and FlyDSL as shipped in that nightly
#   vLLM    raviguptaamd/vllm  minimax-nvfp4-native @ d1ccb6111b = a7969e711d +
#             1c8776bda2 [ROCm][MiniMax-M3] Serve NVFP4 routed experts on AITER moe_nvfp4
#                        (vllm-project/vllm#67793 rebased onto a7969e711d)
#             e2cac8ce3d [ROCm][MiniMax-M3] Serve ModelOpt NVFP4 routed experts on AITER moe_nvfp4
#             a7a7f73264 [ROCm][MiniMax-M3] Glue fused decode and SP prefill for NVFP4 routed experts
#             d1ccb6111b [ROCm][MiniMax-M3] Apply pre-commit formatting to the NVFP4 experts module
#           All commits are Python-only on top of the base's exact vLLM commit, so the fork's changed
#           vllm/ sources are installed over the base build (the build asserts the base commit and that
#           no compiled sources changed).
#   router  vllm/vllm-router binary (digest below)
#
# Self-contained (no COPY of local files); build from the repository root:
#   docker build -f docker/vllm_disagg_inference.minimaxm3.gfx950.ubuntu.amd.Dockerfile -t <image> .
# Serving is launched by the MAD vllm_disagg harness (models.yaml MiniMax-M3.1-Flash-NVFP4-gfx950 /
# MiniMax-M3-NVFP4-gfx950).
# =============================================================================

ARG ROUTER_IMAGE=vllm/vllm-router@sha256:a658297ef1aac9f9d1be2b90015f0ac6a2de02f8fe1973a7ab7f3f66607976ea
ARG BASE_IMAGE=rocm/vllm-dev:nightly-aiter-93e1cb6-vllm-a7969e71@sha256:37495f904d8147e87a5e7b693ac28bbb933cc92bae0f77aae0b100b8cf16b083
FROM ${ROUTER_IMAGE} AS router
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG ROUTER_IMAGE

ENTRYPOINT []
WORKDIR /app

# -----------------------------------------------------------------------------
# 1. vLLM: the fork branch's Python changes over the base's identical vLLM commit.
# -----------------------------------------------------------------------------
ARG VLLM_REPO=https://github.com/raviguptaamd/vllm.git
ARG VLLM_REF=d1ccb6111b5d136a4bdd3ee50172303e03ac0a07
ARG VLLM_BASE_REF=a7969e711d0c399ab6e652d833873969d54ad5e4
RUN set -eu; \
    command -v git >/dev/null || { apt-get update && apt-get install -y --no-install-recommends git ca-certificates; }; \
    SP=$(python3 -c "import vllm,os;print(os.path.dirname(os.path.dirname(vllm.__file__)))"); \
    python3 -c "import vllm,sys; v=vllm.__version__; sys.exit(0 if '${VLLM_BASE_REF}'[:9] in v else 1)" \
      || { echo "base vLLM is not ${VLLM_BASE_REF}"; exit 1; }; \
    git clone --filter=blob:none --no-checkout "${VLLM_REPO}" /tmp/vllm-src; \
    cd /tmp/vllm-src; \
    git -c advice.detachedHead=false checkout "${VLLM_REF}"; \
    git merge-base --is-ancestor "${VLLM_BASE_REF}" HEAD; \
    CHANGED=$(git diff --name-only "${VLLM_BASE_REF}" HEAD); \
    echo "$CHANGED"; \
    echo "$CHANGED" | grep -vE '^(vllm/.*\.py|tests/.*|\.buildkite/.*)$' && { echo "fork changes non-Python sources"; exit 1; } || true; \
    for f in $(echo "$CHANGED" | grep -E '^vllm/.*\.py$'); do install -D -m 644 "$f" "$SP/$f"; done; \
    python3 -m py_compile $(echo "$CHANGED" | grep -E '^vllm/.*\.py$' | sed "s|^|$SP/|"); \
    echo "VLLM=${VLLM_REPO}@$(git rev-parse HEAD) over base ${VLLM_BASE_REF}" >> /app/versions.txt; \
    mkdir -p /app/vllm-tests/models/minimax_m3; \
    cp tests/models/minimax_m3/test_nvfp4_experts_layouts.py /app/vllm-tests/models/minimax_m3/; \
    rm -rf /tmp/vllm-src

# -----------------------------------------------------------------------------
# 2. Verify the native NVFP4 path is present (GPU-free).
# -----------------------------------------------------------------------------
RUN set -eu; \
    python3 -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('aiter.ops.moe_nvfp4') else 1)" \
      || { echo "AITER lacks moe_nvfp4 (ROCm/aiter#7606)"; exit 1; }; \
    SP=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))"); \
    grep -q "def nvfp4_moe_tensors" "$SP/models/minimax_m3/amd/nvfp4_experts.py"; \
    grep -q "ModelOptNvFp4FusedMoE: MiniMaxM3ModelOptNvFp4HipMoEMethod" "$SP/models/minimax_m3/amd/nvfp4_experts.py"; \
    grep -q "is_checkpoint_nvfp4_moe(self.experts)" "$SP/models/minimax_m3/amd/model.py"; \
    grep -q "class NvFp4GlueMoe" "$SP/models/minimax_m3/amd/nvfp4_experts.py"; \
    grep -q 'sp_input", "fp4") == "bf16"' "$SP/models/minimax_m3/amd/glue/sp.py"; \
    echo "native NVFP4 MoE path present (compressed-tensors + ModelOpt; glue fused decode + SP prefill)"

# -----------------------------------------------------------------------------
# 3. vllm-router (PD proxy used by the harness).
# -----------------------------------------------------------------------------
COPY --from=router /usr/local/bin/vllm-router /usr/local/bin/vllm-router
RUN vllm-router --help | grep -q -- --vllm-pd-disaggregation && \
    echo "VLLM_ROUTER=${ROUTER_IMAGE}" >> /app/versions.txt

ENV AITER_JIT_DIR=/opt/vllm_cache/aiter_jit \
    VLLM_CACHE_ROOT=/opt/vllm_cache/vllm \
    TRITON_CACHE_DIR=/opt/vllm_cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/opt/vllm_cache/inductor \
    MORI_GPU_ARCHS=gfx950
RUN mkdir -p /opt/vllm_cache && rm -rf /root/.mori && mkdir -p /root/.mori

LABEL org.opencontainers.image.title="minimax-m3-nvfp4-disagg-gfx950" \
      org.opencontainers.image.description="MiniMax-M3.1-Flash / MiniMax-M3 native NVFP4 disaggregated serving, gfx950 (MI355X), vLLM + MoRIIO + vllm-router" \
      minimax.vllm="raviguptaamd/vllm@d1ccb6111b5d (minimax-nvfp4-native)" \
      minimax.base="rocm/vllm-dev:nightly-aiter-93e1cb6-vllm-a7969e71"
RUN echo "BASE=${BASE_IMAGE}" >> /app/versions.txt && cat /app/versions.txt
