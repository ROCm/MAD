# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
# =============================================================================
# MiniMax-M3.1-Flash (native NVFP4) and MiniMax-M3-NVFP4 (ModelOpt) disaggregated serving image for
# AMD Instinct MI355X (gfx950). The routed experts stay in their shipped NVFP4 format on every leg and run
# on AITER moe_nvfp4 (exact in-register decode of the e2m1 codes and E4M3 block-16 scales, f16 MFMA,
# activations not quantized); no online re-quantization.
#
# Components (all pinned):
#   base    vllm/vllm-openai-rocm nightly (digest below)
#           = vLLM 44d15cc43d compiled for gfx950, AITER 0.1.31.post1 (contains aiter.ops.moe_nvfp4,
#             ROCm/aiter#7606), MoRI and FlyDSL as shipped in that nightly
#   vLLM    raviguptaamd/vllm  aiter-nvfp4-w4a16 @ cc7d343f53 = 44d15cc43d +
#             3cf8f0ce13 [ROCm][MoE] NVFP4 MoE on AITER moe_nvfp4 (W4A16, gfx950) via the NVFP4 oracle
#                        (vllm-project/vllm#73444, cherry-picked unchanged)
#             cc7d343f53 [ROCm][MiniMax-M3] NVFP4 W4A16 experts: ModelOpt NVFP4 moe.activation null,
#                        glue SP prefill
#           The experts run on NvFp4MoeBackend.AITER when the cards pass
#           --quantization-config.moe.activation null (W4A16; the default would be per-token NVFP4 W4A4
#           emulation). All commits are Python / tests / docs only on top of the base's exact vLLM commit,
#           so the fork's changed vllm/ sources are installed over the base build (the build asserts the
#           base commit and that no compiled sources changed).
#   router  vllm/vllm-router binary (digest below)
#
# Self-contained (no COPY of local files); build from the repository root:
#   docker build -f docker/vllm_disagg_inference.minimaxm3.gfx950.ubuntu.amd.Dockerfile -t <image> .
# Serving is launched by the MAD vllm_disagg harness (models.yaml MiniMax-M3.1-Flash-NVFP4-gfx950 /
# MiniMax-M3-NVFP4-gfx950).
# =============================================================================

ARG ROUTER_IMAGE=vllm/vllm-router@sha256:a658297ef1aac9f9d1be2b90015f0ac6a2de02f8fe1973a7ab7f3f66607976ea
ARG BASE_IMAGE=vllm/vllm-openai-rocm:nightly@sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac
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
ARG VLLM_REF=cc7d343f53dfc0525121c06fce6a0860db04af7b
ARG VLLM_BASE_REF=44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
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
    echo "$CHANGED" | grep -vE '^(vllm/.*\.py|tests/.*|docs/.*\.md|\.buildkite/.*)$' && { echo "fork changes non-Python sources"; exit 1; } || true; \
    for f in $(echo "$CHANGED" | grep -E '^vllm/.*\.py$'); do install -D -m 644 "$f" "$SP/$f"; done; \
    python3 -m py_compile $(echo "$CHANGED" | grep -E '^vllm/.*\.py$' | sed "s|^|$SP/|"); \
    echo "VLLM=${VLLM_REPO}@$(git rev-parse HEAD) over base ${VLLM_BASE_REF}" >> /app/versions.txt; \
    mkdir -p /app/vllm-tests/quantization; \
    cp tests/quantization/test_gfx950_moe.py /app/vllm-tests/quantization/; \
    rm -rf /tmp/vllm-src

# -----------------------------------------------------------------------------
# 2. Verify the native NVFP4 path is present (GPU-free).
# -----------------------------------------------------------------------------
RUN set -eu; \
    python3 -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('aiter.ops.moe_nvfp4') else 1)" \
      || { echo "AITER lacks moe_nvfp4 (ROCm/aiter#7606)"; exit 1; }; \
    SP=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))"); \
    grep -q "class AiterNvFp4Experts" "$SP/model_executor/layers/fused_moe/experts/aiter_nvfp4_moe.py"; \
    grep -q '"aiter": NvFp4MoeBackend.AITER' "$SP/model_executor/layers/fused_moe/oracle/nvfp4.py"; \
    grep -q "moe_activation_unquantized" "$SP/model_executor/layers/quantization/modelopt.py"; \
    grep -q 'sp_input", None) == "bf16"' "$SP/models/minimax_m3/amd/glue/sp.py"; \
    echo "native NVFP4 MoE path present (NvFp4MoeBackend.AITER; ModelOpt MXFP8 + NVFP4 checkpoints; glue fused decode + SP prefill)"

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
      minimax.vllm="raviguptaamd/vllm@cc7d343f53df (aiter-nvfp4-w4a16 = vllm-project/vllm#73444 + follow-up)" \
      minimax.base="vllm/vllm-openai-rocm:nightly (vLLM 44d15cc43d)"
RUN echo "BASE=${BASE_IMAGE}" >> /app/versions.txt && cat /app/versions.txt
