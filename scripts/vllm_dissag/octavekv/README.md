# Octave KV on MI355X (gfx950): stock vs Octave KV, 1P1D over MoRIIO

Octave KV stores the KV cache in a rotated, 3-bit-quantized form, so the same HBM holds
1.6-2.2x more tokens. At equal accuracy that capacity turns into more concurrent users and
longer contexts wherever stock KV runs out: long context, many users, large models. Each model
here comes as a stock / Octave card pair (`<model>-gfx950`, `<model>-gfx950-octavekv` in
`models.yaml`) that differs **only** in `--kv-cache-dtype`, so a run pair isolates the KV format.

| Model | Stock KV | Octave KV | Bytes per token (per KV head) |
|-------|----------|-----------|-------------------------------|
| GLM-5.3-FP8 (sparse MLA + DSA) | `fp8_ds_mla` | `octave3_mla`: 512-dim latent at 3 bits after a Hadamard-style rotation folded into W_UK / W_UV, 64 rope dims in fp8 | 656 -> 276 |
| Kimi-K3.1-Pro (sparse MLA + KDA) | `fp8_ds_mla` | `octave3_mla` | 656 -> 276 |
| MiniMax-M3-MXFP8 (block-sparse MSA, GQA head 128) | `fp8` | `octave_k3v3` on the sparse layers (fp8 MSA indexer and the 3 dense layers unchanged) | 256 -> 112 |

## Build

The image compiles vLLM main at a pinned commit plus the vendored Octave series
(`patches/`, applied in `patches/series` order with `git am`) for gfx950, on the pinned
`vllm/vllm-openai-rocm` nightly (released `amd-aiter 0.1.32` and `FlyDSL 0.5.5`, which the build
asserts). The series is the code of vLLM PRs vllm-project/vllm#74174, #74175 and #74176 on vLLM
main `82a2e12f`. The Dockerfile COPYs the series from `scripts/`, so build from the MAD repo root:

```bash
docker build --ulimit nofile=1048576:1048576 \
  -f docker/vllm_disagg_inference.octavekv.gfx950.ubuntu.amd.Dockerfile -t <image> .
```

The build ends with `OCTAVEKV_BUILD_OK` once `vllm._C_stable_libtorch` registers the Octave ops
(no GPU is needed to build). `/opt/vllm-src/OCTAVEKV_SERIES.txt` lists the applied commits.

## Launch (existing vllm_disagg scripts, 1P1D on 2 nodes)

All cards run 1P1D with `CONNECTOR=moriio WIDE_EP=0` and MoRIIO WRITE mode: prefill on one node,
decode on the other. GLM-5.3 and Kimi-K3.1 use TP8 prefill -> TP8 + DCP8 decode (READ mode refuses
unequal DCP on the two legs). MiniMax-M3 uses TP8 prefill -> TP8 decode: vLLM caps decode context
parallelism at `tp // num_kv_heads` = 2 for its 4 KV heads, so DCP8 does not apply. Weights are
looked up by `MODEL_WEIGHTS_NAME` (`GLM-5.3-FP8`, `Kimi-K3.1-Pro`, `MiniMax-M3-MXFP8`) under
`MODEL_DIR`, so each stock / Octave pair shares one weights directory.

```bash
export DOCKER_IMAGE_NAME=<image built above>
export CONNECTOR=moriio WIDE_EP=0 xP=1 yD=1
export MODEL_NAME=GLM-5.3-FP8-gfx950-octavekv MODEL_WEIGHTS_NAME=GLM-5.3-FP8   # or GLM-5.3-FP8-gfx950 (stock)

# long-context throughput: 100k / 200k input, 1k output, per-shape warmup
BENCHMARK_SCRIPT=long_context BENCHMARK_COMBINATIONS="100000/1000 200000/1000" BENCHMARK_CON="1 16 32 64 96 128" \
  sbatch -N 2 -n 2 --nodelist=<prefill_node,decode_node> run_xPyD_models.slurm

# InferenceX AgentX conformance replay (prefix caching on, cache-aware router)
BENCHMARK_SCRIPT=agentic AGENTIC_WORKLOAD=conformance_256k \
  sbatch -N 2 -n 2 --nodelist=<prefill_node,decode_node> run_xPyD_models.slurm
```

All six cards, one pair at a time on the same two nodes:

```bash
for M in GLM-5.3-FP8 Kimi-K3.1-Pro MiniMax-M3-MXFP8; do
  for V in "" "-octavekv"; do
    MODEL_NAME=${M}-gfx950${V} MODEL_WEIGHTS_NAME=$M BENCHMARK_SCRIPT=agentic AGENTIC_WORKLOAD=conformance_256k \
      sbatch -W -N 2 -n 2 --nodelist=<prefill_node,decode_node> run_xPyD_models.slurm
  done
done
```

The `models.json` entries (`*_gfx950_{stock,octavekv}_{long_context,agentic_256k,agentic_512k}`,
tag `octavekv`) carry the same settings.

| Model | Prefill | Decode | Notes |
|-------|---------|--------|-------|
| GLM-5.3-FP8 | TP8 + EP, no graphs, 16 seqs | TP8 + EP + DCP8, `--cp-kv-cache-interleave-size 4`, 64 seqs | interleave 4 because the DSA indexer cache is whole-block only |
| Kimi-K3.1-Pro | TP8 + EP, no graphs, 16 seqs | TP8 + EP + DCP8, 64 seqs, GMU 0.9 | |
| MiniMax-M3-MXFP8 | TP8 + EP | TP8 + EP, 256 seqs | no DCP (capped at 2 for 4 KV heads); AITER sparse-attention path (`VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1`, `VLLM_KV_CACHE_LAYOUT=HND`, block 128, fp8 MSA indexer). Without the shuffled layout the model falls back to the generic Triton sparse path. |

## Results

Numbers below were measured in December 2026 on earlier builds of this series (vLLM main `88e8042d` +
the then 23-patch series, and development images of the same code; GLM-5.3 AgentX 256k at 64 users
re-checked at 967 vs 1697 tok/s/GPU and MiniMax-M3 at 128 users at 3013 vs 4794, within 2% of the
tables), 1P1D on two MI355X nodes over MoRIIO WRITE, stock vs Octave on identical serving configs. The
Dockerfile now builds the reviewed vLLM PRs on a newer base; the recipe tracks those PRs as they evolve,
and on newer vLLM versions results for both the stock and Octave KV caches will differ.
AgentX is the InferenceX `inferencex-agentx-mvp` scenario replaying the conformance corpora
(900 s per concurrency, 300 s agentic cache warmup, seed 42); throughput is total tokens/s per GPU
over all 16 GPUs. Accuracy gates (5-shot GSM8K via raw completions, RULER-style `niah_kv`
magic-number needle at depths 0 / 50 / 100) were run with project tooling against the router.

**GLM-5.3-FP8**, TP8 prefill -> TP8 + DCP8 decode (interleave 4), max length 1M:

| Metric | Stock `fp8_ds_mla` | Octave `octave3_mla` |
|--------|--------------------|----------------------|
| Decode-leg KV tokens | 21.5M | 47.7M (2.2x) |
| GSM8K strict (mean of 7 runs) | 0.917 | 0.911 |
| niah_kv 8k / 98k / 254k / 508k / 967k | 100% | 100% |
| AgentX 512k, 16 users (tok/s/GPU; TTFT p50) | 1409; 29 s | 1407; 33 s |
| AgentX 512k, 32 users | 1181; 131 s | **1410 (+19%); 102 s** |
| AgentX 256k, 32 users | 1741; 40 s | **1859 (+7%); 28 s** |
| AgentX 256k, 64 users (mean of 3 runs) | 971; 292 s | **1714 (+76%); 128 s** |

The 256k / 64-user pair was re-run with the deployment started by this directory's unmodified
`vllm_disagg.sh` from the card (prefix caching, cache-aware router): stock 973 tok/s/GPU (TTFT p50
291 s) vs Octave 1716 (126 s), +76%.

**Kimi-K3.1-Pro**, TP8 prefill -> TP8 + DCP8 decode, max length 1M:

| Metric | Stock `fp8_ds_mla` | Octave `octave3_mla` |
|--------|--------------------|----------------------|
| Decode-leg KV tokens | 20.9M | 36.9M (1.77x) |
| GSM8K strict | 0.953 | 0.956 |
| niah_kv 8k / 98k / 254k / 508k / 967k | 100% | 100% |
| AgentX 512k, 16 users (tok/s/GPU; TTFT p50) | 1024; 55 s | 1018; 50 s |
| AgentX 512k, 32 users | 758; 212 s | **975 (+29%); 170 s** |
| AgentX 256k, 32 users | 1056; 105 s | **1133 (+7%); 84 s** |
| AgentX 256k, 64 users | 841; 346 s | 827; 329 s (both prefill-bound) |

**MiniMax-M3-MXFP8**, TP8 prefill -> TP8 decode (no DCP, see limits). The 128-user row and KV are
from the final image of that build (max length 524288); the 32 / 64-user rows are from development
images with the same code:

| Metric | Stock `fp8` | Octave `octave_k3v3` |
|--------|-------------|----------------------|
| Decode-leg KV tokens | 8.77M | 13.75M (1.57x) |
| GSM8K strict (mean of 3 runs) | 0.863 | 0.869 |
| niah_kv 8k-508k | 100% | 100% |
| AgentX 256k, 32 users (tok/s/GPU; TTFT p50) | 4957; 3.7 s | 4469; 3.2 s |
| AgentX 256k, 64 users | 5250; 33.8 s | 5238; 26.5 s |
| AgentX 256k, 128 users | 3037; 190 s | **4824 (+59%); 97.6 s** |

## Known limits

- **Short context / few users:** with spare stock KV, Octave ties or trails (GLM / Kimi 3-5%;
  MiniMax 10-35%, e.g. 1P1D AgentX 256k at 32 users -10%; the single-node numbers predate the
  fp8 AITER sparse prefill in the current series).
- **1P1D at a fixed 100k input** is prefill-bound (~150 tok/s for both arms on one prefill
  node); the decode KV advantage shows in AgentX-style prefix-cached traffic and long contexts.
  Kimi-K3.1 1P1D AgentX is at parity until its 20M+ token DCP8 decode KV fills (512k: tie at
  16 users, +29% at 32 users).
- **MiniMax-M3 decode runs TP8 without DCP:** DCP is capped at `tp // num_kv_heads` = 2 for its
  4 KV heads; vLLM's opt-in for DCP beyond the KV-head count is not implemented for MiniMax-M3.
- gfx950 only (`skip_gpu_arch: gfx942`).
- `benchmark_agentic.sh` client bootstrap currently fails dependency resolution (InferenceX
  requirements pull transformers from git HEAD, which needs huggingface-hub>=2.4; aiperf 0.8.0 pins
  hub<2). The AgentX numbers above used the same `inferencex-agentx-mvp` scenario and
  conformance corpora with a pre-built aiperf against deployments started by `vllm_disagg.sh`
  (GLM-5.3 at 64 users: Octave 1716 vs stock 973 tok/s/GPU, matching the table above).
