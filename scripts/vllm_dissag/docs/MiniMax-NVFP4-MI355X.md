# Native NVFP4 MiniMax on AMD Instinct MI355X
### Serving NVIDIA-trained NVFP4 weights exactly and efficiently: method, architecture, results, theory

*Final report, 2026-12-12; finalized 2026-12-14 (release image validated, PRs open). Models: MiniMax-M3.1-Flash (NVFP4, compressed-tensors) and MiniMax-M3 (nvidia/MiniMax-M3-NVFP4, ModelOpt).
Hardware: Crusoe MI355X nodes (8 GPUs, 288 GB HBM3E each, Pollara 400G RDMA NICs). Recipe: the `MiniMax-M3.1-Flash-NVFP4-gfx950` / `MiniMax-M3-NVFP4-gfx950` cards in this directory ([README](../README.MD#minimax-m3-nvfp4-on-mi355x-gfx950)).*

---

## 1. Summary

**Goal.** Serve models that ship only as NVFP4 weights on MI355X, keeping the NVFP4 model's accuracy and maximising efficiency, with one weight copy per engine.

**Method.** Keep the NVFP4 experts bit-exact in memory and decode them in registers inside the MoE kernel: AITER `moe_nvfp4`, W4A16 on the 16-bit matrix units. Around this kernel we added:
- the MiniMax fused-decode and sequence-parallel (SP) prefill fast paths for NVFP4 experts
- an NVFP4 KV + indexer cache
- disaggregated prefill/decode (P/D) over RDMA

| | |
|---|---|
| **= NVFP4** | accuracy: AIME26, GSM8K and NIAH-100K paired-equal to the reference, through the P/D router too |
| **+6.6 pp** | AIME26 on M3 vs AMD Quark MXFP4 (85.76 vs 79.17, p < 0.001) |
| **5.1 ms** | time per output token at 100K-token prompts in 1P1D (vs 17.5 ms single engine) |
| **68K tok/s** | Flash 2P1D at 100K in / 1K out, 32 users (12 GPUs) |
| **4.5 bits** | per weight, one copy; NVFP4 KV gives 2.4× the KV capacity of FP8 |
| **0.95–1.08×** | Quark MXFP4 speed on M3 (single engine, identical settings) |

**Verdict.** The results meet the mandate:
- **Accuracy** equals the NVFP4 reference on every test, including through the P/D router.
- **Memory:** one 4.5-bit weight copy; the NVFP4 KV cache gives 2.4× the KV capacity of FP8.
- **Speed:**
  - P/D throughput is reproducible within 1–7% across three images on different node pairs.
  - M3 matches Quark MXFP4's speed while being 6.6 pp more accurate.
  - The one cost is Flash long-prompt prefill: about 0.7× Quark, which is the price of exact 16-bit math (Section 4.4).

---

## 2. Theory: why exact NVFP4, and where the time goes

### 2.1 The format gap
An NVFP4 weight is `w = q · s · g`:
- `q` is an e2m1 code: 2 significant bits
- `s` is an E4M3 scale per 16 values: up to 4 significant bits
- `g` is an FP32 per-tensor scale

MI355X's FP4/FP6/FP8 matrix instructions take OCP-MX scales: one power-of-two per 32 values. Only ~13% of NVFP4 block scales are powers of two, so NVFP4 cannot be fed to those instructions without rounding it again.

| Target for q · s (56 code × scale-mantissa pairs) | Exact pairs | Measured added weight error (Flash experts) |
|---|---|---|
| MXFP4 (a second 4-bit rounding) | 11 / 56 | 0.113 |
| MXFP8 / FP6 | 41 / 56 | 0.021 / 0.024 |
| **f16 / bf16 (≥ 8 significant bits)** | **56 / 56** | **0 (exact)** |

**Consequence:** only 16-bit arithmetic holds NVFP4 weights exactly. This is the measured reason AMD's Quark MXFP4 conversion of M3 loses 6.6 pp on AIME26, while the exact path does not.

### 2.2 The kernel: exact in-register decode (W4A16)
```mermaid
flowchart LR
  HBM["HBM: 4-bit e2m1 codes + E4M3 per 16<br/>(4.5 bits per weight, one copy)"] --> CVT["v_cvt_scalef32_pk_f16_fp4<br/>codes → f16 in registers"]
  CVT --> MUL["× E4M3 block scale<br/>(exact in f16)"]
  X["activations bf16 → f16<br/>(not quantized)"] --> MFMA
  MUL --> MFMA["f16 MFMA, fp32 accumulate"]
  MFMA --> EPI["× per-expert FP32 scale · SwiGLU-OAI · routing weight"]
```

### 2.3 Where the time goes (roofline)
| Phase | Bound | Measured |
|---|---|---|
| **Decode** (small batches) | HBM bandwidth | `moe_nvfp4` streams weights at **5.3–6.3 TB/s**, at the practical HBM read limit. It is on par with AITER's MXFP4 decode kernel at T = 8–256 (within ±4%). |
| **Prefill** (large batches) | 16-bit matrix rate (2.48 PF measured peak) | MoE at ~22–35% of the f16 peak. FP4/FP6 units run at 8.4 PF but cannot hold NVFP4 exactly, which is the structural reason a lossy FP4 format prefills faster. |
| **KV** | memory capacity | NVFP4 KV + NVFP4 indexer cache: 2.4× the KV tokens of FP8, accuracy unchanged. |

### 2.4 Why these system choices
- **TP4 per engine:** MiniMax has 4 KV heads, so TP8 would store every KV head twice.
- **P/D:** long prompts are prefill-bound and short decode steps are memory-bound. Separating them keeps decode TPOT flat (5–6 ms) regardless of prompt length. Prefill capacity scales by adding prefill nodes (2P1D).
- **SP prefill:** splits the non-matmul work across the 4 ranks (reduce-scatter / all-gather instead of all-reduce): +6–7% at 100K.
- **Fused decode:** one op for router + norm + all-reduce: −5–10% TPOT.

---

## 3. Architecture

### 3.1 Software stack
```mermaid
flowchart TB
  B["vllm/vllm-openai-rocm:nightly (pinned digest)<br/>vLLM 44d15cc43d · AITER 0.1.31.post1 with moe_nvfp4 · MoRI"]
  F["raviguptaamd/vllm : aiter-nvfp4-w4a16 (cc7d343f53)<br/>vllm#73444: AiterNvFp4Experts on the NVFP4 MoE oracle + glue fused decode<br/>follow-up (sshlyapn/vllm_gpu#2): ModelOpt moe.activation null · glue SP prefill for NVFP4"]
  R["vllm-router (pinned)"]
  B --> I["release image: ROCm/MAD Dockerfile vllm_disagg_inference.minimaxm3.gfx950"]
  F -->|"Python-only changes over the identical base commit"| I
  R --> I
```
- **Selection:** `--quantization-config.moe.activation null` (W4A16) on both legs. Without it, vLLM runs per-token NVFP4 W4A4 emulation.
- **Where the numbers come from:**
  - The §4.1–4.3 tables were measured on the earlier fork image: vLLM a7969e711d + #67793 + glue, branch `minimax-nvfp4-native`. It has the same `moe_nvfp4` kernel and glue paths.
  - The release image was re-validated against them in §4.4.

### 3.2 Disaggregated serving: 1P1D and 2P1D
```mermaid
flowchart LR
  C["clients"] --> RT["vllm-router :30000"]
  subgraph P1["prefill node A (TP4)"]
    PA["exact NVFP4 experts · SP prefill<br/>16384-token chunks · NVFP4 KV"]
  end
  subgraph P2["prefill node B (TP4, 2P1D only)"]
    PB["same as A"]
  end
  subgraph D["decode node (TP4)"]
    DD["exact NVFP4 experts · fused decode<br/>NVFP4 KV · CUDA graphs"]
  end
  RT --> PA
  RT --> PB
  RT --> DD
  PA -- "KV via MoRIIO RDMA, rail-matched (GPU i ↔ GPU i), LBHNC" --> DD
  PB -- "KV via MoRIIO RDMA" --> DD
```

---

## 4. Results

### 4.1 Accuracy (paired tests against the reference on identical questions)
| | M3 | M3.1-Flash |
|---|---|---|
| AIME26 pass@1, recipe | **85.76** (+0.40 vs MXFP8 ref, p = 0.74) | **94.48** (+1.93, 2 runs) / 92.76 Phase-1 engine |
| AIME26, AMD Quark MXFP4 | 79.17 (−6.20, p < 0.001) | 92.14 (−0.42, n.s.) |
| GSM8K, single engine | 94.62–95.45 | 95.60–95.75 |
| GSM8K through the P/D router | **95.38** (1P1D) | **95.75** (1P1D), **95.45** (2P1D) |
| NIAH-KV (key→7-digit value, 11 depths × 3 seeds) | 100% at ~100K, 8 users (1P1D) | 100% at ~100K, 8 users (single, 1P1D, 2P1D); 100% to ~966K tokens |

- All recipe-vs-reference differences are within run-to-run noise (paired McNemar / permutation tests).
- The 6.6 pp M3 gap to Quark is significant.

### 4.2 Performance (Flash; prefix caching off; random prompts)
**Single engine, TP4 (4 GPUs):**

| Shape | 8 users | 32 users | TPOT at 8 users |
|---|---|---|---|
| 100K in / 1K out | 25,973 tok/s | 31,371 | 17.5 ms |
| 8K in / 1K out | 8,780 | 16,963 | 6.7 ms |
| 1K in / 512 out | 3,587 | 8,497 | 6.5 ms |

**1P1D (8 GPUs) and 2P1D (12 GPUs):**

| Shape | Topology | 8 users | 16 users | 32 users | TTFT at 8 users | TPOT |
|---|---|---|---|---|---|---|
| 100K / 1K | 1P1D | 30,897 | 34,266 | 34,921 | 17.6 s | **5.1 ms** |
| 100K / 1K | **2P1D** | **54,395** | **66,265** | **68,174** | **5.2 s** | 6.2–6.4 ms |
| 8K / 1K | 1P1D | 10,000 | 15,587 | 24,316 | 0.32 s | 6.5–10.1 ms |
| 8K / 1K | 2P1D | 10,390 | 16,187 | 25,975 | 0.31 s | 6.6–10.1 ms |
| 1K / 512 | 1P1D | 3,345 | 5,589 | 9,280 | 0.33 s | 6.5–9.6 ms |

**M3 (FP8 KV; Triton attention):**

| Shape | Single engine 8 / 32 users | 1P1D 8 / 32 users |
|---|---|---|
| 100K / 1K | 19,560 / 22,481 | 23,271 / 25,135 (TPOT 6.0 ms) |
| 8K / 1K | 8,413 / 15,918 | 9,604 / 23,378 |
| 1K / 512 | 3,504 / 8,868 | 3,022 / 9,845 |

**What the system levers contributed** (Flash, measured one at a time):
- NVFP4 KV + indexer cache: +18–24% at 100K
- fused decode + SP prefill: +4–10%
- 1P1D → 2P1D at 100K: 1.8–2.0× throughput and 3.4× lower TTFT

### 4.3 Against AMD Quark MXFP4 (identical settings and levers)
| | 100K / 1K | 8K / 1K | 1K / 512 |
|---|---|---|---|
| **M3**, single engine | **0.95–0.96×** | **1.03–1.08×** | **1.02–1.04×** |
| **Flash**, single engine | 0.69–0.73× | 0.86–0.87× | 0.93–0.97× |
| **Flash**, 1P1D | 0.66–0.70× | 0.90–0.95× | — |

- **M3:** native NVFP4 matches Quark's speed while keeping 6.6 pp more AIME26 accuracy. Quark's M3 keeps attention in BF16.
- **Flash:** Quark is faster on long prompts. Its single lossy FP4 term prefills at the FP4 rate, while exact NVFP4 prefills at the 16-bit rate (Section 2.3). On short prompts the gap is small, because decode is memory-bound and our kernel is at the bandwidth limit.

### 4.4 Release-image verification and assessment
**Release image** (MAD #348 Dockerfile: vLLM nightly 44d15cc43d + vllm#73444 + follow-up sshlyapn/vllm_gpu#2; `--quantization-config.moe.activation null` on both legs). Flash, NVFP4 KV, prefix caching off:

| Image (node pair) | 100K / 1K, 8 / 32 users | 8K / 1K, 8 / 32 users | TPOT 100K | GSM8K via router (paired p vs reference) |
|---|---|---|---|---|
| Fork image, recipe tables (§4.2) | 30,897 / 34,921 | 10,000 / 24,316 | 5.1 ms | 95.75 |
| Clean fork image (008 → 103) | 33,078 / 35,063 | 9,986 / 24,356 | 5.1 ms | 95.22 (p = 0.33) |
| **Release image (008 → 084)** | **33,047 / 35,040** | **9,941 / 24,405** | **5.12 ms** | **95.83 (p = 0.85)** |
| Release image, single engine TP4 | 26,636 / 31,327 | 8,738 / 16,898 | — | 95.98 (p = 0.57); M3 94.62 (p = 0.43) |

**Assessment.**
- **Accuracy: good.**
  - Every GSM8K, AIME26 and NIAH comparison against the exact-NVFP4 reference is statistically equal: paired p from 0.33 to 0.85, and 100% NIAH at ~100K tokens.
  - This holds on all three images and through the RDMA P/D path. The KV and weights cross the network without loss.
- **Reproducibility: good.**
  - Throughput repeats within 1% across images and node pairs at 32 users and on 8K prompts.
  - The one larger difference, +7% at 100K with 8 users, is in the release image's favour. The clean fork image measured the same (33,078), so the original 30,897 was the low outlier.
- **Performance vs alternatives: good for decode and for M3; one known gap.**
  - 1P1D cuts time per output token from 17.5 ms to 5.1 ms at 100K, and 2P1D reaches 68K tok/s.
  - M3 runs at 0.95–1.08× Quark's speed with +6.6 pp AIME26.
  - Flash long-prompt prefill is 0.66–0.73× Quark. That is the 16-bit vs 4-bit matrix rate, not an implementation defect (§2.3). Adding prefill nodes (2P1D) is the deployment answer.
- **Upstream backend: good.**
  - On the upstream NVFP4 MoE oracle, the AITER W4A16 backend is 2.3–8.1× faster per MoE layer than the default per-token NVFP4 emulation: 15 vs 124 µs at M = 1, 471 vs 1,073 µs at M = 2,048.
  - Without `moe.activation null` (or before our follow-up, for ModelOpt M3), vLLM main would run that emulation.

---

## 5. Reproduction

**Image:**
```bash
docker build -t minimax-nvfp4:gfx950 -f docker/vllm_disagg_inference.minimaxm3.gfx950.ubuntu.amd.Dockerfile .
```

**Disaggregated serving** (cards `MiniMax-M3.1-Flash-NVFP4-gfx950` / `MiniMax-M3-NVFP4-gfx950`):
```bash
# 1P1D
DOCKER_IMAGE_NAME=minimax-nvfp4:gfx950 MODEL_NAME=MiniMax-M3.1-Flash-NVFP4-gfx950 MODEL_WEIGHTS_NAME=MiniMax-M3.1-Flash \
  CONNECTOR=moriio WIDE_EP=0 xP=1 yD=1 sbatch -N 2 -n 2 run_xPyD_models.slurm
# 2P1D for ~100K-token prompts: xP=2, -N 3 -n 3
# M3: MODEL_NAME=MiniMax-M3-NVFP4-gfx950 MODEL_WEIGHTS_NAME=MiniMax-M3-NVFP4
```

**Verified build:** the clean image (fork branch `minimax-nvfp4-native` only: no experimental code) reproduces the 1P1D results on an independent node pair: 100K / 1K at 8 / 32 users 33,078 / 35,063 tok/s (TPOT 5.1 ms); 8K / 1K 9,986 / 24,356; GSM8K 95.22 (paired p = 0.33).

**Verified on the upstream-backend image (MAD #348 Dockerfile):** vLLM nightly 44d15cc43d + #73444 + follow-up, with `--quantization-config.moe.activation null` on both legs. 1P1D (prefill 008 → decode 084):
- 100K / 1K at 8 / 32 users: 33,047 / 35,040 tok/s, TPOT 5.1 ms
- 8K / 1K: 9,941 / 24,405 tok/s
- GSM8K through the router: 95.83 (paired p = 0.85)
- Single engine TP4: 26,636 / 31,327 (100K) and 8,738 / 16,898 (8K)

**Key settings (all in the cards):**
- TP4 per role; `--block-size 128`; `--disable-hybrid-kv-cache-manager`
- `--kv-cache-dtype nvfp4 --attention-config '{"indexer_kv_dtype":"nvfp4","indexer_decode_cp":true}'` (Flash)
- prefill `--max-num-batched-tokens 16384`; `GPU_MEMORY_UTILIZATION=0.6`
- MoRIIO RDMA with LBHNC: **never set `VLLM_KV_CACHE_LAYOUT=BLHNC`**

**Evaluation methods:**
- GSM8K: lm-eval, 5-shot chat, 1,319 questions, greedy decoding.
- AIME26: sgl-eval, 3 × 16 samples × 30 problems.
- NIAH-KV: RULER-style key→value needles, ~122,880 tokens, 8 concurrent users.
- Throughput: `vllm bench serve`, random prompts, `--no-enable-prefix-caching`.
- Statistics: paired McNemar (GSM8K); permutation and bootstrap (AIME26).

## 6. Technical know-how (lessons that matter for anyone reproducing this)

**Numerics and formats**
1. **NVFP4 ≠ MXFP4.** E4M3 block scales are not powers of two, so any conversion to MX formats re-rounds the weights. Only 16-bit math holds q · s exactly. Measure translation end to end with paired AIME26: weight error alone under-predicts the damage on sensitive models (M3), and over-predicts it on QAT-trained ones (Flash).
2. **ModelOpt vs compressed-tensors NVFP4** store the same codes and block scales but opposite global-scale conventions. ModelOpt's `weight_scale_2` is a decode multiplier; compressed-tensors' `weight_global_scale` is an encode scale and must be inverted. One code path serves both (`nvfp4_moe_tensors`).
3. **Determinism:** `moe_nvfp4` stage 2 accumulates with bf16 atomics, so outputs differ run to run at the 3e-3 relative level. Compare kernels against an exact fp64 reference, not run to run.

**Serving and P/D**

4. **Never set `VLLM_KV_CACHE_LAYOUT=BLHNC` with MoRIIO on MiniMax.** It silently corrupts transferred KV above the 2,048-token sparse window: GSM8K 0.000 and poisoned prefix caches. MoRIIO's default LBHNC is correct.
5. **`GPU_MEMORY_UTILIZATION` ≈ 0.6 on RDMA P/D legs.** Without GPU peer memory, MoRIIO registers the KV pool through dma-buf at a device-memory cost proportional to the pool. Higher values OOM under load; the failures can surface as Triton `hipErrorNoBinaryForGpu`.
6. **Rail matching:**
   - Same-node P/D needs `backend: xgmi`, because the fabric is rail-only (NIC i reaches only NIC i).
   - Cross-node roles must use the same GPU indices.
   - Two vLLM containers on one node fail RCCL init: put both engines in one container.
7. **Equal TP on both legs** (#67793), so TP8-prefill + TP4-decode is not possible. Scale prefill by adding prefill nodes (2P1D).
8. **SP prefill engages only for 1,024–16,384-row steps:** use `--max-num-batched-tokens 16384` (8192 ≈ 16384 > 32768 in our sweep).
9. **M3 requires Triton attention** (and `VLLM_USE_BREAKABLE_CUDAGRAPH=0`), which rejects the NVFP4 KV cache, so M3 runs FP8 KV.
10. **Check the RDMA path of a node pair before benchmarking:** one pair degraded mid-session, giving MoRIIO "timed out waiting for remote blocks" with every image.

**Evaluation**

11. **Benchmark with `--no-enable-prefix-caching`.** `vllm bench serve --dataset-name random` uses a fixed seed, so later concurrency levels re-send earlier prompts and the prefix cache inflates results, most for the arm with the larger KV pool.
12. **Thinking control is template-specific.** Flash's chat template is adaptive-only (`thinking_mode` is a no-op; use `reasoning_effort` or a `</mm:think>` assistant prefill); M3's honours `thinking_mode`.
13. **Use RULER-style key→value NIAH.** The "animal list" NIAH is invalid for these reasoning models: they copy the haystack until the token limit.
14. **Always compare paired:** McNemar on GSM8K, permutation and bootstrap on per-problem AIME26 means. Single AIME runs swing ±1.5 pp.

**Cluster operations (Crusoe)**

15. Node access is only through `srun --jobid=<hold> --overlap`, and there is one interactive session per node: long detached steps lock the node. Use short steps plus `docker run -d`.
16. Docker authz rejects `--privileged`/`--pid=host`: use numeric `--group-add 44 --group-add 992` (MAD: `DOCKER_PRIVILEGED=0`).

## 7. Code, branches and pull requests
| Item | Location | Content |
|---|---|---|
| vLLM fork branch (recipe) | [`raviguptaamd/vllm:minimax-nvfp4-native`](https://github.com/raviguptaamd/vllm/tree/minimax-nvfp4-native) @ `d1ccb6111b` | #67793 rebased · ModelOpt NVFP4 experts + unit test · glue fused decode + SP prefill for NVFP4 · pre-commit formatting. Python-only, pre-commit clean, unit test 3/3 on MI355X |
| ROCm/MAD PR | **[ROCm/MAD#348](https://github.com/ROCm/MAD/pull/348)** (ready for review), branch `raviguptaamd/MAD:minimax-nvfp4-gfx950` @ `58a48fe` | Dockerfile (nightly 44d15cc43d + #73444 + follow-up, verified build) · 2 cards (`moe.activation null` on both legs) · slurm gates · BLHNC guard · tests 179/179 + 44/44 · README results on this image |
| vLLM image branch | [`raviguptaamd/vllm:aiter-nvfp4-w4a16`](https://github.com/raviguptaamd/vllm/tree/aiter-nvfp4-w4a16) @ `cc7d343f53` | nightly + #73444 cherry-pick + follow-up (what the MAD image installs) |
| vLLM follow-up PR | **[sshlyapn/vllm_gpu#2](https://github.com/sshlyapn/vllm_gpu/pull/2)** into #73444's branch, from `raviguptaamd/vllm:aiter-nvfp4-w4a16-followup` @ `07d8e5f96f` | ModelOpt NVFP4 honors `moe.activation null` (M3 off emulation) · glue SP prefill on NVFP4 experts (bf16 rows) · unit test |
| Upstream dependency (historical) | [vllm-project/vllm#67793](https://github.com/vllm-project/vllm/pull/67793), **closed unmerged** 2026-12-11 | native NVFP4 MoE on AITER `moe_nvfp4`; kept by its author as the source of `vllm/vllm-openai-rocm:minimax-m31-flash-f3c942d2` |

### Upstream status (as of 2026-12-14)
| PR | State | Role |
|---|---|---|
| [ROCm/MAD#348](https://github.com/ROCm/MAD/pull/348) | **Open, ready for review** | this recipe (image, cards, tests, results) |
| [vllm-project/vllm#73444](https://github.com/vllm-project/vllm/pull/73444) | Open (sshlyapn) | `AiterNvFp4Experts`: AITER `moe_nvfp4` as the NVFP4 MoE oracle backend on gfx950, plus MiniMax glue fused decode; we commented with the follow-up link |
| [sshlyapn/vllm_gpu#2](https://github.com/sshlyapn/vllm_gpu/pull/2) | **Open (ours)** | follow-up into #73444: ModelOpt `moe.activation null`, glue SP prefill for NVFP4 |
| [ROCm/aiter#7606](https://github.com/ROCm/aiter/pull/7606) | Merged 2026-11-19 | `moe_nvfp4` kernel (exact NVFP4 W4A16) |
| [vllm-project/vllm#70882](https://github.com/vllm-project/vllm/pull/70882) | Merged 2026-12-08 | NVFP4 MoE framework on ROCm (Triton path) |
| [vllm-project/vllm#71808](https://github.com/vllm-project/vllm/pull/71808) | Merged 2026-12-06 | vLLM MI355X P/D recipe, pinning the #67793-built image |
| [vllm-project/vllm#71894](https://github.com/vllm-project/vllm/pull/71894) | Open | `--quantization-config.moe.activation null` (W4A16 selection), the direction suggested for NVFP4 on ROCm |
| [vllm-project/vllm#67793](https://github.com/vllm-project/vllm/pull/67793) | Closed (not merged) | superseded upstream direction |

## 8. Limitations and next steps
- **Long-prompt prefill on Flash** is bounded by the 16-bit matrix rate. A purpose-built persistent W4A16 MoE kernel (stage 1 is at 35–39% of the f16 peak today) is the remaining lever.
- **M3 cannot use the NVFP4 KV cache yet:** Triton attention rejects it.
- **`GPU_MEMORY_UTILIZATION=0.6` on P/D legs:** RDMA KV registration through dma-buf costs device memory on hosts without GPU peer memory.
- **Not upstream yet:** the recipe depends on vLLM #73444 plus our follow-up (sshlyapn/vllm_gpu#2), which are both open. Until they merge, the MAD image cherry-picks them onto a pinned nightly. #67793 was closed unmerged.
- **MAD harness run:** the release image was validated with standalone P/D launch scripts (same image, flags and topology), not through a full `madengine` / `run_xPyD_models.slurm` job. The cards' arguments are covered by `argv_assert.sh` (179/179) and the gate checks (44/44).
- **Ops:** MoRIIO P/D depends on a healthy RDMA path between the two nodes. One node pair in our cluster degraded mid-session (remote-block timeouts with every image), so check the pair before benchmarking.
- **Next:** DeepSWE (agentic coding) on this recipe.

## 9. References
- vLLM #67793 (native NVFP4 MoE on AITER); ROCm/aiter #7606 (`moe_nvfp4`)
- OCP Microscaling (MX) Formats v1.0; AMD CDNA4 ISA
- Model cards: MiniMaxAI/MiniMax-M3.1-Flash, nvidia/MiniMax-M3-NVFP4, amd/MiniMax-M3-MXFP4, amd/MiniMax-M3.1-Flash-Quark-MXFP4
- vllm-project/vllm#73444 (`AiterNvFp4Experts`), sshlyapn/vllm_gpu#2 (follow-up), vllm-project/vllm#71894 (`moe.activation null`)

## Appendix: alternatives explored (and why they are not the recipe)
| Alternative | Result | Why not chosen |
|---|---|---|
| NVFP4 → MXFP8 at load | accuracy = reference; 1.26–1.33× slower decode than native, 1.8× expert memory | memory and decode speed |
| NVFP4 → MXFP4 at load (round-to-nearest) | Flash OK (GSM8K 95.98, AIME −0.57); **M3 −2.45 pp AIME** | not NVFP4-accurate on M3; the goal is native NVFP4 |
| Calibrated (GPTQ) NVFP4 → MXFP4 | M3 AIME 85.21 (= reference), +8–28% faster than native (most at 100K prompts) | a translation, not native NVFP4; needs calibration data per model |
| AMD Quark MXFP4 checkpoints | fastest on Flash long prompts | M3 −6.6 pp AIME26 |
| Exact two-term FP6 split ("Method 2", in-kernel) | bit-exact; MoE layer 1.4–2.1× native at ≥ 16K tokens/call; +7–8% end to end | slower decode-size calls; a second weight layout per engine |
| Persistent / bf16-dequant prefill kernels | +1–8% only | `moe_nvfp4` is already the best available; a ~2× gain needs a purpose-built warp-specialized W4A16 MoE kernel |

