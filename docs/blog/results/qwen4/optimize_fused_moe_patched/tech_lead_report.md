# Tech Lead Report

## Summary
Kernel: vLLM fused_moe (Triton, E=256, N=512, fp8 block128, MI350X). Type: triton (config JSON). Workload-aligned weighting is a regime prior.
Headline time-weighted speedup 1.0709x; unweighted geomean 1.0822x; arithmetic 1.0849x. Rounds: 1. Budget used: 1 direction.

## Round 1
- r1_d0 (compute): tuned MI350X fused_moe config JSON. Claimed 1.0831, verified 1.0822. Success. Small tiles (BM16, BN32, num_warps=2) at low M, num_stages 1-2 at M>=8, BK=128.
- Integrate: none (single direction). Winner: r1_d0 (1.0822). Bottleneck shift: now latency / dispatch (non-GEMM kernels over half the call, 8 dispatches).

## Final per-case
| case | base ms | opt ms | speedup | weight |
|---|---|---|---|---|
| m1 | 0.029484 | 0.023766 | 1.2406 | 0.2359 |
| m2 | 0.032852 | 0.027843 | 1.1799 | 0.1314 |
| m4 | 0.035236 | 0.033208 | 1.0611 | 0.1409 |
| m8 | 0.047822 | 0.046484 | 1.0288 | 0.1913 |
| m16 | 0.072233 | 0.070114 | 1.0302 | 0.2889 |
| m32 | 0.120455 | 0.115677 | 1.0413 | 0.2409 |
| m64 | 0.149163 | 0.149262 | 0.9993 | 0.2983 |
| m128 | 0.178823 | 0.162874 | 1.0979 | 0.1788 |

Geomean 1.0822, arithmetic 1.0849, weighted 1.0709.

## Key optimizations
Tuned config JSON: m1 +25%, m2 +18%, m128 +10%.

## What didn't work
Config-only tuning cannot reach non-GEMM paths (quant, fill, silu, moe_sum); m4-m64 gains are within the 3% noise band. matrix_instr_nonkdim=16 not swept (open, not closed). Round 2 (dispatch collapse/fusion) was not run.
