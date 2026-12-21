# Tech Lead Report: hc fusion (Qwen4-35B-A3B FP8, vLLM)

## Summary
Kernel: hc fused path (3 Triton kernels around library skinny GEMMs). Type: triton/e2e. Final speedup: 1.00x
(time-weighted 1.00x, geomean 1.00x, arithmetic 1.00x). Rounds: 1. Budget used: 3 directions. No winner; final patch empty.

## Round-by-round
Round 1:
- r1_d0 (algorithm): fuse hc_silu + up GEMM (K=256,N=8192) + gate_mix. ~2% (noise), m1/m2 slower. Failed: too few programs (~128), serial chain exceeds ~4us launch saved.
- r1_d1 (algorithm): fuse combine_norm into down GEMV. 0.9x. Failed: atomic/counter sync ~6us vs 2.5us stock.
- r1_d2 (host_runtime): dispatch collapse. ~1.0x. Failed: kernels already at launch floor, <0.6% headroom.
Integrate: none. Winner: none. Bottleneck: overhead (launch floor plus inter-kernel gaps).

## Final per-case table (baseline ms = optimized ms, speedup 1.0)
m1 0.01194 (count 8), m2 0.0132 (4), m4 0.01624 (4), m8 0.017594 (4), m16 0.01647 (4), m32 0.01706 (2), m64 0.023074 (2), m128 0.025236 (1).
Baseline geomean 0.017117 ms. Weights are regime priors.

## Key optimizations applied
None kept.

## What didn't work
See round entries above. Suggested next: fuse only hc_silu into down GEMM epilogue, or FMA GEMV for M=1 with finer grid; avoid cross-block atomics.

<!-- dead-ends:yaml -->
```yaml
- idea: fuse hc_silu + up GEMM + gate_mix in one Triton kernel (M<=32)
  measured: ~1.00x
  mechanism: only ~128 programs with tl.dot min tile 16; serial chain costs more than launch saved
- idea: fuse combine_norm into down GEMV via atomics/last-block tail
  measured: 0.9x
  mechanism: cross-block sync ~6us vs ~2.5us stock combine_norm
- idea: dispatch collapse / launch-floor attack at call site
  measured: ~1.00x
  mechanism: per-GEMM replay already near floor; <0.6% weighted headroom
```
