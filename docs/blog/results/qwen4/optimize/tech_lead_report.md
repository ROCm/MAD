# Tech Lead Report

## Summary
Kernel: vLLM wvSplitK skinny GEMM (bf16, Qwen4-35B-A3B-FP8 decode GEMV shapes). Type: hip. Final speedup 1.00x (time-weighted, geomean, arithmetic). Rounds: 1. Budget used: 1. No patch kept.

## Round-by-round
Round 1: r1_d0 (compute) wvSplitK n=1 dispatch/config tuning per weight shape. Claimed 1.0x, verified 0, status apply_failed (no patch produced; <2% noise on every shape). No integration, no winner. Bottleneck: memory.

## Final per-case table
Equal to baseline (no change); see baseline per-case table. Baseline geomean 0.0056018 ms. Speedup 1.00 on all cases.

## Key optimizations
None.

## What didn't work
- wvSplitK cu_count/config tuning: within noise (<2%) per shape; no Python tile knobs.
- wvSplitKrc unsupported for n<10.
- LLMM1 and torch linear slower than wvSplitK (6.8/7.4us vs 4.6us).
- lm_head cu224 151.4us vs 154us is noise.

<!-- dead-ends:yaml -->
```yaml
- idea: wvSplitK n=1 Python-level dispatch/cu_count tuning
  measured: 1.0x (<2% noise)
  mechanism: no exposed tile knobs; best or within noise on every shape
- idea: wvSplitKrc for decode GEMV
  measured: not measured
  mechanism: unsupported for n<10 (Invalid size / Unsupported N)
- idea: LLMM1 / torch linear replacement
  measured: slower (6.8/7.4us vs 4.6us on lin_inqkv)
  mechanism: wvSplitK already faster
```
