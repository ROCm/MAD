# Insight log (round 1)
- r1_d0 dead_end: fused hc_silu+up GEMM+gate_mix in Triton ~2% (noise), m1/m2 slower; tl.dot min tile 16 -> only 128 programs, serial per-program chain > 4us launch saved.
- r1_d1 dead_end: fusing combine_norm into down GEMV; Triton cross-block atomics/counter cost ~6us vs ~2.5us stock combine_norm.
- r1_d2 no_improvement: dispatch collapse; only m8 down GEMM -1.4us (<0.6%); kernels at launch floor.
Next: fuse hc_silu into down GEMM epilogue / up GEMM A-load, FMA GEMV for M=1, split-K epilogue for gate_mix.
