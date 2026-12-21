# Baseline profiling: HC combine_and_mix (gfx950 MI350X)
Profiler: host rocprofv3 saw no kernels through docker (degraded to benchmark-only); re-ran rocprofv3 --kernel-trace --stats inside the container. No counters (SoL/VALU/HBM) available.
Per call 5 launches. Triton kernels combine_norm/silu/gate_mix each ~4.3-4.5us avg (~53% of kernel time together); two GEMMs the rest.
Per-call latency 12-25us (graph replay) is near the sum of ~5 tiny launches (~2.4-4.4us each) -> overhead/launch-bound; m1..m32 latencies are nearly flat (12-17us) despite 32x size growth.
Opportunities: fuse silu+up GEMM+gate_mix (K=256) ; fuse combine_norm into down GEMV; single megakernel for M<=32; keep stock for M>=64.
