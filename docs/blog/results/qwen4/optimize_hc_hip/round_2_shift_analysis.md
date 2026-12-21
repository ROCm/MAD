# Round 2 re-profile (new best: r2_d0, MFMA weight-shared 3-kernel path for M>=7, fused 2-kernel for M<=6)
Device: MI350X gfx950, 256 CU. Profiler: rocprofv3 --kernel-trace in docker (profile_output_r2/docker_rpv3); no HW counters. --profile harness covers only m1,m2 (fused path), so MFMA kernels (k0/k1m/k2m) are not in the trace.
m1/m2 dispatch unchanged: k1<1,4,true> 4528ns (24%), k1<1,2,true> 4347ns (23%), k2<1> 4206ns (45%); 2 launches/call.
Benchmark us: m1 6.58 (was 7.47), m2 7.62 (8.59), m4 9.85 (11.5), m8 11.4 (15.1), m16 12.8 (16.7), m32 14.3 (17.1), m64 20.3 (23.2), m128 25.3 (stock). Weighted total 0.3137 ms (was 0.373; baseline ~0.44).
BEFORE: M 7..32 grew with M due to per-M weight re-reads. AFTER: weight-shared MFMA tiles cut m8 -25%, m16 -23%; M scaling flattened. Still latency-bound: serial 2-3 kernel chain, each graph node ~3-4us floor; m1 floor ~6us.
Next: collapse k1->k2 (persistent/PDL-like), cut 3-kernel MFMA path to 2, m64 still near stock (gate), m128 stock.
