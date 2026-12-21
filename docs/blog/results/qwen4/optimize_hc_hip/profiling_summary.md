# Baseline profile (PHASE=baseline)
Device: MI350X gfx950, 256 CU. Profiler: rocprofv3 --kernel-trace run inside the docker image (the host-wrapped run from profile_kernel.sh produced no kernel rows; recorded in profile_output/docker_rpv3/). No HW counters.
Dispatches per combine_and_mix call: 5 (combine_norm, down GEMM wvSplitK_hf_sml, silu, up GEMM wvSplitK_hf_sml, gate_mix). Each ~3.8-4.3us, i.e. 5 x ~4us ~ 12-25us/call; wall time ~ sum of launches, per-kernel durations at launch floor.
- combine_norm 19.4%, gate_mix 19.2%, silu 17.9%, 4 wvSplitK instantiations ~40% (two GEMMs).
- Triton elementwise kernels: grid 512 threads = 2 CTAs on 256 CUs, VGPR 8-28, no scratch. GPU is not filled; work is tiny -> overhead/latency, not memory (HBM util negligible: weights 272x8192 + 8192x256 bf16 ~ 8.6MB -> ~1us at 8TB/s).
- Classification: overhead-bound (launch-count/serial-chain). Latency C1 (serial chain of 5 dependent launches) within each kernel.
Opportunities: fuse silu into the down-GEMM epilogue or up-GEMM prologue; fuse gate_mix with up GEMM epilogue; fuse combine_norm into down GEMM prologue (target 2-3 launches); split the elementwise work across more CTAs only if kept separate; the GEMMs (weights ~8.6MB) are the only real traffic, spread across >=256 CTAs.
