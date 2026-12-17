# Insight log (round 1)
- r1_d0 tuned fused_moe JSON (compute): expected 1.15, verified 1.0822 (weighted 1.072). Gains at m1 +25%, m2 +18%, m128 +10%; m4-m64 within noise.
- Small tiles (BM16, BN32, 2 warps) win at low M; stages 1-2 beat 3 at M>=8; BK fixed 128; matrix_instr_nonkdim 16 not swept.
- Bottleneck now: non-GEMM kernels (quant, fill, silu, moe_sum), 8 dispatches.
- Next: dispatch collapse/fusion; tune M>=4 further.
