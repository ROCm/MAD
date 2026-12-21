## Round 1
- r1_d0 HIP 2-kernel fused decode (M<=8): verified 1.2004x (expected 1.8) - partial. m1 12.2->7.4us; ~3us per graph kernel node gives floor ~6us. M>=16 fused slower, gated to stock.
- r1_d1 wrapper graph capture: dead_end (benchmark already uses graph replay).
- r1_d2 Triton elementwise spread/epilogue merge: dead_end (at launch floor).
- Bottleneck: latency, serial k1->k2, per-M weight re-reads.
- Next: MFMA tiles for M 8..32, overlap/prefetch w_up, share weight loads across M, avoid per-CTA combine recompute.

## Round 2
- r2_d0 weight-shared MFMA 3-kernel path for M>=7: verified 1.4049x (expected 1.1). m128 stays stock; m64 1.15x.
- Insight: recompute-per-CTA is limited by per-token ALU/cross-lane reduction latency, not L2 bandwidth. 3-launch floor ~9us.
- Next: 2-launch fusion (k0 into k1m or prior layer k2m).
