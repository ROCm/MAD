# Insight log (round 1)
- r1_d0 wvSplitK n=1 tuning: dead-end (expected 1.1x, verified 0, apply_failed, no patch).
- wvSplitK cu_count=256 best or within noise (<2%) on all shapes; wvSplitKrc unsupported for n<10; LLMM1/torch linear slower (lin_inqkv 6.8/7.4us vs 4.6us); lm_head 151.4us@cu224 vs 154us (noise).
- No ytile/sml/med/big knob exposed to Python; further gains need csrc changes.
