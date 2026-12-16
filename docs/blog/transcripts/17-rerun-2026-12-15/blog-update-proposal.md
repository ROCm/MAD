# Proposed blog updates from the 2026-12-15 rerun (tiers 1-3; tier 4 ran 2026-12-16 UTC)

Nothing in `hands-on-mad-world-action-models.md` has changed yet. This file is the proposal for review.

Version record for the rerun: MAD `bd4fe04` (merged with upstream develop `0bd36fd`); host madengine 2.4.0 (pin is 2.3.0); Claude Code 2.1.316; base image in the rerun's `perf.csv` ends `227e834...`, the post cites `a223aee...`. Run on the same node, GPUs shared with other tenants during parts of the run.

## Keep as is (rerun agrees)

| Item | Post | Rerun |
|---|---|---|
| Latency medians (eager, compile, GEAK) | 225.90, 90.26, 24.85 ms | Within the post's spreads (tier 2) |
| `_fw_skmm_kernel` dispatch count | 58,680 | 58,680 |
| Smoke success_rate eager / GEAK@2 | 0.925 / 1.000 | 0.925 / 1.000 |
| TunableOp verdict | not kept | not kept |
| GEAK env edit verdict | not kept | not kept |
| Rollouts | figures, 4 tasks | 8/8 episodes succeeded (figures kept; new copies in `rerun-figures/`) |

## Change or flag (verdict or number differs)

1. **CPU pinning, eager (most important).** Post: pinning clears the rule for eager (226.91/224.45 unpinned, 218.41/216.62 pinned, 3.6% gain, kept). Rerun (t3-05, 2 runs per arm): eager 219.03 → 219.97 ms, +0.4%, rejected. Compile and GEAK: noise in both. Proposal: state both results, and say the eager gain was not reproduced with 2 runs per arm; keep the post's 3-round numbers as the first run. Do not claim it as settled. Needs your decision.
2. **TunableOp numbers.** Post: tuning run 24.81 ms; candidates 24.87, 24.52 ms; candidate 0.7% under baseline, inside a 2.95% spread, not kept. Rerun (t3-04): baseline 24.42 ms median; candidate 25.07 ms median, 2.7% slower, inside a 3.0% spread, not kept. Proposal: keep the verdict, add the rerun numbers next to the post's.
3. **GEAK env edit.** Post: 24.69 → 24.55 ms, 0.6% gain, 5.1% spread, not kept. Rerun (t3-06, 4 pairs): 24.58 → 24.78 ms, +0.8% slower, 2.1% spread, not kept. Proposal: keep the verdict, add the rerun as a second row.
4. **Eager dispatch (warm).** Rerun t3-01 reports a warm eager run at 245 ms against 225.9 ms in the post's table. Not yet checked whether that run was profiled (likely, since it is a dispatch capture). Proposal: check the run's `tools` before any change.
5. **Dispatch top-kernel list.** Rerun shows `at::native FillFunctor<int>` at about 9.5–10.4% of GPU time, and 393,504–394,672 total dispatches (post's top five does not include it). Proposal: one sentence noting it, once the number is checked on a clean warm capture.
6. **Thread trace (static instruction counts).** Rerun 298/347; post 240/289. Proposal: update the counts, or note the different compile, after checking the code object is the same variant.
7. **Eager operator profile (t2-03).** Rerun failed (no trace; the dynolog trigger missed the window). The post's text describes a successful 2-second window after a 25-second warm-up. Proposal: keep the post's result, and add a short note that the rerun did not reproduce it. Repair (longer warm-up) only after a clean rerun.
8. **PC sampling (t3-02).** Rerun sampled `triton_mm` because the cache was cold. The post's 67% wait figure came from a warm run. Proposal: keep the post's numbers, and add the warm-first order to the repair note.
9. **`mad-tune-search` plan (t1-05).** Rerun plan proposed `FAM_HIP_GRAPH=1`, which is probably a no-op. The post says the plan proposed fewer denoising steps. Plan output varies run to run. Proposal: note the variation and that the lever was not measured.
10. **Sweep geak cell (t3-07).** The workflow reported an earlier run's 24.7136 ms, not a new run. Proposal: do not use the rerun's geak value in the post; keep the post's numbers.
11. **CAE latency (t3-11).** Rerun 68.23 ms, single run, no spread. Proposal: add only as a one-run check, labeled.

## Tier 4, run on a free node (2026-12-16 03:59–04:52 UTC)

The 2026-12-15 attempt stayed blocked: headless permissions, then a GEAK pin (temporary workflow copy at `f7b34a2`), then other tenants holding every GPU at 97–98% VRAM. A profile from that attempt had `_fw_skmm_kernel` at 12.9–14.5% of GPU time, bandwidth-bound at about 28% of peak.

On a free node the same night, two execute attempts:

1. Profile only. Baseline samples 25.1345 and 25.0148 ms (median 25.07 ms, spread 0.48%). `_fw_skmm_kernel` 13.9% of GPU time, bandwidth-bound at 28.3% of peak bandwidth and 2.2% of peak MFMA. GEAK did not start: the Workflow tool rejected `/home/ysha/Public/GEAK/kernel_workflow/kernel_workflow.js` because it is outside the repo. Transcript `outputs/t4-04-optimize-execute-foreground.txt`.
2. After `geak-run.sh` passes the GEAK checkout, the kernel tree, and the eval directory with `--add-dir`. Budget 1 spent. GEAK reported speedup 1.0 and geomean 1.0, `workload_aligned=false`, and no patch (a 0-byte `final_patch.diff` appeared after the helper had already reported it missing). Kernel test and four-sample gate not run. Baseline median 24.55 ms over 2 runs, spread 0.19%. Warm run 25.08 ms. Profiled run 30.69 ms under rocprofv3. `_fw_skmm_kernel` 12.7% of GPU time, 58,680 dispatches. Patched tree not kept. Transcript `outputs/t4-05-optimize-retry.json`.

The post's optimize table is unchanged. A paragraph after the execute prompt records both attempts. The table's verdicts stand.

## Suggested edit, if you approve

- Add a short "Rerun, 2026-12-15" note under the setup section with the version record and the link to transcript 17.
- Fix the pinning sentence (item 1) and add the rerun numbers to items 2–3.
- Add the one-sentence flags for items 4–8, and the single-run label for item 11.
- Leave the headline latency and smoke numbers as they are.

## Repairs still open

- Eager operator profile (item 7), with a longer warm-up, rerun on a free GPU.
- PC sampling after a warm run (item 8).
- Sweep geak cell re-run (item 10).
- Tier 4 `mad-optimize` ran. GEAK spent the budget and kept no patch, so the model's latency gate was not reached. A later budget would need a workload-aligned kernel test before another execute.
