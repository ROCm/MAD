# Result files behind the blog posts

| Dataset | Date | Host | Where | Used for |
|---|---|---|---|---|
| Nov 5 run (r6) | 2026-11-05 | `smci350-rck-g03-b06-40` | `r6/` | The post's reference numbers: latency rounds, pinning, dispatch rank, kernel card, assembly, thread trace, PC sampling, smokes. Run log: `../transcripts/16-rerun-r6-2026-11-05.txt` |
| Dec rerun | 2026-12-15 | `smci350-rck-g03-b06-40`, shared | `perf_rerun_*.csv`, `../transcripts/17-rerun-2026-12-15/` | Replication of the prompts in the post: latency medians, TunableOp, GEAK env edit, pinning, smokes, rollouts, CAE |
| Dec 16 capture (r7) | 2026-12-16 | `smci350-rck-g03-b07-03`, free node | `r7-2026-12-16/` | The `mad-optimize` execute run: warm dispatch rank, kernel card, assembly summary, clean baselines |
| Qwen4 (Dec 16) | 2026-12-16 | `smci350-rck-g03-b07-03` | `qwen4/` | The Qwen4-35B-A3B draft: `gate/` (three baseline and two AITER runs, `gate.py` applies the keep rule), `profile/` (rocprofv3 dispatch rank), the first madengine run (`serving_fp8_tp1_c1.csv`, `perf_madengine_fp8_tp1_c1.csv`), `accuracy_*_gsm8k*.log` (lm-eval gsm8k: base, AITER, base rerun after the registry fix, and tuned `fused_moe` config), `tune/` (the first `mad-tune-search` execute, refused by the label bug) and `tune_rerun/` (the rerun after the fix; each has the CSVs and a `gate_e2el.py` that recomputes the verdict), `optimize/` (the `mad-optimize` rerun on `wvSplitK`: kernel rank and card, GEAK report, empty patch, workflow record), `optimize_fused_moe/` (the first `--kernel fused_moe_kernel` run: kernel rank, card, asm summary, workflow record), `optimize_fused_moe_patched/` (the fresh run that kept the tuned MoE config: kernel card, GEAK report, `final_patch.diff`, the accumulating CSVs the workflow read, and `il_*.csv`, the interleaved baseline/patched check that the draft uses). Plan-mode and execute transcripts: `../transcripts/18-qwen4-2026-12-16/` |

Older files, kept for history and not cited by the post:

- `perf_fam_latency.csv` and `../figures/numbers.json` come from the 2026-11-02 run (`make_figures.py` writes `numbers.json`).
  The current post no longer cites that run.

The current post's figures are written by `../figures/make_figures_2026-12.py` from `r6/`, `r7-2026-12-16/`, and the values in
`../transcripts/17-rerun-2026-12-15/`.
