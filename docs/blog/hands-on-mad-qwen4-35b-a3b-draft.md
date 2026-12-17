# Hands-on MAD skills, agents, and workflows: Qwen4-35B-A3B

> **Draft.** All measurements were taken on 2026-12-16 and 2026-12-17 on one AMD Instinct MI350X (gfx950) and trace to raw files under `docs/blog/results/qwen4/`.

MAD (Model Automation and Dashboarding) is AMD's catalog of AI workloads and the `madengine` CLI that builds and runs them on Instinct GPUs. MAD's agent layer packages the benchmark, profile, tune, and report loop into **skills, subagents, and workflows** driven by plain prompts in Claude Code (and Cursor/Codex for skills).

This post explains why the agent layer exists, what it contains, how it works, and then walks through one end-to-end hands-on example — **Qwen4-35B-A3B-FP8** served by vLLM on one MI350X — with copy-pasteable Claude Code prompts for every step.

## Key takeaways

- **Minimal glue for a new model:** Qwen4-35B-A3B-FP8 needed three entries in `scripts/vllm/models.json` (BF16 serving, FP8 serving, FP8 gsm8k accuracy), two YAML config entries, and one Dockerfile pinning a vLLM nightly that registers `Qwen4MoeForConditionalGeneration`. No run script changed.
- **Steady baseline (concurrency 1, 1024 in / 1024 out):** median TPOT **5.26 ms** (0.11% spread over 3 runs), TTFT **74.3 ms**, E2EL **5,454 ms**.
- **Two optimizations passed the keep gate, with different trade-offs:**
  - **`mad-tune-search` (`VLLM_ROCM_USE_AITER=1`):** cut E2EL by **18.57%** (TPOT **5.26 → 4.26 ms**, −19.1%), at a **+19.0%** TTFT cost (**74.3 → 88.4 ms**).
  - **`mad-optimize --kernel fused_moe_kernel` (GEAK):** generated the missing MI350X Triton launch-config JSON (`E=256, N=512`), cutting E2EL by **6.23%** (TPOT **5.27 → 4.93 ms**) in an interleaved check while keeping TTFT flat (**75.7 → 76.2 ms**).
- **Accuracy on 5-shot gsm8k stayed within 1 standard error** across all three configs: Baseline (`0.8666` / `0.8643 ± 0.0094`), AITER (`0.8643 ± 0.0094`), and GEAK MoE JSON (`0.8575 ± 0.0096`).
- **Real harness bugs caught and fixed along the way:** exact-string metric-label comparison in the workflow gate, zombie-process polling in the accuracy runner, and stale-row accumulation in `-o` CSVs (`4892740`, `38fd4b8`).

---

## 1. Motivation

GPU performance tuning is a loop — build, benchmark, profile, change one lever, re-measure, and decide whether the gain is real. The traps are quiet: jobs exit 0 and print plausible numbers. On Qwen4-35B-A3B alone, we hit six:

| Trap | What happened on Qwen4-35B-A3B | Step |
|---|---|---|
| Base image predates the model | MAD's default `pyt_vllm` (v0.33.0) lacked `Qwen4MoeForConditionalGeneration` | 4.1 |
| User mount collides with harness | Mounting the HF cache at `/myworkspace` failed (`Duplicate mount point`) | 4.1 |
| Full-run profile includes start-up | 15.1 M dispatches included server warm-up and HIP-graph capture | 4.3 |
| Faster median regresses another metric | AITER cut TPOT 19.1% while raising TTFT 19.0% | 4.4 |
| Valid-looking plan cannot execute | `mad-tune-search` proposed `--max-num-batched-tokens`, rejected by `run.sh` | 4.4 |
| Accumulating `-o` CSVs leak stale rows | `mad-optimize` read Dec 16 baseline rows (6.35% reported vs. 6.23% interleaved) | 4.5 |

MAD's agent layer puts the guardrails in code and contracts — a one-line `performance:` contract, one profiler depth per run, a deterministic keep gate, a host-wide GPU lock, and a read-only reporting agent — so the LLM handles reading and proposing while the harness enforces bookkeeping.

**Why Qwen4-35B-A3B.** It was new to MAD (nothing pre-tuned) and mixes 30 linear-attention layers, 10 Triton sparse-attention layers, and 256 routed experts (8 active per token, FP8 128×128 block-wise, ~57 GB), spreading GPU time across several kernel families. All runs here are single-GPU MI350X, TP 1, concurrency 1 (decode-latency regime).

---

## 2. What MAD skills are

MAD's agent layer has three pieces over `madengine` (one Docker build/run per model, parsing `performance: <value> <unit>` into `perf.csv`):

- **Skills** (`.claude/skills/`, linked into `.agents/skills/` for Codex; Cursor reads both): `SKILL.md` procedures. Skills that build, run GPUs, or write files are **explicit-only** (`/name` in Claude Code/Cursor, `$name` in Codex); read-only skills (`mad-report`, `mad-validate-model`) and Numeric Doctor (`mad-debug-numeric`) are **automatic**.
- **Subagents** (`.claude/agents/`, plus generated `.codex/agents/*.toml`): `mad-benchmark-runner` (builds/runs `madengine`), `mad-tuner` (measure-change-measure loop), and `mad-perf-analyst` (strictly read-only).
- **Workflows** (`.claude/workflows/`, Claude Code runtime): multi-phase scripts (`mad-benchmark-sweep`, `mad-tune-search`, `mad-optimize`) that plan by default and compute keep/drop decisions in deterministic code.

![MAD's agent layer: skills on the left fork to subagents or run in the main session; workflows on the right fan out across models or candidates; all share mad-run.sh and madengine.](figures/mad-overview.svg)

| Piece | Type | Role on Qwen4-35B-A3B |
|---|---|---|
| `/mad-add-model`, `mad-validate-model` | Skills | Register entries, pin vLLM nightly Dockerfile, lint registries GPU-free (4.1) |
| `/mad-benchmark`, `mad-report` | Skills | Run clean serving & gsm8k benchmarks behind GPU lock; summarize CSVs (4.2, 4.6) |
| `/mad-profile` | Skill | Step down operator → dispatch → kernel → assembly profiling depths (4.3) |
| `mad-tune-search` | Workflow | Profile + propose/evaluate tuning levers against the deterministic gate (4.4) |
| `mad-optimize` | Workflow | Profile target kernel + run GEAK `kernel_workflow`; keep only if gate passes (4.5) |
| `mad-debug-numeric` | Skill | Numeric Doctor for NaN/Inf/wrong-value bugs (not triggered on Qwen4; 4.6) |

*(Additional catalog skills: `mad-generate-dockerfile`, `primus-projection`, `mad-validate-examples`. All `mad-*` skills ship `skill-card.md` and `evals/` for the AMD skills catalog, [PR #378](https://github.com/amd/skills/pull/378).)*

---

## 3. How it works

![Top: a skill runs preflight, forks to a subagent, detaches behind the GPU lock, and writes perf.csv. Bottom: a workflow takes JSON args, plans by default, and executes only with execute: true.](figures/qwen4-request-flow.svg)

- **Pre-flight & GPU lock:** Every GPU skill runs `.claude/skills/mad-common/preflight.sh` (checks `madengine` and repo root; never installs anything) and launches jobs via `mad-run.sh start` / `wait` behind `/tmp/mad-gpu.lock`, avoiding 10-minute tool timeouts and GPU contention.
- **One profiling depth per run:** `rocm_trace_lite` and `rocprofv3_*` never share a run. For HIP-graph workloads like vLLM, `kernel-tools.py context --mode dispatch` (a `rocprofv3` kernel trace) replaces `rocm_trace_lite`. Deeper rungs run `rocprofv3` multi-pass counters (`kernel-tools.py card` → roofline bound, registers, LDS, occupancy) and `kernel-tools.py asm` (GPU-free). Profiled timings are diagnostic evidence, never benchmark scores.
- **Deterministic keep gate:** `mad-tune-search` and `mad-optimize` measure clean runs (profiler off) and keep a change only if **both sides have ≥ 2 samples**, **median improves** (lower wins for latency), and **improvement > max(baseline spread, candidate spread, 1% floor)**. In `mad-optimize`, GEAK runs in its own headless `claude -p` session (`geak-run.sh`), and the full-model gate — not GEAK's microbenchmark geomean — decides.

---

## 4. Hands-on example: Qwen4-35B-A3B-FP8 on one MI350X

![Six hands-on steps on Qwen4-35B-A3B-FP8, from registration and baseline benchmarking to executed workflows and gsm8k accuracy.](figures/qwen4-roadmap.svg)

Every step below includes a **Claude Code prompt** you can paste directly at the repo root (adjust `/home/ysha/qwen4_cache` and `/home/ysha/qwen4_src/vllm` to your host paths). Validation (4.1) and both executed workflows (4.4, 4.5) ran directly in headless Claude Code sessions (`docs/blog/transcripts/18-qwen4-2026-12-16/`); the standalone benchmark, dispatch profile, and gsm8k runs used the exact same `mad-run.sh` / `kernel-tools.py` / `madengine` commands that the skill prompts below invoke.

### 4.1 Register and validate the model

MAD's `scripts/vllm/run.sh` already serves and benchmarks vLLM models from YAML configs. We added three entries in `scripts/vllm/models.json` (`pyt_vllm_qwen4-35b-a3b`, `pyt_vllm_qwen4-35b-a3b_fp8`, and `pyt_vllm_qwen4-35b-a3b_fp8_gsm8k` pointing to `configs/qwen4_accuracy.yaml`), one serving row in `configs/extended.yaml` (`tp: 1, inp: 1024, out: 1024, max_concurrency: 1`), and `docker/pyt_vllm_qwen4.ubuntu.amd.Dockerfile` pinning vLLM nightly `44d15cc43d` (`vLLM 0.35.0rc1`, `torch 2.14.0+rocm10.1.0`, digest `sha256:ea5b6b68…`) because stock v0.33.0 lacks `Qwen4MoeForConditionalGeneration`.

Mount your offline Hugging Face cache at `/hfcache` — **not** `/myworkspace`, which collides with `madengine`'s internal mount.

**Claude Code prompt (GPU-free validation):**

```text
/mad-validate-model pyt_vllm_qwen4-35b-a3b_fp8
```

**Observed result:** Passed GPU-free (`Validated 1 model(s) from 23 models.json file(s)`), no image built and no GPU touched.

### 4.2 Baseline benchmark (3 clean runs)

**Claude Code prompt:**

```text
/mad-benchmark pyt_vllm_qwen4-35b-a3b_fp8
Run 3 clean repeats on GPU 0 using --additional-context
'{"docker_gpus":"0","docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub","HF_HUB_OFFLINE":"1"}}'
and summarize median TPOT, TTFT, E2EL, and output tok/s.
```

| Run | Median TPOT (ms) | Median TTFT (ms) | Median E2EL (ms) | Output tok/s |
|---|---|---|---|---|
| 1 / 2 / 3 | 5.259 / 5.253 / 5.258 | 74.26 / 75.73 / 73.86 | 5455.2 / 5449.6 / 5453.7 | 186.10 / 186.27 / 186.14 |
| **Median (spread)** | **5.258 (0.11%)** | **74.26** | **5453.7** | **186.14** |

Raw files: `results/qwen4/gate/base_r{1,2,3}.csv`.

### 4.3 Dispatch profile on a HIP-graph server

**Claude Code prompt:**

```text
/mad-profile pyt_vllm_qwen4-35b-a3b_fp8 --depth dispatch
Use rocprofv3 kernel trace (kernel-tools.py context --mode dispatch) on GPU 0 with the same /hfcache offline context, then rank the top kernels.
```

![Share of GPU kernel time for the top eight kernels in one rocprofv3 dispatch capture of Qwen4-35B-A3B-FP8 on MI350X.](figures/qwen4-kernel-share.svg)

Across **15.1 M dispatches** (86.8 s kernel time, including start-up and graph capture; profiled TPOT 6.98 ms — diagnostic evidence only):

- **`wvSplitK_hf_sml_*` (15.9% + 11.9% = 27.8%):** skinny BF16 GEMMs for batch-1 decode (unquantized GDN/attention/shared-expert/router linears).
- **`fused_moe_kernel` (11.1%, 11.6 µs/launch):** Triton FP8 block-wise MoE kernel. At start-up vLLM warns: `Config file not found at …/E=256,N=512,device_name=AMD_Instinct_MI350X,dtype=fp8_w8a8,block_shape=[128,128].json — Using default MoE config`.

### 4.4 Tuning with `mad-tune-search` (plan → execute)

Always plan first (`"execute": false`) to catch invalid flags or missing metrics before spending GPU time; then pass `"execute": true`.

**Claude Code prompt (execute mode):**

```text
Run the mad-tune-search workflow in the foreground using the Workflow tool
(scriptPath: ".claude/workflows/mad-tune-search.js") with JSON args:
{"tag":"pyt_vllm_qwen4-35b-a3b_fp8","target":"latency","depth":"dispatch","repeats":2,"candidates":2,"execute":true,"additionalContext":{"docker_gpus":"0","docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub","HF_HUB_OFFLINE":"1"}}}
Report baseline and candidate medians, spreads, metric chosen, and gate verdicts.
```

- **First run caught a workflow bug:** `VLLM_ROCM_USE_AITER=1` cut E2EL by **18.59%** (5462.6 → 4446.9 ms), but `gate()` rejected it because baseline reported `"median_e2el (ms)"` and candidate reported `"median_e2el (ms, lower is better)"`. We fixed `gate()` in `mad-tune-search.js` and `mad-optimize.js` to compare `(metric, unit)` (`4892740`, 53 unit tests passing) and reran.
- **Rerun result:** `c1-aiter-moe` (`VLLM_ROCM_USE_AITER=1`, `_MOE=1`) passed the gate at **−18.57% E2EL** (5455.7 → 4442.4 ms, spreads 0.60% / 0.16%); `c2` (`--max-num-batched-tokens`) errored cleanly because `run.sh` rejects that flag.
- **The hidden trade-off:** In our alternating 5-run check (`results/qwen4/gate/`), AITER cut TPOT **19.1%** (5.26 → 4.26 ms) while raising TTFT **19.0%** (74.3 → 88.4 ms). The single-metric gate passed; a human still has to judge the prefill trade-off.

### 4.5 Kernel optimization with `mad-optimize` (GEAK)

Because vLLM's Python package lives inside the Docker image, copy it once to `/home/ysha/qwen4_src/vllm` so GEAK has an editable host tree to mount over `/usr/local/lib/python3.14/dist-packages/vllm`.

1. **Default `#1` kernel (`wvSplitK_hf_sml_*`, 17.2%):** Honest null result. `wvSplitK` is compiled C++ HIP in vLLM `csrc`, not in the Python tree. GEAK (budget 1) tried Python-level dispatch/CU-count tuning, stayed within 2% noise, and wrote an empty diff.
2. **Targeting an editable Triton kernel (`--kernel fused_moe_kernel`, 12.0%):** We added `--kernel` to `mad-optimize.js` (`e9c2257`) so the workflow can target an editable kernel in the mounted tree.

**Claude Code prompt (targeting `fused_moe_kernel`):**

```text
Run the mad-optimize workflow in the foreground using the Workflow tool
(scriptPath: ".claude/workflows/mad-optimize.js") with JSON args:
{"tag":"pyt_vllm_qwen4-35b-a3b_fp8","kernel":"fused_moe_kernel","budget":1,"repeats":2,"execute":true,"kernelPath":"/home/ysha/qwen4_src/vllm","mount":"/usr/local/lib/python3.14/dist-packages/vllm=/home/ysha/qwen4_src/vllm","additionalContext":{"docker_gpus":"0","docker_mounts":{"/hfcache":"/home/ysha/qwen4_cache"},"docker_env_vars":{"HF_HUB_CACHE":"/hfcache/hub","HF_HUB_OFFLINE":"1"}}}
Report target kernel, GEAK diff, and gate verdict. Do not keep a patch that fails the gate.
```

*(For headless `claude -p` runs, set `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` so the 5-pass, ~2.5-hour counter run is not cut off at 10 minutes.)*

- **What GEAK kept:** Instead of rewriting Triton code, GEAK generated the exact missing MI350X launch-config file (`model_executor/layers/fused_moe/configs/E=256,N=512,device_name=AMD_Instinct_MI350X,dtype=fp8_w8a8,block_shape=[128,128].json`, batch sizes 1–4096; microbenchmark geomean 1.0789×). Patched logs confirmed `Using configuration from …E=256,N=512,…json`.
- **Stale-CSV bug caught & interleaved check:** The workflow initially reported −6.35% using stale Dec 16 baseline rows from accumulating `-o` CSVs. We fixed both workflows to timestamp scored CSVs per run (`38fd4b8`) and verified with a clean 4-run **interleaved** check (`results/qwen4/optimize_fused_moe_patched/il_*.csv`): E2EL dropped **5464.3 → 5123.9 ms (−6.23%, PASS)**, TPOT dropped **5.27 → 4.93 ms (−6.35%)**, and TTFT stayed flat (**75.7 → 76.2 ms**).

![End-to-end latency before and after for both executed workflows: mad-tune-search (-18.57% with AITER) and mad-optimize --kernel fused_moe_kernel (-6.23% with GEAK MoE JSON).](figures/qwen4-e2el-workflows.svg)

### 4.6 Accuracy check on 5-shot gsm8k

**Claude Code prompt:**

```text
/mad-benchmark vllm/pyt_vllm_qwen4-35b-a3b_fp8_gsm8k
Run once with default config, once with VLLM_ROCM_USE_AITER=1, and once with /home/ysha/qwen4_src/vllm mounted over /usr/local/lib/python3.14/dist-packages/vllm. Report flexible-extract and strict-match scores.
```

| Configuration | MoE backend / config | Flexible-extract | Strict-match |
|---|---|---|---|
| Baseline (run 1 / rerun) | `TritonExperts` (default) | `0.8666` / `0.8643 ± 0.0094` | `0.8832 ± 0.0088` / `0.8779 ± 0.0090` |
| AITER on | `AiterFp8BlockExperts` | `0.8643 ± 0.0094` | `0.8795 ± 0.0090` |
| GEAK-tuned MoE | `TritonExperts` (`E=256,N=512` JSON) | `0.8575 ± 0.0096` | `0.8757 ± 0.0091` |

![5-shot gsm8k exact-match scores (flexible-extract and strict-match) with ±1 SE error bars across all four runs.](figures/qwen4-accuracy-gsm8k.svg)

All three configurations fall within one standard error of baseline (the default itself shifted by 0.0023 between runs). No Qwen4 run produced NaN, Inf, or garbage outputs, so Numeric Doctor (`mad-debug-numeric`) was not needed.

### 4.7 Summary, trade-offs, and reproducibility

| Configuration | Median TPOT (ms) | Median TTFT (ms) | Median E2EL (ms) | gsm8k (flex) | Found via |
|---|---|---|---|---|---|
| Baseline | 5.26 | 74.3 | 5453.7 | `0.8666` / `0.8643` | 4.2 (`/mad-benchmark`) |
| GEAK MoE JSON | 4.93 (−6.4%) | 76.2 (flat) | 5123.9 (−6.2%) | `0.8575 ± 0.0096` | 4.5 (`mad-optimize --kernel fused_moe_kernel`) |
| `VLLM_ROCM_USE_AITER=1` | 4.26 (−19.1%) | 88.4 (+19.0%) | 4442.4 (−18.6%) | `0.8643 ± 0.0094` | 4.4 (`mad-tune-search`) |

![Decode latency (TPOT) vs time to first token (TTFT) across all three Qwen4 configurations. Lower-left is better.](figures/qwen4-summary-tradeoff.svg)

**Limits:** single MI350X (gfx950), TP 1, concurrency 1 (`n=2` candidate repeats); BF16 checkpoint, higher concurrency, thread trace (`--att`), MTP (`Qwen4ExpMTP`), and C++ `wvSplitK` edits were not run. Upstream NVIDIA-specific recipe options (NVFP4 KV cache, `VLLM_USE_RUST_FRONTEND`) were not needed.

**Environment:** Host `smci350-rck-g03-b07-03`, GPU 0 of 8 (MI350X, gfx950); image `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`vLLM 0.35.0rc1`, `torch 2.14.0+rocm10.1.0`, Python 3.14, Triton `3.8.0`, `amd-aiter 0.1.31.post1`, `madengine 2.4.0.post211`); weights `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a8503…`). All raw CSVs, logs, workflow records, diffs, and transcripts live under `docs/blog/results/qwen4/` and `docs/blog/transcripts/18-qwen4-2026-12-16/`.
