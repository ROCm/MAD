# Hands-on MAD skills, agents, and workflows: Qwen4-35B-A3B

> **Draft.** Every measurement in this post was taken on 2026-12-16 and 2026-12-17 on one AMD Instinct MI350X (gfx950), and every number traces to a raw file under `docs/blog/results/qwen4/`.

MAD (Model Automation and Dashboarding) is AMD's catalog of AI workloads, plus the `madengine` CLI that builds and runs them on Instinct GPUs. This post walks through MAD's agent layer — skills, subagents, and workflows that turn the benchmark, profile, tune, and report loop into reproducible prompts — and then puts the whole stack to work on one model: **Qwen4-35B-A3B-FP8**, a sparse mixture-of-experts language model served by vLLM.

Qwen4-35B-A3B was new to MAD when this post was written. Registering it, benchmarking it, profiling it, running the tuning and kernel-optimization workflows, and checking accuracy on gsm8k all happened here. The post keeps the bugs and dead ends we hit along the way, because catching them is half the point of having a harness.

## Key takeaways

- **One harness, minimal glue.** MAD's vLLM runner already had the serving and accuracy benchmarks. Adding Qwen4 needed three registry entries (BF16 serving, FP8 serving, FP8 gsm8k accuracy), two YAML config entries, and one Dockerfile pinning a vLLM nightly that registers `Qwen4MoeForConditionalGeneration`. No run script changed.
- **Steady baseline at concurrency 1.** Three clean runs gave median time per output token (TPOT) of **5.26 ms** (0.11% spread), time to first token (TTFT) of **74.3 ms**, and end-to-end latency (E2EL) of **5,454 ms** for 1024-in / 1024-out prompts.
- **The dispatch profile pointed straight at the MoE path.** Two BF16 skinny-GEMM variants (`wvSplitK_hf_sml_*`) took **27.8%** of traced kernel time, and Triton's `fused_moe_kernel` took **11.1%**, with vLLM warning at start-up that no tuned MI350X config existed for `E=256, N=512`.
- **Two changes passed the keep gate, with different trade-offs.**
  - **`VLLM_ROCM_USE_AITER=1`** cut median TPOT by **19.1%** (5.26 → 4.26 ms) and E2EL by **18.6%**, but raised median TTFT by **19.0%** (74.3 → 88.4 ms).
  - **`mad-optimize --kernel fused_moe_kernel`** (via GEAK) generated the missing MI350X Triton launch-config JSON, cutting E2EL by **6.23%** and TPOT to **4.93 ms** in an interleaved check, while leaving TTFT flat (**75.7 → 76.2 ms**).
- **Accuracy on gsm8k stayed within noise for all three configs.** Default (`0.8666` / `0.8643 ± 0.0094`), AITER (`0.8643 ± 0.0094`), and the GEAK-tuned MoE config (`0.8575 ± 0.0096`) all fall within one standard error on 5-shot flexible-extract.
- **Running the workflows caught real harness bugs.** Executing `mad-tune-search` and `mad-optimize` exposed an exact-string metric-label check in the gate, a zombie-process wait bug in the accuracy runner, and stale-row accumulation in `-o` CSV files. All three were fixed and tested as part of this work.

Transcripts and raw outputs live in `docs/blog/transcripts/18-qwen4-2026-12-16/` and `docs/blog/results/qwen4/`.

---

## 1. Motivation

Tuning a model on a GPU is a loop: build the image, run it, read a number, find the hot kernel, change one thing, run again, and decide whether the gain is real. The traps in that loop are quiet — the job finishes with exit code 0 and prints a plausible number. On Qwen4-35B-A3B alone, we hit six of them:

| Trap | What happened on Qwen4-35B-A3B | Section |
|---|---|---|
| A pinned base image predates the model | MAD's default `pyt_vllm` (v0.33.0) lacked `Qwen4MoeForConditionalGeneration` | 4.2 |
| A user mount collides with the harness | Mounting the HF cache at `/myworkspace` failed with `Duplicate mount point` | 4.2 |
| A full-run profile counts start-up | 15.1 M dispatches included server warm-up and HIP-graph capture | 4.4 |
| A faster median can regress another metric | AITER cut TPOT by 19.1% while raising TTFT by 19.0% | 4.5 |
| A plan can look valid and still fail to run | `mad-tune-search` proposed `--max-num-batched-tokens`, which `run.sh` rejects | 4.6 |
| Accumulating `-o` CSVs feed stale rows to the gate | `mad-optimize` read Dec 16 baseline rows and reported 6.35% instead of 6.23% | 4.6 |

An ad-hoc agent can walk into any of these and still write a confident summary. MAD's agent layer puts the guardrails in code and contracts: a one-line performance contract, one profiler depth per run, a deterministic keep rule, a host-wide GPU lock, and a read-only reporting agent. The agent does the reading and proposing; the harness enforces the bookkeeping.

**Why Qwen4-35B-A3B.** It is a recent open-weight model that was not yet in MAD, so nothing was pre-tuned for it. Its hybrid architecture — 30 linear-attention layers, 10 sparse-attention layers, and 256 routed experts — spreads GPU time across several distinct kernel families instead of one obvious GEMM.

**Scope.** Every benchmark here is one configuration: single-GPU MI350X, tensor parallel 1, concurrency 1, 1024 input and 1024 output tokens. This post measures decode latency and gsm8k accuracy at that operating point; it does not claim throughput numbers under high concurrency.

---

## 2. What MAD skills are

MAD's agent layer has three pieces sitting on top of `madengine` (one Docker build and run per model, with `performance: <value> <unit>` parsed into `perf.csv`):

- **Skills** (`SKILL.md` procedures in `.claude/skills/`, linked into `.agents/skills/` for Codex; Cursor reads both).
- **Subagents** (`.claude/agents/` for Claude Code and Cursor; generated `.codex/agents/*.toml` for Codex) that isolate execution context.
- **Workflows** (`.claude/workflows/`, Claude Code runtime) that orchestrate multi-phase fan-out jobs and compute keep/drop decisions in deterministic code.

![The full set. Skills on the left fork to three agents or run in the main session. Workflows on the right are the fan-out version of the run and tune jobs. All of them share the same helpers and end in madengine, Docker, and the GPU.](figures/mad-overview.svg)

### Skills

| Skill | Invocation | Runs in | What it does | Used on Qwen4 |
|---|---|---|---|---|
| `mad-add-model` | explicit | main session | Guided model addition: registry entry, Dockerfile, run script, validation | 4.2 |
| `mad-generate-dockerfile` | explicit | main session | Render a Dockerfile from a framework template | not used |
| `mad-validate-model` | automatic | main session | GPU-free lint of every registry, its files, and the output contract | 4.2 |
| `mad-benchmark` | explicit | `mad-benchmark-runner` | Build and run a `madengine` benchmark | 4.3 |
| `mad-profile` | explicit | `mad-benchmark-runner` | Profile at operator, dispatch, kernel, assembly, PC-sampling, or thread-trace depth | 4.4 |
| `mad-tune` | explicit | `mad-tuner` | Measure-change-measure tuning loop | 4.5 |
| `mad-report` | automatic | `mad-perf-analyst` | Summarize or compare benchmark results (read-only) | 4.3, 4.5 |
| `primus-projection` | explicit | main session | Projected memory fit and tokens/s for a Primus training tag | not used |
| `mad-debug-numeric` | automatic | main session | Numeric Doctor: capture and root-cause NaN, Inf, or wrong values | not triggered (4.7) |
| `mad-validate-examples` | automatic | main session | Numeric Doctor: validate its shipped examples against expected cards | not used |

**Explicit vs. automatic.** Any skill that builds images, runs GPUs, or writes files is explicit-only: you invoke it with `/name` (Claude Code, Cursor) or `$name` (Codex) so an agent never starts a GPU job unasked. Read-only skills (`mad-report`, `mad-validate-model`) are automatic. The two Numeric Doctor skills are the one exception: they run GPU jobs but stay automatic so a plain "debug this NaN" request reaches them, and they ask one confirmation question before the first job.

### Subagents

Three subagents handle delegated work via `context: fork`:

- `mad-benchmark-runner` builds and runs `madengine` commands.
- `mad-tuner` runs the measure-change-measure tuning loop.
- `mad-perf-analyst` is strictly read-only: it never starts a GPU job and never compares incompatible units.

### Workflows

| Workflow | Job | Phases |
|---|---|---|
| `mad-benchmark-sweep` | Matrix of models, one cell per model | Resolve, Run, Synthesize |
| `mad-tune-search` | Profile one model and evaluate candidate levers | Baseline, Operator, Dispatch, Kernel, Assembly, Propose, Evaluate, Synthesize |
| `mad-optimize` | Profile one kernel and hand it to GEAK; keep only if the gate passes | Resolve, Setup, Source, Score, Profile, GEAK, Smoke |

Workflows require Claude Code's workflow runtime. In Cursor and Codex, pass multiple tags to `/mad-benchmark` and use `/mad-tune` instead.

Every `mad-*` skill directory also ships a `skill-card.md`, `evals/evals.json`, and `evals/machine.yml` for the AMD federated skills catalog ([PR #378](https://github.com/amd/skills/pull/378)), linted in CI by `tools/validation/skill_validator.py`.

---

## 3. How it works

### 3.1 Request lifecycle

![Top: a skill request. Pre-flight, a fork to the agent, a detached run behind the GPU lock, madengine, and a perf.csv row. Bottom: a workflow request. It takes JSON args, resolves tags, plans by default, and executes only when asked.](figures/mad-request-flow.svg)

1. **Pre-flight and locking.** Every GPU skill runs `.claude/skills/mad-common/preflight.sh` first to verify `madengine` and the repo root without installing anything. Because a benchmark can outlive a 10-minute tool call, agents launch jobs through `mad-run.sh start`, which detaches the process behind a host-wide GPU lock (`/tmp/mad-gpu.lock`) so concurrent jobs queue instead of contending for the same GPU. `mad-run.sh wait` polls until `succeeded` or `failed`.
2. **The performance contract.** Each model is one JSON object in `scripts/<dir>/models.json` paired with a run script that prints `performance: <value> <unit>` (or writes a `multiple_results` CSV, as vLLM does). `python3 tools/validation/model_config_validator.py` validates every registry without a GPU in CI.
3. **Plan by default.** Workflows take a JSON `args` object and **plan by default**: they resolve tags and print every command without touching a GPU. Passing `"execute": true` runs the job. All statistics — medians, spreads, and keep/drop verdicts — are computed in workflow code, never delegated to an LLM.

### 3.2 Profiling: one depth per run

![Top row: the profiling depths, one profiler per run. Bottom: a lever or a GEAK edit is measured cleanly, and the gate keeps it or drops it.](figures/mad-measure-decide.svg)

`/mad-profile`, `mad-tune-search`, and `mad-optimize` step down a fixed profiling ladder, one profiler per `madengine run` (`rocm_trace_lite` and `rocprofv3_*` never share a run):

| Depth | Question answered | Tool |
|---|---|---|
| operator | Which PyTorch op or module dominates | `torch_profiler_dynolog` + `tracelens` |
| dispatch | Which kernels dominate the timeline | `rocm_trace_lite`, or `rocprofv3` kernel trace for HIP-graph workloads |
| kernel | Why that kernel is slow | `rocprofv3` multi-pass counters reduced to a **kernel card** |
| assembly | What the compiler emitted | `kernel-tools.py asm` on kept code objects (no GPU run) |
| thread trace | Where cycles go on one CU | `rocprofv3 --att` (optional) |

A **kernel card** summarizes share of GPU time, roofline bound (`compute`, `bandwidth`, `latency`, or `unknown`), registers, LDS, occupancy, and instruction mix. Any timing collected under a profiler is diagnostic evidence, never a benchmark score.

### 3.3 The keep rule and GEAK handoff

A faster kernel in isolation does not guarantee a faster model. Both `mad-tune-search` and `mad-optimize` measure the full model cleanly (profiler off) before and after a change and keep it only when:

- both baseline and candidate have at least **2 clean samples**,
- the candidate improves the median (lower wins for latency), and
- the improvement beats **both** sides' spreads and a **1% noise floor**.

In `mad-optimize`, the workflow invokes GEAK (`kernel_workflow.js`) in its own headless `claude -p` session via `geak-run.sh` with the kernel card's bound as context. GEAK's own microbenchmark geomean is advisory only; the full-model gate decides whether the patched tree is kept.

### 3.4 Numeric Doctor (when the output is wrong, not slow)

Speed gates cannot catch silent numeric regressions. When a PyTorch model produces NaN, Inf, or wrong finite outputs on an Instinct GPU, **`mad-debug-numeric`** (Numeric Doctor, in `tools/numeric-doctor/`) captures the first bad op from the live model, packages a standalone mini-reproducer, and attempts a root-cause fix. It runs independently of `madengine`. On Qwen4-35B-A3B, every run produced valid outputs and gsm8k stayed within noise, so Numeric Doctor was not needed here.

---

## 4. Hands-on example: Qwen4-35B-A3B-FP8 on one MI350X

![The hands-on walkthrough. Each box names the section, the MAD piece, and the Qwen4-35B-A3B-FP8 result.](figures/qwen4-roadmap.svg)

Validation (4.2) and the workflows (4.6) ran directly through MAD's skills and Workflow tool in headless Claude Code sessions. Registration, the baseline benchmark, the standalone dispatch profile, the hand-driven AITER gate, and the gsm8k runs used the same underlying helpers (`mad-run.sh`, `kernel-tools.py`, `madengine`).

### 4.1 The workload

From the checkpoint's `config.json` and vLLM's start-up log:

| Property | Value |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration` (40 layers, each with an MoE block + vision tower) |
| Attention | 30 linear-attention (gated delta net) layers + 10 full-attention layers (`QWEN4_EXP_QSA_TRITON` sparse attention) |
| Experts | 256 routed experts (8 active per token) + 1 shared expert; expert width 512, hidden size 2048 |
| Other | Hyper-connections (`hc_count=4`), MTP layer in checkpoint (not enabled), context up to 1M tokens |
| Checkpoint | `Qwen/Qwen4-35B-A3B-FP8` (128×128 block-wise FP8 experts; BF16 `lm_head` and router; ~57 GB on disk) |
| Benchmark | `vllm bench serve`, 10 random prompts, 1024 in / 1024 out, concurrency 1, TP 1 |

### 4.2 Register and validate the model

MAD's `scripts/vllm` directory already has a shared `run.sh` that starts `vllm serve`, runs `vllm bench serve` for each row in a YAML config, and writes a multiple-results CSV. Following `mad-add-model`, we added:

- **Three entries in `scripts/vllm/models.json`**: `pyt_vllm_qwen4-35b-a3b` (BF16, registered and validated, not run), `pyt_vllm_qwen4-35b-a3b_fp8` (FP8 serving), and `pyt_vllm_qwen4-35b-a3b_fp8_gsm8k` (FP8 accuracy only, in its own `configs/qwen4_accuracy.yaml` so serving runs never trigger gsm8k).
- **One serving row in `scripts/vllm/configs/extended.yaml`**: `tp: 1, inp: 1024, out: 1024, dtype: auto, max_concurrency: 1`.
- **One Dockerfile (`docker/pyt_vllm_qwen4.ubuntu.amd.Dockerfile`)**: MAD's stock `docker/pyt_vllm` (vLLM v0.33.0) registers `Qwen4ExpForConditionalGeneration` but not `Qwen4MoeForConditionalGeneration`. The new Dockerfile changes one line to pin a vLLM nightly commit that registers both:

```dockerfile
# Qwen4 needs a vLLM that registers Qwen4MoeForConditionalGeneration. v0.33.0 (docker/pyt_vllm) does not;
# this nightly (vLLM 0.35.0rc1.dev928+g44d15cc43, torch 2.14.0+rocm10.1.0) does. The tag is pinned to the commit.
# Digest sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac
ARG BASE_DOCKER=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
```

**Mount trap.** Our first container attempt mounted the local HF cache at `/myworkspace`, where `madengine` already mounts its own workspace, failing immediately with `Duplicate mount point: /myworkspace`. Switching the mount to `/hfcache` fixed it; every serving run below passes:

```json
{"docker_mounts": {"/hfcache": "/home/ysha/qwen4_cache"},
 "docker_env_vars": {"HF_HUB_CACHE": "/hfcache/hub", "HF_HUB_OFFLINE": "1"},
 "docker_gpus": "0"}
```

Running `/mad-validate-model pyt_vllm_qwen4-35b-a3b_fp8` passed GPU-free (`Validated 1 model(s) from 23 models.json file(s)`).

### 4.3 Baseline benchmark: three clean runs

Three sequential runs of `madengine run --tags pyt_vllm_qwen4-35b-a3b_fp8` through `mad-run.sh`:

| Run | Median TPOT (ms) | Median TTFT (ms) | Median E2EL (ms) | Output tok/s |
|---|---|---|---|---|
| 1 | 5.259 | 74.26 | 5455.2 | 186.10 |
| 2 | 5.253 | 75.73 | 5449.6 | 186.27 |
| 3 | 5.258 | 73.86 | 5453.7 | 186.14 |
| **Median** | **5.258** | **74.26** | **5453.7** | **186.14** |

The TPOT spread across three runs is **0.11%** (~190 decode tok/s for one stream). Raw files: `results/qwen4/gate/base_r{1,2,3}.csv`. Because vLLM writes six metrics per run into `perf.csv`, any tuning workflow must pick one metric to gate on.

### 4.4 Dispatch profile on a HIP-graph server

Because vLLM replays decode steps from HIP graphs, `rocm_trace_lite` misses the hot decode kernels. We used `kernel-tools.py context --mode dispatch` (a `rocprofv3` kernel trace) followed by `kernel-tools.py rank`:

```bash
python3 .claude/skills/mad-common/kernel-tools.py context --mode dispatch \
  --run-dir /var/tmp/mad-kernel/q4_fp8_dispatch --context "$CTX"
bash .claude/skills/mad-common/mad-run.sh start q4-dispatch -- madengine run \
  --tags pyt_vllm_qwen4-35b-a3b_fp8 --additional-context-file …/context_dispatch.json
python3 .claude/skills/mad-common/kernel-tools.py rank --run-dir /var/tmp/mad-kernel/q4_fp8_dispatch
```

![Share of GPU kernel time for the top eight kernels. Two skinny-GEMM variants lead with 15.9% and 11.9%, then fused_moe_kernel with 11.1%.](figures/qwen4-kernel-share.svg)

The trace captured **15.1 M dispatches** and **86.8 s** of kernel time across the entire serve run (start-up, warm-up, graph capture, and benchmark; profiled TPOT was 6.98 ms, so it is evidence, not a score):

- **`wvSplitK_hf_sml_*` (15.9% + 11.9% = 27.8%):** skinny BF16 GEMMs for batch-1 decode, averaging 6.7 and 4.2 µs per launch. These serve the unquantized BF16 linears (GDN projections, shared expert, router gate, attention projections).
- **`fused_moe_kernel` (11.1%, 11.6 µs/launch):** Triton's FP8 block-wise MoE kernel. At start-up, vLLM logs a direct hint: `Config file not found at …/E=256,N=512,device_name=AMD_Instinct_MI350X,dtype=fp8_w8a8,block_shape=[128,128].json — Using default MoE config`.
- **`FillFunctor<int>` (8.4%):** 0.6 M launches at 12 µs each, likely including start-up and graph-capture overhead.

### 4.5 Hand-driven keep/drop: the AITER lever

vLLM's default backend uses `TritonExperts` for MoE. Setting `VLLM_ROCM_USE_AITER=1` via `docker_env_vars` switches four paths at once: MoE (`AiterFp8BlockExperts`), vision attention (`ROCM_AITER_FA`), GDN prefill (AITER FlyDSL), and small-batch hyper-connection combine (AITER FlyDSL).

We alternated baseline and AITER runs on GPU 0 and applied the keep rule (`results/qwen4/gate/gate.py`) to median TPOT:

```text
baseline   [5.259, 5.253, 5.258]  median 5.258 ms  spread 0.11%
candidate  [4.261, 4.250]         median 4.256 ms  spread 0.24%
gain 19.1%  needs > 1.00%  ->  KEEP
```

**What the single-metric gate did not weigh:** median TTFT rose from **74.3 ms** to **88.4 ms** (+19.0%, in both AITER runs: 89.5 and 87.3 ms). For long generations (1024 output tokens) the 1 ms/token decode saving dominates, cutting total E2EL by ~19%; for short replies, the first-token penalty matters.

![Median time per output token and time to first token across all three Qwen4 configurations: Baseline, GEAK-tuned MoE config, and AITER.](figures/qwen4-gate.svg)

### 4.6 Executing the workflows

#### 4.6.1 Plan mode first

Before spending GPU hours, we ran all three workflows with `execute: false` in one headless Claude Code session (`prompts/q1`–`q4`):

| Workflow | Plan result | What plan mode caught before touching a GPU |
|---|---|---|
| `mad-benchmark-sweep` | `2 cells planned, 0 ran` | Cleanly carried mounts and offline env vars for both BF16 and FP8 tags |
| `mad-tune-search` | Gate failed (`0 samples`) | Proposed `--max-num-batched-tokens 2048` (which `run.sh` rejects) and left `metric: null` on the multi-metric CSV |
| `mad-optimize` | Plan printed, `containerPath: ""` | Flagged that a vLLM image has no pre-configured editable kernel tree; required copying `/usr/local/lib/python3.14/dist-packages/vllm` to host `/home/ysha/qwen4_src/vllm` and mounting it back |

#### 4.6.2 `mad-tune-search` in execute mode

We ran `mad-tune-search` with `target: "latency"`, `depth: "dispatch"`, `repeats: 2`, and `execute: true`.

- **First run (caught a workflow bug):** Baseline median E2EL was **5,462.62 ms** (spread 0.38%). The AITER candidate (`VLLM_ROCM_USE_AITER=1`) reached **4,446.92 ms** (spread 0.15%) — an **18.59% gain**. Yet the workflow's gate **rejected** it with `metric differs`: the baseline agent returned `"median_e2el (ms)"` while the candidate agent returned `"median_e2el (ms, lower is better)"`, and `gate()` compared the strings verbatim.
- **Fix and rerun:** We updated `gate()` in both `mad-tune-search.js` and `mad-optimize.js` to compare `(metric name, unit)` while ignoring parenthetical notes (commit `4892740`, unit tests added), and reran:

| Candidate | Samples (ms) | Median E2EL (ms) | Spread | Gate verdict |
|---|---|---|---|---|
| Baseline | 5439.26, 5472.15 | 5455.70 | 0.60% | — |
| `c1-aiter-moe` (`VLLM_ROCM_USE_AITER=1`, `_MOE=1`) | 4446.06, 4438.81 | 4442.44 | 0.16% | **PASS** (−18.57% > 1.00% noise) |
| `c2-max-num-seqs-batched-tokens` | none | — | — | Error (needs `extended.yaml` edit; denied) |

The adversarial verifier confirmed both env vars on the `docker run` line and `AiterFp8BlockExperts` in the engine log, and `results/qwen4/tune_rerun/gate_e2el.py` independently reproduces the **18.57% KEEP** verdict.

#### 4.6.3 `mad-optimize` in execute mode (two targets, one kept change)

With the host copy `/home/ysha/qwen4_src/vllm` mounted over the container's vLLM package and `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` (so the 5-pass, ~2.5-hour `rocprofv3_compute` counter run isn't killed by the 10-minute background ceiling), we ran `mad-optimize` twice:

1. **Default target (`#1` kernel: `wvSplitK_hf_sml_*`, 17.2% GPU time) — honest null result.**
   - The kernel card profiled 8 dispatch shapes (3 latency-bound at 7–8% peak bandwidth; 5 bandwidth-bound at 17–62%; assembly `no code object`).
   - Because `wvSplitK` is a precompiled C++ HIP kernel in vLLM's `csrc`, the mounted Python tree has only its Python callers. GEAK (budget 1) tried Python-level dispatch and CU-count tuning, found everything within 2% noise, and wrote an empty `final_patch.diff`. Nothing was kept.
2. **Targeted at an editable Triton kernel (`--kernel fused_moe_kernel`, 12.0% GPU time) — kept change.**
   - We added a `--kernel` override to `mad-optimize.js` (commit `e9c2257`, all 53 workflow tests passing) so the workflow can target an editable kernel in the mounted tree rather than blindly taking `#1`.
   - GEAK (budget 1, microbenchmark geomean 1.0789×) did not rewrite the Triton kernel; instead, it generated the exact missing MI350X launch-config file that vLLM warned about in section 4.4: `model_executor/layers/fused_moe/configs/E=256,N=512,device_name=AMD_Instinct_MI350X,dtype=fp8_w8a8,block_shape=[128,128].json` (covering batch sizes 1 to 4096). Baseline logs printed `Using default MoE config`; patched logs printed `Using configuration from …E=256,N=512,…json`.
   - **Stale-CSV bug caught during verification:** The workflow reported a **6.35%** E2EL improvement, but checking the raw files showed that the baseline agent had read the *first* `median_e2el` row from `perf_opt_baseline_r{1,2}.csv` — stale rows from Dec 16 (5456.21 and 5460.43 ms) because `-o` CSVs append across runs. We fixed both workflows to stamp scored CSVs per invocation (`38fd4b8`), and ran a clean **interleaved** verification (baseline, patched, baseline, patched) with fresh CSVs:

| Run (interleaved) | Median E2EL (ms) | Median TPOT (ms) | Median TTFT (ms) | Config loaded |
|---|---|---|---|---|
| Baseline 1 | 5474.69 | 5.27 | 79.65 | Default MoE config |
| Patched 1 | 5126.50 | 4.93 | 77.42 | GEAK `E=256,N=512` JSON |
| Baseline 2 | 5453.87 | 5.26 | 71.77 | Default MoE config |
| Patched 2 | 5121.39 | 4.93 | 75.06 | GEAK `E=256,N=512` JSON |
| **Median delta** | **−6.23% (KEEP)** | **−6.4%** | **+0.5 ms (flat)** | Spread: 0.38% base, 0.10% patch |

GEAK's tuned config gives a clean **6.23%** end-to-end gain against the 1% noise floor **without** AITER's +19% TTFT penalty. Raw files: `results/qwen4/optimize_fused_moe_patched/`.

![End-to-end latency before and after for both executed workflows: mad-tune-search (-18.57% with AITER) and mad-optimize --kernel fused_moe_kernel (-6.23% with GEAK's tuned MoE config).](figures/qwen4-e2el-workflows.svg)

*(Two additional harness bugs turned up while running the accuracy and workflow jobs: putting the gsm8k row inside `extended.yaml` caused `all`-mode serving runs to attempt gsm8k afterward, which we fixed by moving accuracy into `configs/qwen4_accuracy.yaml`; and `accuracy_runner_vllm.py` waited on `vllm serve` with `kill -0`, which treats a zombie process as alive for 90 minutes, fixed in `4892740`.)*

### 4.7 Accuracy check: gsm8k across all three configs

Because both AITER (different MoE/attention kernels) and the GEAK-tuned config (different Triton tile sizes and reduction order) can shift FP8 numerics, we ran 5-shot `gsm8k` through MAD's accuracy entry (`vllm/pyt_vllm_qwen4-35b-a3b_fp8_gsm8k`, lm-eval `local-completions`):

| Configuration | MoE backend / config | Flexible-extract | Strict-match | Raw log |
|---|---|---|---|---|
| Baseline (run 1) | `TritonExperts` (default) | `0.8666 ± 0.0094` | `0.8832 ± 0.0088` | `accuracy_base_gsm8k.log` |
| Baseline (rerun) | `TritonExperts` (default) | `0.8643 ± 0.0094` | `0.8779 ± 0.0090` | `accuracy_base_gsm8k_rerun_after_registry_fix.log` |
| AITER on | `AiterFp8BlockExperts` | `0.8643 ± 0.0094` | `0.8795 ± 0.0090` | `accuracy_aiter_gsm8k.log` |
| GEAK-tuned MoE | `TritonExperts` (`E=256,N=512` JSON) | `0.8575 ± 0.0096` | `0.8757 ± 0.0091` | `accuracy_tuned_fused_moe_gsm8k.log` |

![5-shot gsm8k exact-match scores (flexible-extract and strict-match) with ±1 standard error bars across all four runs.](figures/qwen4-accuracy-gsm8k.svg)

The default configuration itself varied by `0.0023` between two runs. AITER is indistinguishable from baseline, and the GEAK-tuned config sits within one standard error (`±0.0096`), though at the lower edge. No Qwen4 run produced NaN, Inf, or garbage text, so Numeric Doctor (`mad-debug-numeric`) was not needed.

### 4.8 Putting the results together, limits, and reproducibility

| Configuration | Median TPOT (ms) | Median TTFT (ms) | Median E2EL (ms) | gsm8k (flexible) | How it was found |
|---|---|---|---|---|---|
| Baseline | 5.26 | 74.3 | 5453.7 | `0.8666` / `0.8643` | 4.3 (`madengine`) |
| GEAK-tuned `fused_moe` | 4.93 (−6.4%) | 76.2 (flat) | 5123.9 (−6.2%) | `0.8575 ± 0.0096` | 4.6.3 (`mad-optimize --kernel fused_moe_kernel`) |
| `VLLM_ROCM_USE_AITER=1` | 4.26 (−19.1%) | 88.4 (+19.0%) | 4442.4 (−18.6%) | `0.8643 ± 0.0094` | 4.5 & 4.6.2 (`mad-tune-search`) |

![Decode latency (TPOT) vs time to first token (TTFT) across all three Qwen4 configurations. Lower-left is better.](figures/qwen4-summary-tradeoff.svg)

**What was not done:**
- Concurrency > 1, tensor parallel > 1, and the BF16 checkpoint (registered and validated, not run).
- Thread trace (`--att`) and PC sampling depths, and multi-token prediction (`Qwen4ExpMTP`).
- A C++ kernel patch for `wvSplitK` (requires building vLLM `csrc`), or a Triton kernel rewrite beyond the tuned launch-config table.
- MI300X (gfx942); all runs here are MI350X (gfx950).
- The upstream vLLM recipe also mentions two NVIDIA-oriented options (NVFP4 KV cache and `VLLM_USE_RUST_FRONTEND`); neither was used, and the FP8 checkpoint ran on MI350X with the default KV cache dtype.

**Environment & reproducibility:**

| | |
|---|---|
| GPU / Host | AMD Instinct MI350X (gfx950), GPU 0 of 8 (idle before runs), host `smci350-rck-g03-b07-03` |
| Base image | `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac`) |
| Stack | vLLM `0.35.0rc1.dev928+g44d15cc43`, PyTorch `2.14.0+rocm10.1.0`, Python 3.14, Triton `3.8.0`, `amd-aiter` `0.1.31.post1`, `madengine` `2.4.0.post211` |
| Weights | `Qwen/Qwen4-35B-A3B-FP8`, snapshot `96ea0a8503cae69ab63ba4710bce595e50d2998e`, mounted offline for serving |
| Raw artifacts | `docs/blog/results/qwen4/` (`gate/`, `profile/`, `tune/`, `tune_rerun/`, `optimize/`, `optimize_fused_moe/`, `optimize_fused_moe_patched/`, `accuracy_*_gsm8k*.log`) and `docs/blog/transcripts/18-qwen4-2026-12-16/` |
| Kept config diff | `docs/blog/results/qwen4/optimize_fused_moe_patched/final_patch.diff` (applied to host copy `/home/ysha/qwen4_src/vllm`) |

To repeat the serving benchmark (add `"VLLM_ROCM_USE_AITER": "1"` to `docker_env_vars` for AITER):

```bash
bash .claude/skills/mad-common/mad-run.sh start q4-base -- madengine run \
  --tags pyt_vllm_qwen4-35b-a3b_fp8 --live-output -o perf_q4.csv \
  --additional-context '<context from section 4.2>'
bash .claude/skills/mad-common/mad-run.sh wait q4-base
```

To repeat the gsm8k accuracy check:

```bash
bash .claude/skills/mad-common/mad-run.sh start q4-gsm8k -- madengine run \
  --tags vllm/pyt_vllm_qwen4-35b-a3b_fp8_gsm8k --live-output
bash .claude/skills/mad-common/mad-run.sh wait q4-gsm8k
```
