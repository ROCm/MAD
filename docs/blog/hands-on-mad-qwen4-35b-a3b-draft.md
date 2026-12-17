# Hands-on MAD skills, agents, and workflows: Qwen4-35B-A3B

> **Draft.** Everything with a number was measured on 2026-12-16 on one AMD Instinct MI350X, and every number traces to a file under `docs/blog/results/qwen4/`. Section 4.6 says what the workflows did in plan and in execute mode, and section 4.5 lists what the gate did not check.

MAD (Model Automation and Dashboarding) is AMD's catalog of AI workloads, plus the `madengine` CLI that builds and runs them on Instinct GPUs. This post is about MAD's agent layer: skills, agents, and workflows that turn the benchmark, profile, tune, and report loop into prompts. It first shows the whole set and how the parts work. Then it uses them on one workload, **Qwen4-35B-A3B-FP8**, a mixture-of-experts language model served by vLLM, on one MI350X (gfx950).

The model was new to MAD when this post was written. Registering it, benchmarking it, profiling it and testing one change took one session. The post keeps the things that went wrong, because they are the useful part.

## Key takeaways

- **The same harness ran a different kind of model.** MAD's vLLM registry already had the serving benchmark. Qwen4 needed three registry entries (two serving, one gsm8k accuracy), two config files, and one new Dockerfile. No run script changed.
- **The pinned image could not serve it.** MAD's `pyt_vllm` image (vLLM v0.33.0) registers `Qwen4ExpForConditionalGeneration` but not `Qwen4MoeForConditionalGeneration`, the class in the checkpoint's `config.json`. A new Dockerfile pins a vLLM nightly that registers both. I checked the registry, not a failed load.
- **Baseline: 5.26 ms per output token at concurrency 1.** Three runs gave 5.259, 5.253, and 5.258 ms, a 0.11% spread. Median time to first token is 74.3 ms.
- **The profile pointed at the MoE path.** In a rocprofv3 kernel trace, two BF16 skinny-GEMM variants take 15.9% and 11.9% of kernel time and `fused_moe_kernel` 11.1%. The vLLM log warns that it has no tuned MoE config for this shape on MI350X. GEAK later wrote one, and it cut time per output token by 6.2% without the first-token cost of the AITER setting (section 4.6).
- **One lever passed the keep rule, and accuracy did not separate the settings.** `VLLM_ROCM_USE_AITER=1` cut median time per output token from 5.26 to 4.26 ms (19.1%, against a 1% floor and a 0.24% spread). It also raised median time to first token from 74.3 to 88.4 ms. The rule reads only the metric you name, so that cost needed a human to see it. On gsm8k the two settings scored 0.8666 and 0.8643, inside a standard error of 0.0094, so the setting is not shown to cost accuracy. The first-token trade-off still stands.
- **The workflows, executed: one gate bug found and fixed, one kept change.** `mad-benchmark-sweep` planned both cells cleanly. `mad-tune-search`'s first execute refused a candidate that my recomputation keeps (18.59% gain), because its gate compared metric labels as exact strings. After the fix, the rerun passed the AITER candidate at 18.57%. `mad-optimize` produced no patch on `wvSplitK`, whose C++ source is not in the tree. Targeted at `fused_moe_kernel`, it kept a tuned MoE config: 6.2% lower end-to-end latency in an interleaved check. The workflow's own report said 6.35%, from stale baseline rows; both workflows now stamp their scored CSVs per run (`38fd4b8`).

Prompts and replies are in `docs/blog/transcripts/18-qwen4-2026-12-16/`.

## 1. Motivation

Tuning a model on a GPU is a loop. Build the image, run it, read a number, find the hot kernel, change something, run again, and decide whether the change was real. The traps in that loop are quiet: the run still finishes and prints a number. This post meets six of them on one model:

| Trap | What happened here | Section |
|---|---|---|
| A pinned image can predate the model | vLLM v0.33.0 has no `Qwen4MoeForConditionalGeneration` | 4.2 |
| A harness mount can collide with yours | the first run died with `Duplicate mount point: /myworkspace` | 4.2 |
| A profile counts start-up | 15.1 M dispatches include warm-up and graph capture | 4.4 |
| A faster median can cost elsewhere | time per token −19.1%, time to first token +19% | 4.5 |
| A plan can look fine and not run | the lever `mad-tune-search` proposed exits 1 in `run.sh` | 4.6 |
| A wrong number has no timing symptom | a finite but wrong output, found only by replaying the op | 4.7 |

An agent without a harness can walk into each of these and still write a confident summary. MAD puts the conventions where the agent cannot skip them: a one-line output contract, one profiler per run, a keep rule computed in code, a host-wide GPU lock, and a read-only report skill. The agent still does the reading and the proposing. The harness does the bookkeeping.

**Why Qwen4-35B-A3B.** It is a recent open-weight model that is new to MAD, so nothing about it was tuned in advance. Its architecture mixes linear attention, sparse attention and 256 experts, so the time does not sit in one obvious place.

**What this post does not claim.** It does not claim Qwen4 is slow or fast, or that AITER is the right setting for you. It measures one configuration, concurrency 1 with 1024 tokens in and out, on one GPU.

## 2. What MAD skills are: the full picture

MAD has three layers over one harness. A **skill** is a procedure: a `SKILL.md` that an agent follows. An **agent** carries it out in its own context. A **workflow** is a script that fans a job out across models or candidates and computes the keep decision in code. Under all three sits `madengine`: one Docker build and run per model, with the `performance:` line parsed into `perf.csv`.

![The full set. Skills on the left fork to three agents or run in the main session. Workflows on the right are the fan-out version of the run and tune jobs. All of them share the same helpers and end in madengine, Docker, and the GPU.](figures/mad-overview.svg)

| Skill | Starts | Runs in | What it does | Section |
|---|---|---|---|---|
| `mad-add-model` | explicit | main session | Guided model addition: registry entry, Dockerfile, run script, validation | 4.2 |
| `mad-generate-dockerfile` | explicit | main session | Render a Dockerfile from a framework template | not used |
| `mad-validate-model` | automatic | main session | GPU-free lint of every registry, its files, and the output contract | 4.2 |
| `mad-benchmark` | explicit | `mad-benchmark-runner` | Build and run a madengine benchmark | 4.3 |
| `mad-profile` | explicit | `mad-benchmark-runner` | Profile at the operator, dispatch, kernel, assembly, PC-sampling, or thread-trace depth | 4.4 |
| `mad-tune` | explicit | `mad-tuner` | Measure-change-measure tuning loop | 4.5, 4.6 |
| `mad-report` | automatic | `mad-perf-analyst` | Summarize or compare results; read-only | 4.3, 4.5 |
| `primus-projection` | explicit | main session | Projected memory fit and tokens/s for a Primus training tag | not used |
| `mad-debug-numeric` | automatic | main session | Numeric Doctor: find the op behind a NaN, Inf, or wrong value | 4.7 |
| `mad-validate-examples` | automatic | main session | Numeric Doctor: run its examples and compare each with its expected card | 4.7 |

**Explicit or automatic.** A skill that builds, runs, or writes files is explicit: you start it with `/name` in Claude Code and Cursor, or `$name` in Codex, and a plain sentence does not. The read-only skills are automatic. The two Numeric Doctor skills run GPU jobs and stay automatic anyway, so a plain request reaches them. They ask one question before the first job.

**Agents.** Three subagents, all in `.claude/agents/`. `mad-benchmark-runner` builds and runs `madengine` commands, `mad-tuner` runs the measure-change-measure loop, and `mad-perf-analyst` is read-only: it never starts a GPU job, and it never compares a millisecond with a success rate. A skill reaches its agent through `context: fork`.

**Workflows.** Three scripts in `.claude/workflows/`, each a sequence of phases:

| Workflow | One job | Phases |
|---|---|---|
| `mad-benchmark-sweep` | a matrix of models, one cell per model | Resolve, Run, Synthesize |
| `mad-tune-search` | profile one model and measure candidate settings | Baseline, Operator, Dispatch, Kernel, Assembly, Propose, Evaluate, Synthesize (Expect only with `--expect`) |
| `mad-optimize` | hand the top kernel to GEAK; keep the patch only if the gate passes | Resolve, Setup, Source, Score, Profile, GEAK, Smoke |

`mad-optimize` is the only one that may come back with a different kernel tree. Workflows need Claude Code's workflow runtime. In Cursor and Codex, pass several tags to `/mad-benchmark` and use `/mad-tune` instead.

**What each skill ships.** Every `mad-*` skill folder holds its `SKILL.md`, a `skill-card.md` (description, owner, license), `evals/evals.json`, and `evals/machine.yml` (the operating system it needs). The evals list prompts the skill should and should not take, and for some, the behavior to expect: a request to profile a model "as a dry run" must not start `madengine run`. These are the files the AMD skills catalog asks of a federated skill. The MAD skills are [submitted to it](https://github.com/amd/skills/pull/378), and the pull request is open at the time of writing. `tools/validation/skill_validator.py` lints the skills, agents, and Codex links in CI.

## 3. How skills, agents, and workflows work

### 3.1 One request, end to end

![Top: a skill request. Pre-flight, a fork to the agent, a detached run behind the GPU lock, madengine, and a perf.csv row. Bottom: a workflow request. It takes JSON args, resolves tags, plans by default, and executes only when asked.](figures/mad-request-flow.svg)

**A skill.** `/mad-benchmark <tag>` first runs `preflight.sh`, which checks that madengine is installed and that you are at the repo root. It never installs anything, and a failure aborts the skill with its message. The skill then forks to `mad-benchmark-runner`, which resolves the tag with `madengine discover` and builds the `madengine run` command. A run takes minutes to hours and a tool call ends after 10 minutes, so the agent starts it through `mad-run.sh start`, which detaches it and takes a host-wide GPU lock (`/tmp/mad-gpu.lock`). Concurrent runs queue instead of sharing GPUs. `mad-run.sh wait` repeats until the run has `succeeded` or `failed`.

**The contract.** A model is one entry in `scripts/<dir>/models.json` plus a run script that prints exactly one line, `performance: <value> <unit>`. madengine greps that line into the `performance` and `metric` columns of `perf.csv`. A run that does not print it is recorded with no value. `python3 tools/validation/model_config_validator.py` checks every registry without a GPU, and CI runs it on every pull request.

**A workflow.** It starts through Claude Code's Workflow tool with a JSON object as `args`, and it **plans by default**: it resolves the tags and prints every command without touching a GPU. Pass `"execute": true` to run. Claude Code asks you to approve a workflow before it runs, and a headless `claude -p` session cannot answer that prompt, so pass it `--allowedTools Workflow`. Each phase is an agent call, but the arithmetic is code: medians, spreads, and the gate are never left to an agent. Executed cells run one at a time through `mad-run.sh`. Planned cells run in parallel.

### 3.2 Profiling: one depth per run

![Top row: the profiling depths, one profiler per run. Bottom: a lever or a GEAK edit is measured cleanly, and the gate keeps it or drops it.](figures/mad-measure-decide.svg)

`/mad-profile` and `mad-tune-search` go down this ladder. Each depth is its own `madengine run`, and `rocm_trace_lite` and `rocprofv3_*` never share a run.

| Depth | Question it answers | Tool |
|---|---|---|
| operator | Which PyTorch op or module dominates | `torch_profiler_dynolog` + `tracelens` |
| dispatch | Which kernels are on the timeline | `rocm_trace_lite`, or a `rocprofv3` kernel trace when kernels replay from HIP graphs |
| kernel | Why that kernel is slow | `rocprofv3` counters for that one kernel, reduced to a kernel card |
| assembly | What the compiler emitted | `kernel-tools.py asm` on the code objects the kernel run kept; no GPU run |
| thread trace | Which compiled variant ran, and where its cycles go | `rocprofv3 --att` for one kernel on one compute unit; optional |

The kernel and assembly depths end in a **kernel card**: the kernel's share of GPU time, its bound (compute, bandwidth, latency, or unknown) with the roofline numbers behind it, registers, LDS, occupancy, the instruction mix, and one lever for that bound. `kernel-tools.py` builds the card, and `.claude/skills/mad-common/kernel-analysis.md` holds the rules. For a `torch.compile` model the first step is a warm-up run, because a cold compile under a profiler measures autotuning, not the model. A number measured under a profiler is evidence, not a benchmark score.

### 3.3 The keep rule

A kernel or setting that is faster in isolation does not always make the model faster. `mad-tune-search` and `mad-optimize` measure the whole model before and after a change, with the profiler off, and keep the change only if:

- both sides have at least two clean samples,
- lower median latency wins, and
- the improvement beats the larger spread of the two sides and a 1% floor.

`mad-tune-search` proposes one lever per candidate, and a kernel or assembly lever must name the bound it addresses; a lever for another bound is dropped before anything is measured. `mad-optimize` hands the kernel card to GEAK, which edits the kernel source. Workflows do not nest, so it starts GEAK's `kernel_workflow` in its own headless `claude -p` session through `geak-run.sh`. The patched tree then goes through the same gate, and GEAK's own geomean does not decide. A counter run that stalls, with the GPU idle for 10 minutes, is stopped and retried once with `--serialize`.

### 3.4 Numeric Doctor: when the number is wrong, not slow

The keep rule judges speed, and a smoke is a coarse check that the output is still right. A kernel edit that gives NaN, Inf, or a plausible but wrong number is a different problem. **`mad-debug-numeric`**, or Numeric Doctor, takes the script that runs a PyTorch model on an AMD Instinct GPU and returns a mini-reproducer (the first bad op, replayed without the model), a root cause, and a fix. The last two are best effort, within a time budget. It lives in `tools/numeric-doctor/`, uses neither madengine nor a `models.json` entry, and writes under `tools/numeric-doctor/artifacts/`. A sibling skill, `mad-validate-examples`, runs its shipped examples and compares each with an expected card.

![Numeric Doctor in five steps: run the model, capture the first bad op, replay it without the model, find the root cause, test the fix. The DeepSeek MLA decode example is under each step.](figures/numeric-doctor-flow.svg)

## 4. Hands-on: Qwen4-35B-A3B-FP8 on one MI350X

![The hands-on part. Each box names the section, the MAD piece, and one result.](figures/qwen4-roadmap.svg)

**How this was driven.** Only the validation and the plan-mode workflows ran through the skills themselves, in a headless Claude Code session (sections 4.2 and 4.6). The registration, the benchmark, the profile and the AITER comparison used the helpers the skills call, `mad-run.sh`, `kernel-tools.py` and `madengine`, and I ran them by hand. The skills would have issued the same commands. I did not run `/mad-benchmark`, `/mad-profile` or `/mad-tune` for this model.

### 4.1 The workload

Qwen4-35B-A3B is a sparse mixture-of-experts language model with a vision tower. The numbers below come from the checkpoint's `config.json` and from vLLM's start-up log.

| | |
|---|---|
| Layers | 40, each with an MoE block |
| Attention | 30 linear-attention (gated delta net) layers and 10 full-attention layers, one in every four. The full-attention layers use a Triton sparse attention (`QWEN4_EXP_QSA_TRITON`) with an indexer |
| Experts | 256 routed, 8 per token, plus one shared expert. Expert width 512, hidden size 2048 |
| Other | hyper-connections (`hc_count` 4), a multi-token-prediction layer in the checkpoint, context up to 1,048,576 tokens |
| FP8 checkpoint | block-wise FP8 (128 × 128 blocks) for the experts. `lm_head` and the router stay BF16. About 57 GB on disk, so one MI350X holds it with room for KV cache |

The benchmark is MAD's existing vLLM serving test: `vllm serve`, then `vllm bench serve` with 10 random prompts of 1024 tokens in and 1024 out at concurrency 1, tensor parallel 1. Concurrency 1 is a decode-latency test. It says nothing about throughput under load.

### 4.2 Register and validate the model

MAD's `scripts/vllm` registry already holds dozens of vLLM models. I added this one by hand, following the steps in `mad-add-model`. They share one run script, `run.sh`, which starts `vllm serve`, runs `vllm bench serve` once per row of a YAML config, and writes a multiple-results CSV. A new model is registry entries plus a config row, in the same four steps `mad-add-model` walks through.

```json
{
  "name": "pyt_vllm_qwen4-35b-a3b_fp8",
  "dockerfile": "../../docker/pyt_vllm_qwen4",
  "scripts": "run.sh",
  "data": "huggingface",
  "n_gpus": "-1",
  "multiple_results": "perf_Qwen4-35B-A3B-FP8.csv",
  "tags": ["pyt", "vllm", "vllm_extended", "inference", "qwen4"],
  "timeout": -1,
  "args": "--model_repo Qwen/Qwen4-35B-A3B-FP8 --config configs/extended.yaml"
}
```

A second entry, `pyt_vllm_qwen4-35b-a3b`, points at the BF16 weights (about 114 GB). It is registered and validated, and not run. The config row in `configs/extended.yaml` is `tp: 1, inp: 1024, out: 1024, max_concurrency: 1` for both repositories.

**The image.** The first choice, MAD's `docker/pyt_vllm` image, is vLLM v0.33.0. Its model registry lists `Qwen4ExpForConditionalGeneration` but not `Qwen4MoeForConditionalGeneration`, which is the architecture in the FP8 checkpoint's `config.json`. So `docker/pyt_vllm_qwen4.ubuntu.amd.Dockerfile` changes one line, the base image:

```dockerfile
# Qwen4 needs a vLLM that registers Qwen4MoeForConditionalGeneration. v0.33.0 (docker/pyt_vllm) does not;
# this nightly (vLLM 0.35.0rc1.dev928+g44d15cc43, torch 2.14.0+rocm10.1.0) does. The tag is pinned to the commit.
# Digest sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac
ARG BASE_DOCKER=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
```

The tag is the nightly's commit, so the image does not move. The weights come from a host directory mounted at `/hfcache` with `HF_HUB_OFFLINE=1`, so the run does no download. The first attempt mounted the cache at `/myworkspace`, where madengine already mounts its own directory, and failed with `docker: Error response from daemon: Duplicate mount point: /myworkspace`. Every command below uses:

```text
--additional-context '{"docker_mounts": {"/hfcache": "/home/ysha/qwen4_cache"},
  "docker_env_vars": {"HF_HUB_CACHE": "/hfcache/hub", "HF_HUB_OFFLINE": "1"}, "docker_gpus": "0"}'
```

The validator runs without a GPU. The prompt was `/mad-validate-model pyt_vllm_qwen4-35b-a3b_fp8` in a headless Claude Code session, with the instruction not to build anything:

> Validation passed for `pyt_vllm_qwen4-35b-a3b_fp8`. […] The last line of the output was `Validated 1 model(s) from 23 models.json file(s)`. It was GPU-free: I built no image and started no GPU job.

### 4.3 Benchmark: three runs at concurrency 1

Each run is `madengine run --tags pyt_vllm_qwen4-35b-a3b_fp8` through `mad-run.sh`, which holds the GPU lock. The table is MAD's multiple-results CSV, one column per metric.

| Run | Median time per output token (ms) | Median time to first token (ms) | End-to-end, 1024 tokens (ms) | Output tokens/s |
|---|---|---|---|---|
| 1 | 5.259 | 74.26 | 5455.2 | 186.10 |
| 2 | 5.253 | 75.73 | 5449.6 | 186.27 |
| 3 | 5.258 | 73.86 | 5453.7 | 186.14 |
| **median** | **5.258** | **74.26** | **5453.7** | **186.14** |

The three time-per-token values differ by 0.11%, so the baseline is steady. At 5.26 ms per token the model decodes about 190 tokens per second for one stream. The raw files are `results/qwen4/gate/base_r{1,2,3}.csv`.

The CSV holds six metrics, and MAD records one `perf.csv` row per metric. A tuning loop has to be told which one to optimize, and section 4.6 shows what happens when it is not.

### 4.4 Profile: the dispatch depth, on a HIP-graph server

vLLM replays decode steps from HIP graphs, and `rocm_trace_lite` does not see kernels replayed from graphs. So the dispatch depth uses a rocprofv3 kernel trace, which `kernel-tools.py context --mode dispatch` sets up and `kernel-tools.py rank` reads:

```bash
python3 .claude/skills/mad-common/kernel-tools.py context --mode dispatch \
  --run-dir /var/tmp/mad-kernel/q4_fp8_dispatch --context "$CTX"
bash .claude/skills/mad-common/mad-run.sh start q4-dispatch -- madengine run \
  --tags pyt_vllm_qwen4-35b-a3b_fp8 --additional-context-file …/context_dispatch.json
python3 .claude/skills/mad-common/kernel-tools.py rank --run-dir /var/tmp/mad-kernel/q4_fp8_dispatch
```

![Share of GPU kernel time for the top eight kernels. Two skinny-GEMM variants lead with 15.9% and 11.9%, then fused_moe_kernel with 11.1%.](figures/qwen4-kernel-share.svg)

The capture holds 15.1 million dispatches and 86.8 seconds of kernel time, which is the whole run: start-up, warm-up, graph capture, and the benchmark. The shares are therefore a guide, not a decode-only profile. Under the profiler the same benchmark reported 6.98 ms per token, so the capture is evidence and not a benchmark score.

What the top of the list says:

- **`wvSplitK_hf_sml_*` is a skinny BF16 GEMM, for a batch of one.** Its two variants together are 27.8% of kernel time, averaging 6.7 and 4.2 µs per launch. vLLM's start-up log lists the GDN projections, the shared expert, the attention projections, the hyper-connection weights and the router gate as unquantized BF16 linears, so these are the likely callers. I did not map each launch to a layer.
- **`fused_moe_kernel` is the Triton MoE kernel: 11.1%, 11.6 µs a launch.** vLLM prints, during start-up: `Using default MoE config. Performance might be sub-optimal! Config file not found at …/E=256,N=512,device_name=AMD_Instinct_MI350X,dtype=fp8_w8a8,block_shape=[128,128].json`. A tuned config file for that shape is one way to speed it up, but tuning takes a separate benchmark sweep, which this post did not run.
- **`FillFunctor<int>` is 8.4% of kernel time**, 0.6 million launches of a 12 µs fill. It may come from start-up or graph capture. I did not trace it.

I did not run the kernel card or the assembly depth for this model. The top shares are close, so the capture alone does not say which kernel to take down first.

### 4.5 Keep or drop: one lever, five runs

The vLLM start-up log also lists which backend serves each layer. The default run uses `TritonExperts` for the MoE blocks. MAD's vLLM config sets `VLLM_ROCM_USE_AITER` for other large MoE models, so that is the lever tried here. It was set through `docker_env_vars`, the same way for every candidate run, and nothing else changed.

![Median time per output token and time to first token for the baseline (three runs) and with AITER on (two runs). Bars are medians and dots are single runs.](figures/qwen4-gate.svg)

The first baseline run is from section 4.3. The other four alternated: baseline, AITER, baseline, AITER. `results/qwen4/gate/gate.py` applies the keep rule from section 3.3 to the time per token:

```text
baseline   [5.259, 5.253, 5.258] median 5.258 spread 0.11%
candidate  [4.261, 4.25]         median 4.256 spread 0.24%
gain 19.1%  needs > 1.00%  ->  KEEP
```

The log says what changed. With AITER on, the MoE blocks use `AiterFp8BlockExperts` instead of `TritonExperts`, the 27 vision-attention layers use `ROCM_AITER_FA` instead of `FLASH_ATTN`, GDN prefill uses an AITER FlyDSL kernel, and the hyper-connection combine step uses an AITER FlyDSL kernel for four tokens or fewer. The runs do not separate these four, so the gain belongs to the setting as a whole, not to the MoE kernel alone.

What the rule did not weigh:

- **Time to first token rose.** The medians are 74.3 ms without AITER and 88.4 ms with it, 19% worse, in both candidate runs (89.5 and 87.3 ms). The gate was asked about time per token and passed. Whether the trade is acceptable depends on the workload: a longer generation gains more from a lower per-token time than it loses on the first token, and a short one may not.
- **Accuracy was checked on gsm8k, and the difference is within noise.** A different MoE kernel can change the numerics, so I ran lm-eval gsm8k (5-shot, completions endpoint) through the MAD vLLM registry on the FP8 model. The flexible-extract scores were 0.8666 ± 0.0094 with the default MoE backend (`TritonExperts`) and 0.8643 ± 0.0094 with AITER (`AiterFp8BlockExperts`). The strict-match scores were 0.8832 and 0.8795. A later rerun of the default backend, through the accuracy-only registry entry, scored 0.8643. The same configuration moved by 0.0023 between runs, so the AITER difference is inside run-to-run noise. The check covers gsm8k at one setting and cannot rule out a small change elsewhere. Files: `results/qwen4/accuracy_base_gsm8k.log`, `accuracy_aiter_gsm8k.log`, and `accuracy_base_gsm8k_rerun_after_registry_fix.log`.
- **Two candidate runs, one concurrency.** Two is the least the rule accepts. At higher concurrency the MoE path batches differently, and this result may not hold.

### 4.6 The workflows: plan first, then execute

The workflows plan by default, so I ran all three that way first, in one headless `claude -p` session with `--allowedTools Workflow`, to see whether each could carry this model before spending GPU hours. No GPU job started. The prompts are `q1` to `q4` in `docs/blog/transcripts/18-qwen4-2026-12-16/prompts/`. The execute runs came after, one workflow at a time.

**`mad-benchmark-sweep` planned two cells cleanly.** With the BF16 and FP8 tags and `execute: false`, it returned `2 cells planned, 0 ran`, and printed one `madengine run` per cell with the mount and offline settings carried through. It also said what a plan does not show: the planning agents read the command text, and did not check the host or the weights.

**`mad-tune-search` proposed a lever that cannot run, and could not name its metric.** Asked for a latency target at dispatch depth, it proposed `--max-num-batched-tokens 2048`. Its own plan notes that `run.sh` does not accept that flag (it prints `Unknown parameter passed` and exits 1) and that `extended.yaml` has no field for it. It also notes that at concurrency 1 a 1024-token prompt already fits under 2048, so the expected effect is small. The keep gate then failed on `needs >= 2 samples on both sides (baseline 0, candidate 0)`, and the headline said no candidate beat baseline. This is the gate working: nothing was measured, so nothing was kept. The second problem is the one section 4.3 predicted. The plan could not tell which metric in the multiple-results CSV is the latency target, so its baseline and candidate `metric` fields were null. Before the workflow can run on a serving model, it needs to be told `median_tpot`. A lever like `VLLM_ROCM_USE_AITER` is an environment variable, which fits `docker_env_vars`, and that is how section 4.5 set it by hand. I did not check whether the workflow would propose one.

**Plan, `mad-optimize`: no kernel source for a vLLM image.** Its plan is complete for the measuring part: two baseline runs, a warm run and dispatch run, `rank`, a kernel card, a GEAK launch at a pinned GEAK commit with budget 1, and two patched runs. But `containerPath` is empty and the host path is a directory the plan does not fill. The plan says the source would have to come from vLLM's Python tree inside the container, which is how the reply put it: "That is my inference, not something the plan states." It also notes that GEAK edits a host directory, not the image, and that many hot kernels on a vLLM image are precompiled library kernels with no source. The candidates with source would be `fused_moe_kernel`, whose Python file the start-up warning names inside vLLM's package, and the QSA attention kernels, which are Triton by their backend name. The `wvSplitK` kernels at the top of the list are probably compiled HIP from vLLM's C++ build, with no source in the installed package. That is my inference. Running `mad-optimize` on this model first needs a copy of that Python tree on the host and a mount that puts the patched copy back. I did not try it.

**`mad-tune-search` with `execute: true`: the first run exposed a gate bug, and the rerun passed.** I ran it in the foreground with `--target latency`, dispatch depth and two repeats per side. The first run measured a baseline median end-to-end latency of 5462.62 ms (5452.33 and 5472.91, spread 0.38%) and a candidate that set `VLLM_ROCM_USE_AITER=1`: 4446.92 ms (4450.33 and 4443.52, spread 0.15%). That is an 18.59% gain, and my recomputation from the raw CSVs keeps it. The workflow refused it, because its gate compared the metric label `median_e2el (ms)` with `median_e2el (ms, lower is better)` as exact strings. I changed the gate in `mad-tune-search.js` and `mad-optimize.js` to compare the metric name and unit, added tests (a note in the label is ignored; a different metric or a different unit still fails), and ran it again:

| | Samples (ms) | Median (ms) | Spread | Gate |
|---|---|---|---|---|
| Baseline | 5439.26, 5472.15 | 5455.70 | 0.60% | |
| `c1-aiter-moe` | 4446.06, 4438.81 | 4442.44 | 0.16% | 18.57% against 1% noise: **pass** |
| `c2-max-num-seqs-batched-tokens` | none | none | | error, never measured |

My own recomputation from the CSVs (`results/qwen4/tune_rerun/gate_e2el.py`) gives the same 18.57% and a keep. The adversarial verifier agreed. It saw both environment variables on the `docker run` line and `AiterFp8BlockExperts` in the engine log, but could not confirm that the baseline used the same GPU and mount settings. The rerun's candidate is not the first run's candidate. It set `VLLM_ROCM_USE_AITER_MOE=1` as well, because the workflow proposes its own candidates. The first run's candidate ID, `c1-cudagraph-full`, did not describe its change either. `c2` failed both times: `run.sh` does not pass `--max-num-batched-tokens`, the only route is a config edit, and the session denied the edit. The rerun's dispatch profile, from a rocprofv3 kernel trace of 14.7 million dispatches, puts the two `wvSplitK` variants at 30.2% of GPU time together and `fused_moe_kernel` at 12.2%. Files: `results/qwen4/tune/` (first run) and `results/qwen4/tune_rerun/` (rerun), each with its raw CSVs and workflow record.

**`mad-optimize` with `execute: true`: it ran to GEAK, and GEAK made no patch.** The first attempt ended early. The kernel step of this workflow is a counter run with five rocprofv3 passes, one per line of the compute preset, and the server restarts for each pass, about 30 minutes each. The headless session was ended by Claude Code's 10-minute background limit at 23:26 UTC, in the middle of that run, and the workflow record says `killed`. I misread the server restarts in that log as a retry loop and asked to stop it, but the session had already ended. The rerun set `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` so the session waits, and ran for about three hours:

- **Baseline:** two runs, median 5456.89 ms, spread 0.11%.
- **Top kernel:** `wvSplitK_hf_sml_<__hip_bfloat16, 64, 2, 16, 8, 2, 1>`, 17.2% of traced GPU time, 2,077,512 dispatches at about 6.53 µs each. The next were a second `wvSplitK` variant (12.9%), `fused_moe_kernel` (12.2%) and `topkGating` (5.4%).
- **Source:** not in the tree. The kernel is C++ HIP in vLLM's `csrc`. The host copy of the Python package has only its callers, such as `_custom_ops.py`.
- **Kernel card:** it lists eight dispatch shapes of `wvSplitK`, with mixed bounds. Three are latency-bound at 7% to 8% of peak bandwidth, and five are bandwidth-bound at 17% to 62%. The assembly step reports `no code object`, because the kernel is in a prebuilt library and no code object was kept.
- **GEAK:** budget 1, one round. It tried per-shape dispatch and CU-count tuning in the Python layer, and everything was within 2% noise. `wvSplitKrc` does not support batch sizes below 10, and `LLMM1` and a plain `torch` linear were slower (6.8 and 7.4 µs against 4.6 µs). `final_patch.diff` is empty, so the workflow returned `status: error` and ran no gate. No patch was kept. GEAK's report calls the bottleneck memory, while the card shows both latency-bound and bandwidth-bound shapes.

A patch for `wvSplitK` needs the C++ source and a rebuild of vLLM, which this setup cannot do. (The `fused_moe_kernel` run below did produce a patch.) To target an editable Triton kernel in the mounted Python tree instead, I added a `--kernel` option to `mad-optimize.js` (`e9c2257`, with a unit test; all 53 workflow tests pass) and ran it with `kernel: "fused_moe_kernel"` (defined in `vllm/model_executor/layers/fused_moe/fused_moe.py`). The profile phase selected `fused_moe_kernel` (#3 overall, 12.2% of traced GPU time, 828,240 dispatches, avg 11.6 µs), and the counter run produced a kernel card for three variants (7.40, 4.16, and 3.04 µs; `bound: unknown`, `wait_share` 0.46 to 0.72, assembly `ambiguous`). GEAK then stopped before starting because its fixed `eval_dir` (`~/.mad-optimize/vllm_pyt_vllm_qwen4-35b-a3b_fp8/geak_eval`) still held the earlier `wvSplitK` run, and the agent refused to overwrite it. No patch was produced and the gate had nothing to judge. Moving that directory aside and resuming from `wf_957fa6de-d4e` would run GEAK on `fused_moe_kernel` without repeating the 2.75-hour counter pass. Files: `results/qwen4/optimize/`, `results/qwen4/optimize_fused_moe/`, and `transcripts/18-qwen4-2026-12-16/exec/e4-optimize-rerun.json` and `e5-optimize-fused-moe.json`.

**`mad-optimize --kernel fused_moe_kernel`, fresh run: GEAK produced a change that passed the gate.** I moved the old `geak_eval` directory aside and started the workflow from the beginning (`e7`, about 3.5 hours). The profile, kernel card and GEAK phases all completed. GEAK's change is one new file, not a kernel edit: a Triton launch-config table for `E=256,N=512`, `device_name=AMD_Instinct_MI350X`, `dtype=fp8_w8a8`, block `[128,128]`, with one entry for each batch size from 1 to 4096. vLLM reads that file by name at start-up. The baseline runs logged `Config file not found ... Using default MoE config`, and the patched runs logged `Using configuration from .../E=256,N=512,...json`. GEAK's kernel-level geomean was 1.0789×. The workflow does not decide on it.

The workflow's own report says the patch improved median end-to-end latency by 6.35%, with a 1% noise floor, and kept it. That number is wrong. The baseline agent read the first `median_e2el` row in `perf_opt_baseline_r1.csv` and `_r2.csv`. Those `-o` files accumulate rows across attempts, so it took two rows from Dec 16 (5456.21 and 5460.43 ms). It reported a baseline median of 5458.32 ms with 0.077% spread. This run's own baseline rows were 5473.39 and 5452.37 ms. Recomputed from them, the gain is 6.42%, but the baseline ran at 16:56 and the patched runs at 20:09, three hours apart. So I reran an interleaved check with fresh file names, baseline then patched, twice. Baseline: 5474.69 and 5453.87 ms (median 5464.28, spread 0.38%). Patched: 5126.50 and 5121.39 ms (median 5123.94, spread 0.10%). The gain is 6.23%, against a 1% floor, so the keep verdict holds. Median time per output token went from 5.27 and 5.26 ms to 4.93 and 4.93 ms. Median time to first token barely moved: 75.7 ms (baseline median) against 76.2 ms (patched). Files: `results/qwen4/optimize_fused_moe_patched/`.

What the check does not show:
- **Accuracy (checked on gsm8k).** Running `vllm/pyt_vllm_qwen4-35b-a3b_fp8_gsm8k` with the host vLLM tree mounted (log confirmed `Using configuration from .../E=256,N=512,...json`) scored `0.8575 ± 0.0096` flexible-extract and `0.8757 ± 0.0091` strict-match, versus `0.8666` / `0.8643 ± 0.0094` flexible-extract and `0.8832 ± 0.0088` strict-match on the default config. Both differences are within one standard error, though at the lower edge. File: `results/qwen4/accuracy_tuned_fused_moe_gsm8k.log`.
- **The harness files.** GEAK's diff also contained `run_in_docker.sh` and `test_harness.py`, which are GEAK's workspace scripts. Only the config file reached the vLLM tree.
- **Two repeats per side, one concurrency.** The same limits as section 4.5.

**A side effect in my own config.** The first execute attempts also showed that the accuracy row I had put in the serving config, `extended.yaml`, made every serving run for this model run gsm8k afterward, and gsm8k needs the network while the profiled runs are offline. Serving medians are unaffected, but those profiled runs included the accuracy traffic, and the offline dataset fetch printed a traceback in those logs. The fix moves the row into `scripts/vllm/configs/qwen4_accuracy.yaml`, with its own registry entry, `pyt_vllm_qwen4-35b-a3b_fp8_gsm8k`, which passes `--benchmark accuracy`. A run of that entry made no serving pass and scored 0.8643. The profiled runs of the reruns have no `lm_eval` lines in their logs. The dispatch profile in section 4.4 came from a run that started before the row existed, so it is clean.

### 4.7 When the number is wrong, not slow

No Qwen4 run produced a bad number, so there was nothing for Numeric Doctor to debug here. This section runs its shipped wrong-value example to show the prompt and the result, using the flow in section 3.4. Both skills stay automatic, so a plain request starts them:

```text
debug tools/numeric-doctor/examples/inference/deepseek_mla_decode_wrong with numeric doctor
```

It opens with one line and one question, then takes a default for every other setting:

> I'll first generate a standalone mini-reproducer for the numeric failure, then root-cause and fix it, using defaults throughout. How do I run the model?

A recorded run of that example (2026-12-07, MI355X) printed no NaN, only finite wrong outputs in some runs:

| step | result |
|---|---|
| first bad op | `aiter.mla_decode_stage1_asm_fwd`, in the stock kernel `mla_dec_stage1_bf16_a16w16_subQ128_mqa128.co` |
| root cause | one `s_waitcnt vmcnt(19)` at `0x2848`, one load too loose; its six sibling waits are `vmcnt(18)` |
| fix check | three interleaved runs: stock wrong in 3 of 3, patched copy wrong in 0 of 3 (0 of 2,540 calls bad each) |

For Qwen4 the case to watch is the AITER setting from section 4.5: it swaps the MoE kernel, and the accuracy check it still needs is the first step of that. If a run returned garbage text, the next step is to hand Numeric Doctor the script that runs the model. The [README](../../tools/numeric-doctor/README.md) has the setup.

### 4.8 What was not done

- Accuracy at concurrency above 1, and for the BF16 checkpoint.
- The BF16 checkpoint: registered, not run.
- Concurrency above 1, and tensor parallel above 1.
- The kernel card, assembly, and thread trace depths for any Qwen4 kernel.
- Multi-token prediction. vLLM's model registry lists `Qwen4ExpMTP`, but I did not enable it.
- A kept GEAK patch for `wvSplitK`: GEAK ran and made none, because the kernel's C++ source is not in the mounted tree. A patch would need that source and a rebuild of vLLM.
- A GEAK patch that is more than a config file. The kept change is the tuned table, not a kernel edit.
- The `c2` candidate of `mad-tune-search`, which needs a `run.sh` and config change.
- MI300X (gfx942). Everything here is gfx950.

## 5. Setup and reproducibility

| | |
|---|---|
| GPU | AMD Instinct MI350X (gfx950), GPU 0 of 8, with no other job running (`rocm-smi` showed 0% use before the runs) |
| Host | `smci350-rck-g03-b07-03` |
| MAD | branch `mad-skills-tech-blog`, with the Qwen4 registry entries, the accuracy entry and config, and the Dockerfile from this draft. The FastWAM reorganization and the Qwen4 registration are in `e01bf4f`; the accuracy entry and results in `4c2e598`; the gate and wait-loop fixes in `4892740`, which the reruns used |
| madengine | `2.4.0.post211+g9fb22a9.d20261216`. The repo pins 2.3.0 |
| Base image | `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8`, digest `sha256:ea5b6b6861252c8fc048353626b7df3809ecea01918f60ba8caec72014d1adac` |
| vLLM, PyTorch | `0.35.0rc1.dev928+g44d15cc43`, `2.14.0+rocm10.1.0`, Python 3.14, Triton `3.8.0`, `amd-aiter` `0.1.31.post1` |
| Weights | `Qwen/Qwen4-35B-A3B-FP8`, snapshot `96ea0a8503cae69ab63ba4710bce595e50d2998e`, mounted from a host directory, offline |
| Headless session | Claude Code 2.1.332, one continuous session for the four plan prompts |
| Raw files | `docs/blog/results/qwen4/` (`gate/`, `profile/`, `tune/`, `tune_rerun/`, `optimize/`, `optimize_fused_moe/`, `optimize_fused_moe_patched/`, the gsm8k logs), `docs/blog/transcripts/18-qwen4-2026-12-16/` |
| Kept tuned config | `vllm/model_executor/layers/fused_moe/configs/E=256,N=512,device_name=AMD_Instinct_MI350X,dtype=fp8_w8a8,block_shape=[128,128].json`, in the host copy `/home/ysha/qwen4_src/vllm` (mounted over the container's vLLM). It is not in git. The diff is in `results/qwen4/optimize_fused_moe_patched/final_patch.diff` |

Each timing is a single `madengine run` of ten requests, so a run has no spread of its own. The spread in this post is across runs. Run 1 came first, the dispatch profile second, and the other four alternated baseline and AITER on the same GPU. `rocm-smi` showed 0% use on all eight GPUs before the profile run. The profile run used rocprofv3 and is not a benchmark.

To repeat section 4.3, mount a Hugging Face cache that holds the FP8 snapshot and run:

```bash
bash .claude/skills/mad-common/mad-run.sh start q4-base -- madengine run --tags pyt_vllm_qwen4-35b-a3b_fp8 \
  --live-output -o perf_q4.csv --additional-context '<the context in section 4.2>'
bash .claude/skills/mad-common/mad-run.sh wait q4-base
```

Add `"VLLM_ROCM_USE_AITER": "1"` to `docker_env_vars` for the candidate.

To repeat the accuracy check, run the entry that has its own config:

```bash
bash .claude/skills/mad-common/mad-run.sh start q4-gsm8k -- madengine run --tags vllm/pyt_vllm_qwen4-35b-a3b_fp8_gsm8k --live-output
bash .claude/skills/mad-common/mad-run.sh wait q4-gsm8k
```

## 6. Does the recipe carry over?

As I read the vLLM recipe for this model, two of its options are NVIDIA-oriented: an NVFP4 KV cache and a Rust front end (`VLLM_USE_RUST_FRONTEND`). Neither is used here. The FP8 checkpoint with the default KV cache dtype ran on MI350X without them.
