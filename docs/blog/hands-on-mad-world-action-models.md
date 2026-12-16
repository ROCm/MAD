# Hands-on MAD skills, agents, and workflows: World Action Models

MAD (Model Automation and Dashboarding) is AMD's catalog of AI workloads, plus the `madengine` CLI that builds and runs them on Instinct GPUs. This post is about MAD's agent layer: skills, agents, and workflows that turn the benchmark, profile, tune, and report loop into prompts. It first shows the whole set and how the parts work. Then it uses them on one workload, FastWAM, a world action model, on one AMD Instinct MI350X (gfx950).

The fast kernels in the hands-on part come from [`faster-action-models`](https://rocm.blogs.amd.com/artificial-intelligence/faster-action-models/README.html), which ships a GEAK-optimized kernel tree for FastWAM. MAD did not write those kernels. MAD measured them, explained where the time goes, and tested four further changes. Tables label two sessions: the **Nov 5 run**, which holds the reference numbers, and a **Dec rerun** (Dec 15 prompts and a Dec 16 `mad-optimize` run) that repeats them. [Section 5](#5-setup-and-reproducibility) lists what matched and what did not.

## Key takeaways

- **Skills, agents, and workflows split the work.** A skill is a procedure, an agent carries it out, and a workflow fans it out and makes the keep decision in code. All three run through one harness: a `performance:` line per run, one profiler per run, and one GPU lock.
- **The released GEAK ladder reproduces on MI350X.** The published MI355X times are 222.55 ms eager, 24.17 ms for the shipped GEAK tree (9.2×), and 9.59 ms at 2 denoising steps (about 23×). The same arms on one MI350X measure 225.90, 24.85, and 9.99 ms on Nov 5, and 224.82, 24.89, and 9.91 ms in the Dec rerun. MAD measured this tree. It did not create the 9×.
- **The warm profile names the real hotspot.** A cold trace says `triton_mm` is 66% of kernel time, but that is `torch.compile` autotuning. After a warm cache the top kernel is `_fw_skmm_kernel`, at 14.8% on Nov 5 and 12.7% on Dec 16. Its kernel card says bandwidth-bound (28.3% of peak bandwidth, 2.2% of peak matrix throughput, the same in both captures), and a thread trace shows both of its compiled variants spend most cycles waiting on global loads.
- **The keep rule refuses kernel-only wins.** Two budget-1 GEAK edits make the split-K multiply about 4% faster on its own kernel test, but four model samples a side put both within 0.6% of the shipped tree, inside the noise. A third and a fourth `mad-optimize` run found nothing to keep. TunableOp is not kept. Pinning the eager arm to NUMA-local cores cleared the rule once (3.6%) but did not repeat, so the post does not recommend it.
- **A 40-task smoke stays in the same range as the published evaluation.** GEAK at 2 steps solved 40 of 40 tasks and eager solved 37 of 40, one trial each. The published MI355X evaluation, a mean of 11 full LIBERO runs, is 96.86% for GEAK and 97.00% at 2 steps. The smoke is consistent with that range. It is not that evaluation.

Every prompt that reproduces a section is in the [companion appendix](hands-on-mad-world-action-models-appendix.md), which also holds the longer evidence. Three prompts stay in this post, where the prompt is the lesson.

## 1. Motivation

Tuning a model on a GPU is a loop. Build the image, run it, read a number, find the hot kernel, change something, run again, and decide whether the change was real. The traps in that loop are quiet: the run still finishes and prints a number. This post meets five of them on one model:

| Trap | What happened here | Section |
|---|---|---|
| A cold-cache profile measures compilation | `triton_mm` looked like 66% of kernel time; the warm trace names a different kernel | 4.4 |
| A counter run can hang the profiler | the eager arm stalls under counters until launches are serialized | 4.4 |
| A kernel-test win does not reach the model | about 4% faster on the kernel test, within 0.6% on the model | 4.5 |
| A gain on one run does not repeat | CPU pinning gave 3.6%, 3.6%, then −0.4% | 4.5 |
| A wrong number has no timing symptom | a finite but wrong output, found only by replaying the op | 4.7 |

An agent without a harness can walk into each of these and still write a confident summary. MAD puts the conventions where the agent cannot skip them: a one-line output contract, one profiler per run, a keep rule computed in code, a host-wide GPU lock, and a read-only report skill. The agent still does the reading and the proposing. The harness does the bookkeeping.

**Why FastWAM.** `faster-action-models` publishes a kernel tree and its times, so there is a known ladder to reproduce, a real hotspot to find, and a bounded question: would one more kernel edit be worth keeping?

**What this post does not claim.** It does not claim a new speedup. The 9× belongs to the kernel tree `faster-action-models` ships. MAD's part is a measurement anyone can repeat and a rule that refuses changes it cannot confirm.

## 2. What MAD skills are: the full picture

MAD has three layers over one harness. A **skill** is a procedure: a `SKILL.md` that an agent follows. An **agent** carries it out in its own context. A **workflow** is a script that fans a job out across models or candidates and computes the keep decision in code. Under all three sits `madengine`: one Docker build and run per model, with the `performance:` line parsed into `perf.csv`.

![The full set. Skills on the left fork to three agents or run in the main session. Workflows on the right are the fan-out version of the run and tune jobs. All of them share the same helpers and end in madengine, Docker, and the GPU.](figures/mad-overview.svg)

| Skill | Starts | Runs in | What it does | Used in |
|---|---|---|---|---|
| `mad-add-model` | explicit | main session | Guided model addition: registry entry, Dockerfile, run script, validation | 4.2 |
| `mad-generate-dockerfile` | explicit | main session | Render a Dockerfile from a framework template | not used |
| `mad-validate-model` | automatic | main session | GPU-free lint of every registry, its files, and the output contract | 4.2 |
| `mad-benchmark` | explicit | `mad-benchmark-runner` | Build and run a madengine benchmark | 4.3, 4.6 |
| `mad-profile` | explicit | `mad-benchmark-runner` | Profile at the operator, dispatch, kernel, assembly, PC-sampling, or thread-trace depth | 4.4 |
| `mad-tune` | explicit | `mad-tuner` | Measure-change-measure tuning loop | 4.5 |
| `mad-report` | automatic | `mad-perf-analyst` | Summarize or compare results; read-only | 4.3, 4.6 |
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

## 4. Hands-on: FastWAM on one MI350X

![The hands-on part. Each box names the section, the MAD piece, and one result.](figures/hands-on-roadmap.svg)

### 4.1 The workload

FastWAM predicts how the scene may evolve with a video model, then denoises a chunk of robot actions conditioned on that prediction. The two models share attention. At inference the predicted video is not displayed.

![A VLA maps observations to an action. A WAM predicts the scene, then selects the action. FastWAM is the lower path.](figures/vla-vs-wam.svg)

The post compares four latency arms:

- **eager**: PyTorch eager, the unmodified baseline.
- **compile**: `torch.compile`, the compiler step.
- **GEAK**: the GEAK kernel tree shipped with `faster-action-models`, at 10 denoising steps.
- **GEAK at 2 steps**: the same tree with fewer denoising steps. A 40-task smoke checks that episodes still finish.

### 4.2 Register and validate the model

Every FastWAM arm is one entry in `scripts/pyt_fam/models.json`, and all of them share one image and one run script. The image clones `AMD-AGI/faster-action-models` at a fixed commit. FastWAM's own launchers start a container, but madengine has already started one, so the run script calls the in-image Python entry points directly. It ends by printing one `performance: <value> <unit>` line. Latency is in `ms`, lower is better. Accuracy is `success_rate`, higher is better.

A new arm is one more object in that registry. Paths are relative to the registry directory, and madengine appends `.ubuntu.amd.Dockerfile` to the `dockerfile` prefix:

```json
{
  "name": "pyt_fam_fastwam_rollout",
  "dockerfile": "../../docker/pyt_fam",
  "scripts": "run.sh",
  "url": "",
  "n_gpus": "1",
  "owner": "mad.support@amd.com",
  "training_precision": "",
  "timeout": 14400,
  "tags": ["pyt", "pyt_fam", "inference", "fam", "fastwam", "rollout"],
  "args": "--mode frames"
}
```

`/mad-add-model` asks for the name, the repository, the GPU count, the precision, and the owner, then checks that the name is unused before it writes. The validator checks the registry without a GPU:

```text
$ python3 tools/validation/model_config_validator.py --model pyt_fam_fastwam_latency
✅ All validation checks passed!
```

### 4.3 Benchmark: the latency ladder

This table reproduces the GEAK tree that `faster-action-models` already ships, run on one MI350X. It is not a new optimization. One container times all four arms in three interleaved rounds. On Nov 5 nothing else ran on the node. The Dec rerun used the same prompt on a shared node, where other tenants' jobs held GPU memory during parts of the rerun. Spread is `(max − min) / median`.

| arm | Nov 5 rounds (ms) | Nov 5 median (ms) | spread | vs eager | Dec 15 median (ms) | vs eager |
|---|---|---:|---:|---:|---:|---:|
| eager | 218.486, 225.903, 227.042 | 225.90 | 3.79% | 1.00× | 224.82 | 1.00× |
| compile | 88.426, 90.262, 94.789 | 90.26 | 7.05% | 2.50× | 88.43 | 2.54× |
| GEAK | 24.722, 24.848, 24.980 | 24.85 | 1.04% | 9.09× | 24.89 | 9.03× |
| GEAK at 2 steps | 9.952, 9.990, 10.041 | 9.99 | 0.89% | 22.61× | 9.91 | 22.68× |

![Median latency of the four arms in the Nov 5 run and the Dec 15 rerun, with the speedup over eager in each session.](figures/latency-ladder-two-sessions.svg)

The two sessions agree: every Dec 15 median is within 2.1% of the Nov 5 median, and compile, whose rounds spread the most, moved the most. Two more Nov 5 runs of the same container agree too ([table](hands-on-mad-world-action-models-appendix.md#b-the-latency-ladder-later-runs-section-43)). On this GPU, GEAK is 3.63× faster than `torch.compile` on Nov 5 and 3.55× on Dec 15, in the same band as the published MI355X comparison. The two machines are not the same measurement, and the post does not treat the small gap between them as a result.

That speedup belongs to the kernel tree `faster-action-models` ships. The published write-up attributes it to HIP graph replay, wider projections, less dispatch and data movement, and a fixed-shape VAE, not to one kernel edit. MAD's part is a measurement anyone can repeat.

Before any of those cells spend GPU time, the sweep can be planned. Plan mode prints one command per cell and runs nothing: 4 cells planned, 0 ran. A bad tag fails there too. Adding the unregistered `pyt_fam_dit4dit` gives that cell `error: No models found corresponding to the given tag`, and the other four stay planned.

**Prompt: plan the sweep, then read the table**

```text
Run the mad-benchmark-sweep workflow. Use the Workflow tool. scriptPath is .claude/workflows/mad-benchmark-sweep.js. args must be a JSON object, not a string:

{"tags":["pyt_fam_fastwam_eager","pyt_fam_fastwam_compile","pyt_fam_fastwam_geak","pyt_fam_fastwam_geak2"],"execute":false,"additionalContext":{"docker_mounts":{"/myworkspace/fam_cache":"<host-weights-dir>"},"docker_env_vars":{"FAM_CACHE":"/myworkspace/fam_cache"}}}

Replace <host-weights-dir> with the directory that holds the weights. Do not run madengine run. Quote the four cell commands and the headline. Expect 4 cells planned and 0 ran.
```

Then `/mad-report` reads the multiple-results output of the latency run and reports the four medians. The prompt is in the appendix.

### 4.4 Profile: from the operator down to one kernel

`/mad-profile` runs one depth per run. The depths in this section go from the operator down to the compiled instructions.

#### Operator: where eager spends its time

On the eager arm, the operator depth asks which kinds of PyTorch operations take the GPU time. It uses a 2-second profiler window after a 25-second warm-up. This is the Nov 5 capture. The Dec rerun did not reproduce it: the profiler trigger missed the window.

![Eager kernel time by category in a 2-second window. Elementwise operations are about half.](figures/operator-mix-undated.svg)

| category | share of kernel time |
|---|---:|
| elementwise | 49.68% |
| GEMM | 25.01% |
| reduce | 8.56% |
| attention (SDPA) | 8.10% |
| normalization | 3.49% |
| other | 3.09% |
| convolution | 2.07% |

The GPU is idle for 67% of that window. Eager mode issues many small kernels, one PyTorch operation at a time, and the GPU waits for the host in between. The dispatch depth agrees: no single kernel takes more than 9.1% of eager GPU time. The top kernel is a hipBLASLt GEMM, followed by a mean reduction, attention, and an elementwise multiply, each near 8%.

That top GEMM has a kernel card too: bandwidth-bound at 13.2% of peak bandwidth and 1.3% of peak matrix-core throughput, 7.16 µs under counters. A replay of the same two `F.linear` shapes outside the model gives 7.44 µs and the same bound ([table and script](hands-on-mad-world-action-models-appendix.md#c-the-top-eager-gemm-measured-inside-the-model-and-replayed-section-44)). With 32 rows it cannot fill the GPU, so speeding up this one GEMM would not change the picture. Fusing operations and replaying them as graphs, which `torch.compile` and the GEAK tree do, removes the gaps between launches.

Counter collection on this arm hangs at the GPU-to-CPU copy at the end of an inference unless launches are serialized. `kernel-tools.py context --serialize` sets `AMD_SERIALIZE_KERNEL=3`, which makes the host wait after every launch. With it, a 25-warm-up, 40-timed-inference run finished in about 9 minutes; before, it ran for more than 30 and wrote no counter file. The root cause, in rocprofiler-sdk or the HSA runtime, is still open ([experiment](hands-on-mad-world-action-models-appendix.md#d-where-the-eager-counter-stall-shows-up-section-44)).

#### Dispatch: the GEAK tree's hotspot, and the cold-trace trap

The GEAK arm is already about 9× faster than eager. The next question is which kernel inside it is worth optimizing, and the first answer was wrong.

**The trap.** The first dispatch capture on the GEAK arm put `triton_mm` at 66% of kernel time. That capture started with an empty compile cache. On a cold `torch.compile` run, `triton_mm` is Inductor timing autotune candidates, and those candidates never run again once the cache is warm. GPU utilization over that capture was 5.4%, because it included startup. Optimizing `triton_mm` would have chased compile time, not inference.

![Perfetto timeline of the cold GEAK capture, about 75 seconds. Queue 3 holds the kernels.](figures/perfetto-dispatch-overview.png)

**The fix: warm first, then rank.** `/mad-profile` runs the model once to fill the compile cache, then takes a rocprofv3 kernel trace and ranks kernels by GPU time. It uses rocprofv3 rather than the lighter `rocm_trace_lite`, because `rocm_trace_lite` does not see kernels replayed from HIP graphs, and the GEAK tree replays many of them. The Nov 5 warm trace recorded 335,680 kernel launches, and the Dec 16 trace 395,246:

| kernel | launches (Nov 5 / Dec 16) | Nov 5 share, average | Dec 16 share, average |
|---|---:|---:|---:|
| `_fw_skmm_kernel` | 58,680 / 58,680 | 14.8%, 4.85 µs | 12.7%, 4.91 µs |
| `_fw_skpost_kernel` | 57,376 / 57,376 | 13.5%, 4.53 µs | 11.8%, 4.66 µs |
| `FillFunctor<int>` (PyTorch fill) | 30,694 / 67,362 | 4.1%, 2.58 µs | 9.7%, 3.27 µs |
| fused addmm and layer norm | 19,560 / 19,560 | 7.8%, 7.64 µs | 6.9%, 7.96 µs |
| `_fw_qrms_attn_kernel` | 19,560 / 19,560 | 7.6%, 7.42 µs | 6.4%, 7.43 µs |
| `_fw_attn_kernel` | 23,580 / 23,580 | 7.4%, 6.05 µs | 6.3%, 6.01 µs |

![Share of GPU kernel time for nine kernels in the Nov 5 and Dec 16 warm traces. _fw_skmm_kernel is first in both.](figures/kernel-share-two-captures.svg)

No kernel dominates, and `_fw_skmm_kernel` is first in both. It is a split-K matrix multiply: it splits the long inner dimension across workgroups, and a second kernel adds the partial results. The model's own kernels in the table launch the same number of times in both captures. The one that changed is PyTorch's `FillFunctor<int>`, which went from 10th to 3rd place, so most other shares fell. A Dec 15 capture on the first host had it at 9.5–10.4%, so the host does not explain it. The Dec 15 `perf.csv` records a different base-image digest than the Nov 5 run (`227e834…`, not `a223aee…`). The cause is not checked.

#### Kernel and assembly: why that kernel is slow

The kernel depth collects hardware counters for that one kernel and reduces them to a kernel card. The card's duration is the median launch time. Under counters that median is 4.32 µs. In the Nov 5 kernel trace, with no counters, the same kernel's median is 4.80 µs and its mean is the 4.85 µs in the table above, so the counter run is 10% faster. The bandwidth and matrix-core rows come from the counter run, so the card uses that run. The Dec 16 card, from a new counter run, matches it:

| | `_fw_skmm_kernel`, Nov 5 | `_fw_skmm_kernel`, Dec 16 |
|---|---|---|
| duration under counters | 4.32 µs | 4.32 µs |
| achieved bandwidth | 28.3% of the MI350X peak (8.0 TB/s) | 28.3% |
| achieved matrix-core throughput | 2.2% of peak | 2.2% |
| bound | bandwidth | bandwidth |
| PC sampling | 67% of samples waiting on memory (`s_waitcnt`) | not repeated |

The bandwidth and matrix-core rows are rocprofv3 hardware counters. The wait row is rocprofv3 PC sampling of the running kernel. A Dec 15 PC-sampling run started from a cold cache, so it sampled `triton_mm` instead of `_fw_skmm_kernel`: warm first, then sample. The assembly listing is a third view: it disassembles the code object that the counter run kept, which is the compiled GPU kernel.

The name `_fw_skmm_kernel` covers two compiled variants, one for each K shape. The counter run measured both: 39,120 launches of the K=3072 variant and 19,560 of the K=4096 variant, a 2:1 split, and the card is their launch-weighted average. The assembly listing has 240 instructions for K=3072 and 289 for K=4096, with 24 and 32 matrix instructions, in both captures. The thread-trace report counts the same two code objects at 298 and 347 instructions, 58 more each, because the two tools count differently. Its matrix counts agree with the listing (24 and 32), and it gave the same 298 and 347 on Nov 5 and Dec 15. Compare counts from one tool only.

#### Thread trace: where each variant's cycles go

A rocprofv3 thread trace (`--att`) shows each variant instruction by instruction. It traced six launches of each on one compute unit, over kernel iterations `[300-305]`, and saved the code object each launch ran. rocprofv3 documents this mode for MI200 and MI300; on gfx950 it completed. Both saved code objects are byte-identical to the Triton builds the assembly listing disassembled. `/mad-profile <tag> thread_trace` runs these flags through the profiler shim, and the table below is that depth's output:

```text
rocprofv3 --kernel-trace --att --att-target-cu 1 \
  --kernel-include-regex '^_fw_skmm_kernel$' --kernel-iteration-range '[300-305]'
```

| | K=3072, Nov 5 | K=3072, Dec 15 | K=4096, Nov 5 | K=4096, Dec 15 |
|---|---:|---:|---:|---:|
| traced cycles in `s_waitcnt` | 60% | 62% | 67% | 68% |
| stall cycles in `s_waitcnt` | 76% | 78% | 86% | 88% |
| traced cycles in MFMA | 2.0% | 1.8% | 2.6% | 2.6% |

![Both variants spend most of their traced cycles in s_waitcnt. Matrix instructions are the thin orange sliver. Nov 5 values.](figures/variant-wait.svg)

The `s_waitcnt` instructions that cost the most wait on global loads (`vmcnt`). Both variants spend their time waiting for memory, which matches the PC-sampling row.

The kernel does little arithmetic for each byte it moves: 22.9 FLOP per byte, against a ridge point of 288 on this GPU. More matrix-core work would not help. The published 9.2× came from cutting launches and data movement across the model. What is left for a further edit is the same kind of change at a smaller scale: fewer bytes, or folding the split-K combine, which the model runs in `_fw_skpost_kernel`, into the multiply. Retuning the tile of this one kernel cannot repeat the 9×.

The prompts for the kernel and thread-trace depths are in the appendix.

### 4.5 Keep or drop: four changes through the gate

Four changes went through the rule in section 3.3: two GEAK edits, a TunableOp setting, and CPU pinning.

#### A GEAK kernel patch (`mad-optimize`, budget 1)

`mad-optimize` hands the top kernel to GEAK with one attempt. GEAK edits the kernel, times the edit on its own kernel test, and commits it only if that test verifies it at least 2% faster. Then the whole model goes through the keep rule. Four budget-1 runs reached GEAK:

- In its first run, GEAK retuned two defaults, the split-K reduction and the tile size for the K=4096 shape. It verified the edit at 1.0378×, the geometric mean of 1.0476× at K=3072 and 1.0282× at K=4096, and committed it.
- In a later run, GEAK tried half as many splits and a narrower tile. It verified that one at 1.0142× and dropped it under the 2% bar. A third run tried deeper pipelining and found nothing.
- The fourth, on Dec 16 on a free node, ran the whole workflow. The profile named `_fw_skmm_kernel` (12.7% of GPU time, bandwidth-bound) and two clean baseline runs had a median of 24.55 ms, spread 0.19%. GEAK spent the budget, reported speedup 1.0 with `workload_aligned` false, and wrote no patch, so the kernel test and the four-sample gate did not run. It is a null result. The attempt before it stopped earlier: the Workflow tool refused the GEAK script because it sits outside the repo, and `geak-run.sh` now passes `--add-dir` for it.

GEAK's kernel test times the shipped kernel and the edit in separate runs. Timed in alternation in one process on a quiet GPU, both edits are real: 1.046× for the first patch and 1.041× for the later edit, and 1.058× and 1.062× when the weights rotate through more memory than the GPU's 256 MB last-level cache. Then the model ran four times per side under the same keep rule, alternating the shipped tree with each edit. That gate ran outside the workflow, because GEAK had dropped the later edit before `mad-optimize` reached its own gate.

![Both GEAK edits are about 4% faster on the kernel test, timed in alternation. Four GEAK-arm model samples per side put both within 0.6% of the shipped tree, inside the noise, so neither is kept.](figures/optimize-budget-undated.svg)

| edit | arm | shipped (ms) | edited (ms) | gain | noise | kept |
|---|---|---:|---:|---:|---:|---|
| first patch | GEAK | 24.69 | 24.70 | −0.1% | 3.6% | no |
| first patch | GEAK at 2 steps | 9.86 | 9.80 | 0.5% | 1.3% | no |
| later edit | GEAK | 24.69 | 24.55 | 0.6% | 5.1% | no |
| later edit | GEAK at 2 steps | 9.86 | 9.82 | 0.3% | 1.6% | no |
| later edit, Dec 15 rerun | GEAK | 24.58 | 24.78 | −0.8% | 2.1% | no |

Each entry is the median of four runs; the first four rows are Nov 5 and the last is the Dec 15 repeat. Neither edit moves the model, and the kernel card says why. The kernel test times `fastwam::skmm` as a standalone op, `_fw_skmm_kernel` then `_fw_skred_kernel`. In the model, 57,376 of the 58,680 skmm calls add their partials inside `_fw_skpost_kernel` instead, and `_fw_skred_kernel` runs 1,304 times, 0.31% of GPU time. The first patch's K=3072 gain came entirely from the `_fw_skred_kernel` setting. And `_fw_skmm_kernel` is 14.8% of GPU kernel time (12.7% on Dec 16), so even a 6% gain on it is worth under 1%. The 2-step smoke with the later edit solved 40 of 40 tasks on Nov 5 and 39 of 40 on Dec 15, so the change does not break the arm. It just does not make it faster.

An earlier comparison of the first patch, two samples a side, was inconclusive: one patched sample took 35.88 ms. The four-sample measurement shows no slowdown, so that result is "not kept," not a regression. A later attempt has to cut launches or bytes on the model's own path. Another pass over the same tile defaults is the change this gate already refused.

**Prompt: plan the optimization, without spending the budget**

```text
Run the mad-optimize workflow in plan mode. Use the Workflow tool. scriptPath is .claude/workflows/mad-optimize.js. args must be a JSON object, not a string:

{"tag":"pyt_fam_fastwam_geak","smokeTag":"pyt_fam_fastwam_geak2_smoke","budget":1,"repeats":2,"execute":false,"additionalContext":{"docker_mounts":{"/myworkspace/fam_cache":"<host-weights-dir>"},"docker_env_vars":{"FAM_CACHE":"/myworkspace/fam_cache"}}}

Do not run madengine run. Do not spend the budget. Quote the commands it plans and confirm execute is false.
```

To spend the budget, send the same object with `"execute": true`. The prompts for the tuning search, the TunableOp lever, pinning, and the by-hand GEAK gate are in the appendix.

#### A GEMM setting (`mad-tune-search`)

In plan mode, `mad-tune-search` proposes one lever from the evidence it finds. On Nov 5 it found no dispatch rank in its own run directory, proposed fewer denoising steps, and flagged that lever itself: it needs a code change and an accuracy check. On Dec 15 it proposed `FAM_HIP_GRAPH=1` instead, which this post did not measure and which probably changes nothing. Plan output varies from run to run.

The lever measured here is `PYTORCH_TUNABLEOP_ENABLED=1`, which lets PyTorch time rocBLAS and hipBLASLt GEMM solutions and pick the fastest. It changes no tracked file. Both sessions ran it on the GEAK arm, two clean baseline runs and two candidate runs:

| session | baseline (ms) | candidate (ms) | change | spread | kept |
|---|---|---|---:|---:|---|
| Nov 5 | 24.50, 25.23 | 24.87, 24.52 | 0.7% faster | 2.95% | no |
| Dec 15 | 24.48, 24.36 | 24.70, 25.44 | 2.7% slower | 3.0% | no |

Both are inside the spread, so TunableOp is not kept, and the direction differs between sessions, which is what noise looks like. The GEAK tree's hot matrix multiplies are its own Triton kernels, which TunableOp does not touch.

One measurement tip from these runs: `madengine run -m <manifest>` reuses profiling tools a previous run saved into the same manifest. Pass `"tools": []` in the additional context for a clean measurement.

#### CPU pinning (`docker_cpus`)

madengine pins a container to CPU cores when the additional context has a `docker_cpus` key. The eager arm waits on the host, so the cores it runs on can matter. On GPU 0, with nothing else on the node, the four-arm run alternated unpinned and pinned to GPU 0's NUMA-local cores, 0–15 and their SMT siblings, two runs each:

| arm | unpinned (ms) | pinned (ms) | gain | noise | kept |
|---|---|---|---:|---:|---|
| eager | 226.91, 224.45 | 218.41, 216.62 | 3.6% | 1.1% | yes, first run only (see below) |
| compile | 88.26, 94.18 | 86.31, 86.89 | 5.1% | 6.5% | no |
| GEAK | 24.53, 24.86 | 24.42, 24.84 | 0.3% | 1.7% | no |
| GEAK at 2 steps | 9.99, 9.81 | 9.84, 9.80 | 0.8% | 1.8% | no |

Each entry is the median of three rounds, and noise is the larger spread of the two sides, with the 1% floor. In this first run, pinning cleared the rule for eager only. Compile's rounds vary more than its gain, and the GEAK tree replays HIP graphs, so it issues few launches from the host and does not move. Two eager-only repeats followed. The first, three runs a side on Nov 5, measured the same 3.6% gain (227.54 ms unpinned, 219.28 ms pinned), but one unpinned run took 247.16 ms, so its noise is 9.7% and it does not clear the rule. The second, two runs a side on Dec 15, measured 219.03 ms unpinned and 219.97 ms pinned, 0.4% slower, so it is rejected. Across the eager runs the pinned gain was 3.6%, 3.6%, and −0.4%. That is not stable enough to recommend, and this post does not recommend pinning. The latency table above stays unpinned, like the published one.

### 4.6 Check the output: smokes, rollouts, and a second checkpoint

Fewer denoising steps are only useful if the robot still succeeds. These smokes run one trial of each of 40 LIBERO tasks, 10 per suite. They are a check that a broken kernel did not land, not the published accuracy study. That study reports the mean of 11 full LIBERO runs on an MI355X: 96.86% for the shipped GEAK tree and 97.00% at 2 denoising steps. Higher `success_rate` is better:

| arm | spatial | object | goal | long | success_rate, Nov 5 | success_rate, Dec 15 |
|---|---:|---:|---:|---:|---:|---:|
| eager | 9/10 | 10/10 | 10/10 | 8/10 | 0.925 | 0.925 |
| GEAK at 2 steps | 10/10 | 10/10 | 10/10 | 10/10 | 1.000 | 1.000 |

The suite columns are from Nov 5. Eager missed three tasks: one spatial and two long-horizon. GEAK at 2 steps solved all 40. The three earlier eager smokes solved all 40. Three misses in 40 single-trial episodes is consistent with the published 97% at this sample size, and does not measure a difference between the two arms.

`pyt_fam_fastwam_rollout` saves frames from four tasks, one per suite, for both arms. All eight episodes succeeded, and the Dec 15 rerun solved all eight again. The top row is eager, and the bottom row is GEAK at 2 steps. Two of the four are here, and the other two are in the appendix:

![Spatial: pick up the black bowl next to the ramekin and place it on the plate. Eager on top, GEAK at 2 steps below. Both finished.](figures/rollout-spatial.png)

![Long: put both the cream cheese box and the butter in the basket. Eager on top, GEAK at 2 steps below. Both finished.](figures/rollout-long.png)

**A second checkpoint: CAE-FastWAM.** CAE-FastWAM (`amd/CAE-FastWAM`) is a different checkpoint, so it is its own model, `pyt_fam_cae_fastwam_latency`, not a fifth sweep cell. The run uses the `cae-fastwam` tree at 10 denoising steps with compile enabled. Three Nov 5 runs measured 13.59, 13.59, and 13.61 ms. The published MI355X figure for GEAK plus the Compact Action Expert at 10 steps is 12.82 ms, with 97.28% success over full LIBERO runs. These samples are a latency check on a different GPU. They do not reproduce that success rate. The Dec 15 rerun measured 68.23 ms in one run, about five times higher. It was the first use of this checkpoint on that host, so a cold compile cache is a possible cause, not checked. It is one run, and the Nov 5 numbers stay until it is repeated on a warm cache.

### 4.7 When the number is wrong, not slow

No FastWAM run produced a bad number, so there was nothing for Numeric Doctor to debug here. This section runs its shipped wrong-value example to show the prompt and the result, using the flow in section 3.4. Both skills stay automatic, so a plain request starts them:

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

It is the next step if a GEAK edit ever fails the smoke or returns non-finite output: hand it the script that runs the model, and keep the patch out of the tree until the root cause is known. The [README](../../tools/numeric-doctor/README.md) has the setup.

## 5. Setup and reproducibility

| | |
|---|---|
| GPU | AMD Instinct MI350X (gfx950), one per run, on an 8-GPU host |
| CPU | 2 × AMD EPYC 9575F. The latency table is unpinned. The parallel runs are pinned with `docker_cpus` to the cores on their GPU's NUMA node |
| MAD | `ROCm/MAD` `develop` at `0bd36fd` (2026-12-14), plus the `pyt_fam` registry (`scripts/pyt_fam`, `docker/pyt_fam`) from the pull request that carries this post. `pyt_fam` is not on `develop` yet |
| Base image | `rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.11.0`, digest `sha256:a223aee17aef5d21c3b9f63436dd19d27d1c665ec8b2f40011c9546cabae2a80` (Nov 5) |
| PyTorch | `2.11.0+rocm7.14.0` |
| Model source | `AMD-AGI/faster-action-models` @ `a5fa731` |
| Weights | released FastWAM and CAE-FastWAM checkpoints, mounted from a host directory at `/myworkspace/fam_cache` |
| Benchmark | LIBERO in simulation, one trial per task |

**How the Nov 5 numbers were measured.** The latency table, the pinning comparisons, and the GEAK model gate ran one at a time on GPU 0, with no other job on the node, and only the pinned runs used `docker_cpus`. The profiles, kernel cards, smokes, rollouts, and TunableOp ran at the same time on separate GPUs, each pinned to its GPU's NUMA-local cores. Transcript 16 in `docs/blog/transcripts/` lists every run, and `docs/blog/results/r6/` holds the raw files.

**The Dec rerun.** The Dec 15 prompts ran in one Claude Code 2.1.316 session on MAD `bd4fe04`, which merges upstream `develop` at `0bd36fd`, on the same host as Nov 5 and shared with other tenants. The host runs madengine 2.4.0, while the pin is 2.3.0. The Dec 15 `perf.csv` records the base-image digest as `227e834…`, not the `a223aee…` above, so the image was pulled again or changed. The Dec 16 `mad-optimize` run used another host of the same cluster (`smci350-rck-g03-b07-03`), free of other jobs, and its raw files are in `docs/blog/results/r7-2026-12-16/`. Transcript 17 in `docs/blog/transcripts/17-rerun-2026-12-15/` holds the prompts, replies, and logs, and `docs/blog/results/README.md` maps every dataset.

| Item | Nov 5 run | Dec rerun | Verdict |
|---|---|---|---|
| Latency medians, eager / compile / GEAK / GEAK at 2 steps (ms) | 225.90 / 90.26 / 24.85 / 9.99 | 224.82 / 88.43 / 24.89 / 9.91 | reproduces, within 2.1% |
| Top dispatch kernel | `_fw_skmm_kernel`, 14.8% | `_fw_skmm_kernel`, 12.7% | same kernel; `FillFunctor<int>` grew from 4.1% to 9.7% |
| Kernel card | 4.32 µs, 28.3% bandwidth, 2.2% MFMA | 4.32 µs, 28.3%, 2.2% | reproduces |
| Assembly (K=3072 / K=4096) | 240 / 289 instructions, 24 / 32 MFMA | 240 / 289, 24 / 32 | reproduces |
| Thread trace, `s_waitcnt` share | 60% / 67% | 62% / 68% | reproduces |
| TunableOp | 0.7% faster, not kept | 2.7% slower, not kept | same verdict, direction differs |
| GEAK edit through env vars | 0.6% faster, not kept | 0.8% slower, not kept | same verdict |
| Eager CPU pinning | 3.6% gain, kept once | −0.4% | not reproduced; not recommended |
| Smokes (eager / GEAK at 2 steps) | 0.925 / 1.000 | 0.925 / 1.000 | reproduces |
| Rollouts | 8 of 8 | 8 of 8 | reproduces |
| `mad-optimize` execute | GEAK committed one patch; the four-sample gate did not keep it | null result: no patch | no new patch |
| CAE-FastWAM latency | 13.59, 13.59, 13.61 ms | 68.23 ms, one run | not comparable |
| Eager operator profile | captured | trigger missed the window | open: repeat with a longer warm-up |
| PC sampling | 67% waiting, warm | sampled `triton_mm`, cold | open: warm first |
| `mad-benchmark-sweep` GEAK cell | 24.71 ms | reported an earlier run's value | open: rerun the cell |
| `mad-tune-search` plan | fewer denoising steps | `FAM_HIP_GRAPH=1` | plans vary |

An earlier Dec 15 `mad-optimize` attempt on the shared node never reached GEAK: other tenants held every GPU at 97–98% of memory, and the baseline or warm run ran out of memory.

If Docker Hub refuses to pull the base image, build from a local copy with `madengine build --use-image <local tag>`, then run that manifest with `madengine run -m <manifest>`.

Related reading: [Optimizing World Action Models on AMD GPUs](https://rocm.blogs.amd.com/artificial-intelligence/faster-action-models/README.html).
