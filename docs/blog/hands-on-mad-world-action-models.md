# Hands-on MAD skills, agents, and workflows: World Action Models

This post runs MAD on one workload: FastWAM, a world action model, on the LIBERO robot benchmark. Every run is a container on one AMD Instinct MI350X (gfx950). The path is the one a user actually takes: register the model, benchmark it, profile it from the operator down to one kernel, try a change, and decide whether to keep it.

The fast kernels come from [`faster-action-models`](https://rocm.blogs.amd.com/artificial-intelligence/faster-action-models/README.html), which ships a GEAK-optimized kernel tree for FastWAM. MAD did not write those kernels. MAD measured them, explained where the time goes, and tested four further changes. The numbers come from one rerun on one GPU unless the text says otherwise; [Setup](#9-setup) has the details.

## Key takeaways

- **The released GEAK ladder reproduces on MI350X.** The published MI355X times are 222.55 ms eager, 24.17 ms for the shipped GEAK tree (9.2×), and 9.59 ms at 2 denoising steps (about 23×). The same three arms on one MI350X measure 225.90, 24.85, and 9.99 ms. Two later runs on the same GPU landed within 2% of those medians. MAD measured this tree. It did not create the 9×.
- **The warm profile names the real hotspot.** A cold trace says `triton_mm` is 66% of kernel time, but that is `torch.compile` autotuning. After a warm cache, the top kernel is `_fw_skmm_kernel` at 14.8%. Its kernel card says it is bandwidth-bound, and a rocprofv3 thread trace shows that both of its compiled variants spend most of their cycles waiting on global loads.
- **The keep rule refuses kernel-only wins.** Two budget-1 GEAK edits make the split-K multiply about 4% faster on its own kernel test, but four model samples a side put both within 0.6% of the shipped tree, inside the noise. `mad-optimize` keeps the shipped tree. That is "not kept," not a measured regression. TunableOp is not kept either. Pinning the eager arm to its GPU's NUMA-local CPU cores made it 3.6% faster in both comparisons and cleared the rule in one.
- **A 40-task smoke stays in the same range as the published evaluation.** GEAK at 2 steps solved 40 of 40 tasks and eager solved 37 of 40, one trial each. The published MI355X evaluation, a mean of 11 full LIBERO runs, is 96.86% for GEAK and 97.00% at 2 steps. The smoke is consistent with that range. It is not that evaluation.

Every prompt that reproduces a section is in the [companion appendix](hands-on-mad-world-action-models-appendix.md), which also holds the longer evidence. Two prompts stay in this post, where the prompt is the lesson.

## 1. MAD's agent layer in one page

MAD has three layers. A **skill** is a procedure. An **agent** carries it out. A **workflow** fans it out across models or candidates. The post uses all three on one model, so here is the whole set first.

| Skill | Starts | What it does | Used in |
|---|---|---|---|
| `mad-add-model` | explicit | Guided model addition: registry entry, Dockerfile, run script, validation | section 3 |
| `mad-generate-dockerfile` | explicit | Render a Dockerfile from a framework template | not used |
| `mad-validate-model` | automatic | GPU-free lint of every registry, its files, and the output contract | section 3 |
| `mad-benchmark` | explicit | Build and run a madengine benchmark | sections 4, 7 |
| `mad-report` | automatic | Summarize or compare results; read-only | sections 4, 7 |
| `mad-profile` | explicit | Profile at the operator, dispatch, kernel, assembly, PC-sampling, or thread-trace depth | section 5 |
| `mad-tune` | explicit | Measure-change-measure tuning loop | section 6 |
| `primus-projection` | explicit | Projected memory fit and tokens/s for a Primus training tag | not used |
| `mad-debug-numeric` | automatic | Numeric Doctor: find the op behind a NaN, Inf, or wrong value | section 8 |
| `mad-validate-examples` | automatic | Numeric Doctor: run its examples and compare each with its expected card | section 8 |

**Explicit or automatic.** A skill that builds, runs, or writes files is explicit: you start it with `/name` in Claude Code and Cursor, or `$name` in Codex, and a plain sentence does not. The read-only skills are automatic. The two Numeric Doctor skills run GPU jobs and stay automatic anyway, so a plain request reaches them. They ask one question before the first job.

**Agents.** `mad-benchmark` and `mad-profile` run in `mad-benchmark-runner`, `mad-tune` in `mad-tuner`, and `mad-report` in `mad-perf-analyst`. The last is read-only: it never starts a GPU job, and it never compares a millisecond with a success rate.

**Workflows.** There are three, and they are Claude Code only:

- `mad-benchmark-sweep` runs a matrix of models.
- `mad-tune-search` profiles one model and measures candidate settings.
- `mad-optimize` hands the top kernel to GEAK. It is the only one that may come back with a different kernel tree.

`mad-tune-search` and `mad-optimize` keep a change only when a measurement clears a gate. A workflow is not a slash command. It starts through Claude Code's Workflow tool with a JSON object as `args`, and it only plans unless `execute` is `true`. Claude Code asks you to approve a workflow before it runs, and a headless `claude -p` session cannot answer that prompt, so pass it `--allowedTools Workflow`. In Cursor and Codex, pass several tags to `/mad-benchmark` instead. GPU runs go through `mad-run.sh`, which queues runs so two jobs never share a GPU.

**What each skill ships.** Every `mad-*` skill folder holds its `SKILL.md`, a `skill-card.md` (description, owner, license), `evals/evals.json`, and `evals/machine.yml` (the operating system it needs). The evals list prompts the skill should and should not take, and for some, the behavior to expect: a request to profile a model "as a dry run" must not start `madengine run`. These are the files the AMD skills catalog asks of a federated skill. The MAD skills are [submitted to it](https://github.com/amd/skills/pull/378), and the pull request is open at the time of writing. `tools/validation/skill_validator.py` lints the skills, agents, and Codex links in CI.

![From mad-add-model, the sweep splits into the one-session latency path and the four cells. Both paths reach mad-report. The dashed arrow is the one-session result reaching the report directly. mad-tune-search also continues to mad-optimize.](figures/mad-flow.svg)

## 2. The workload

FastWAM predicts how the scene may evolve with a video model, then denoises a chunk of robot actions conditioned on that prediction. The two models share attention. At inference the predicted video is not displayed.

![A VLA maps observations to an action. A WAM predicts the scene, then selects the action. FastWAM is the lower path.](figures/vla-vs-wam.svg)

The post compares four latency arms:

- **eager**: PyTorch eager, the unmodified baseline.
- **compile**: `torch.compile`, the compiler step.
- **GEAK**: the GEAK kernel tree shipped with `faster-action-models`, at 10 denoising steps.
- **GEAK at 2 steps**: the same tree with fewer denoising steps. A 40-task smoke checks that episodes still finish.

## 3. Register and validate the model

Every FastWAM arm is one entry in `scripts/pyt_fam/models.json`, and all of them share one image and one run script. The image clones `AMD-AGI/faster-action-models` at a fixed commit. FastWAM's own launchers start a container, but madengine has already started one, so the run script calls the in-image Python entry points directly. It ends by printing one `performance: <value> <unit>` line, which madengine records. Latency is in `ms`, lower is better. Accuracy is `success_rate`, higher is better.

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

## 4. The latency ladder

This table is a reproduction of the GEAK tree that `faster-action-models` already ships, run on one MI350X. It is not a new optimization. The cited numbers come from one container that times all four arms in three interleaved rounds, with nothing else running on the node. Spread is `(max − min) / median`.

| arm | denoising steps | rounds (ms) | median (ms) | spread | vs eager |
|---|---:|---|---:|---:|---:|
| eager | 10 | 218.486, 225.903, 227.042 | 225.90 | 3.79% | 1.00× |
| compile | 10 | 88.426, 90.262, 94.789 | 90.26 | 7.05% | 2.50× |
| GEAK | 10 | 24.722, 24.848, 24.980 | 24.85 | 1.04% | 9.09× |
| GEAK at 2 steps | 2 | 9.952, 9.990, 10.041 | 9.99 | 0.89% | 22.61× |

![One session. The dot is the median of three rounds and the bar is min to max. Eager is near 226 ms, so the two GEAK arms sit close to the axis.](figures/latency-ladder.svg)

Two later runs of the same container agree with these medians: eager and both GEAK arms stay within 2%, and compile, whose rounds spread the most, moved by up to 4.3% ([table](hands-on-mad-world-action-models-appendix.md#b-the-latency-ladder-two-later-runs-section-4)). On this GPU, GEAK is 3.63× faster than `torch.compile`, in the same band as the published MI355X comparison. The two machines are not the same measurement, and the post does not treat the small gap between them as a result.

That speedup belongs to the kernel tree `faster-action-models` ships. The published write-up attributes it to HIP graph replay, wider projections, less dispatch and data movement, and a fixed-shape VAE, not to one kernel edit. MAD's part is a measurement anyone can repeat.

Before any of those cells spend GPU time, the sweep can be planned. Plan mode prints one command per cell and runs nothing: 4 cells planned, 0 ran. A bad tag fails there too. Adding the unregistered `pyt_fam_dit4dit` gives that cell `error: No models found corresponding to the given tag`, and the other four stay planned.

**Prompt: plan the sweep, then read the table**

```text
Run the mad-benchmark-sweep workflow. Use the Workflow tool. scriptPath is .claude/workflows/mad-benchmark-sweep.js. args must be a JSON object, not a string:

{"tags":["pyt_fam_fastwam_eager","pyt_fam_fastwam_compile","pyt_fam_fastwam_geak","pyt_fam_fastwam_geak2"],"execute":false,"additionalContext":{"docker_mounts":{"/myworkspace/fam_cache":"<host-weights-dir>"},"docker_env_vars":{"FAM_CACHE":"/myworkspace/fam_cache"}}}

Replace <host-weights-dir> with the directory that holds the weights. Do not run madengine run. Quote the four cell commands and the headline. Expect 4 cells planned and 0 ran.
```

Then `/mad-report` reads the multiple-results output of the latency run and reports the four medians. The prompt is in the appendix.

## 5. Profile: from the operator down to one kernel

`/mad-profile` runs one depth per run. The depths in this section go from the operator down to the compiled instructions.

### Operator: where eager spends its time

On the eager arm, the operator depth asks which kinds of PyTorch operations take the GPU time. It uses a 2-second profiler window after a 25-second warm-up:

![Eager kernel time by category in a 2-second window. Elementwise operations are about half.](figures/operator-mix-undated.svg)

A rerun on 2026-12-15 did not capture this window: the profiler trigger missed it, and the workload ended about 10 seconds after the window. The figure above is from the earlier run. A longer warm-up is the first repair, to be tested on a free GPU before the figure is replaced.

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

That top GEMM has a kernel card too: bandwidth-bound at 13.2% of peak bandwidth and 1.3% of peak matrix-core throughput, 7.16 µs under counters. A replay of the same two `F.linear` shapes outside the model gives 7.44 µs and the same bound ([table and script](hands-on-mad-world-action-models-appendix.md#c-the-top-eager-gemm-measured-inside-the-model-and-replayed-section-5)). With 32 rows it cannot fill the GPU, so speeding up this one GEMM would not change the picture. Fusing operations and replaying them as graphs, which `torch.compile` and the GEAK tree do, removes the gaps between launches.

Counter collection on this arm hangs at the GPU-to-CPU copy at the end of an inference unless launches are serialized. `kernel-tools.py context --serialize` sets `AMD_SERIALIZE_KERNEL=3`, which makes the host wait after every launch. With it, a 25-warm-up, 40-timed-inference run finished in about 9 minutes; before, it ran for more than 30 and wrote no counter file. The root cause, in rocprofiler-sdk or the HSA runtime, is still open ([experiment](hands-on-mad-world-action-models-appendix.md#d-where-the-eager-counter-stall-shows-up-section-5)).

A run under a profiler is slower than a clean run, so its `performance:` line is evidence, not a score. That holds for every profiled run in this post.

### Dispatch: the GEAK tree's hotspot, and the cold-trace trap

The GEAK arm is already about 9× faster than eager. The next question is which kernel inside it is worth optimizing, and the first answer was wrong.

**The trap.** The first dispatch capture on the GEAK arm, taken before this rerun, put `triton_mm` at 66% of kernel time. That capture started with an empty compile cache. On a cold `torch.compile` run, `triton_mm` is Inductor timing autotune candidates, and those candidates never run again once the cache is warm. GPU utilization over that capture was 5.4%, because it included startup. Optimizing `triton_mm` would have chased compile time, not inference.

![Perfetto timeline of the cold GEAK capture, about 75 seconds. Queue 3 holds the kernels.](figures/perfetto-dispatch-overview.png)

**The fix: warm first, then rank.** `/mad-profile` now runs the model once to fill the compile cache, then takes a rocprofv3 kernel trace and ranks kernels by GPU time. It uses rocprofv3 rather than the lighter `rocm_trace_lite`, because `rocm_trace_lite` does not see kernels replayed from HIP graphs, and the GEAK tree replays many of them. The warm trace recorded about 336,000 kernel launches:

| kernel | share of GPU kernel time | launches | average |
|---|---:|---:|---:|
| `_fw_skmm_kernel` | 14.8% | 58,680 | 4.85 µs |
| `_fw_skpost_kernel` | 13.5% | 57,376 | 4.53 µs |
| fused addmm and layer norm | 7.8% | 19,560 | 7.64 µs |
| `_fw_qrms_attn_kernel` | 7.6% | 19,560 | 7.42 µs |
| `_fw_attn_kernel` | 7.4% | 23,580 | 6.05 µs |

![Top kernels on the GEAK tree after a warm cache. _fw_skmm_kernel is 14.8% of GPU kernel time. The eight bars are the head of the list.](figures/kernel-share.svg)

No kernel dominates. The top one, `_fw_skmm_kernel`, is a split-K matrix multiply: it splits the long inner dimension across workgroups, and a second kernel adds the partial results.

A rerun on 2026-12-15 also captured `at::native FillFunctor<int>` at 9.5–10.4% of GPU time on a warm cache, with about 394,000 dispatches in total. At that share it would rank above the rows below, and this table does not list it. Recheck the table before quoting it again.

### Kernel and assembly: why that kernel is slow

The kernel depth collects hardware counters for that one kernel and reduces them to a kernel card. The card's duration is the median launch time. Under counters that median is 4.32 µs. In the kernel trace, with no counters, the same kernel's median is 4.80 µs and its mean is the 4.85 µs in the table above, so the counter run is 10% faster. The bandwidth and matrix-core rows come from the counter run, so the card uses that run:

| | `_fw_skmm_kernel` |
|---|---|
| duration under counters | 4.32 µs |
| achieved bandwidth | 28.3% of the MI350X peak (8.0 TB/s) |
| achieved matrix-core throughput | 2.2% of peak |
| bound | bandwidth |
| PC sampling | 67% of samples waiting on memory (`s_waitcnt`) |

The bandwidth and matrix-core rows are rocprofv3 hardware counters. The wait row is rocprofv3 PC sampling of the running kernel. The assembly listing is a third view: it disassembles the code object that the counter run kept, which is the compiled GPU kernel.

A rerun on 2026-12-15 ran PC sampling without a warm cache first, so it sampled `triton_mm` (the autotuning kernel), not `_fw_skmm_kernel`. The 67% row comes from a warm run. Warm first, then sample.

The name `_fw_skmm_kernel` covers two compiled variants, one for each K shape. The counter run measured both: 39,120 launches of the K=3072 variant and 19,560 of the K=4096 variant, a 2:1 split, and the card is their launch-weighted average. The assembly listing has 240 instructions for K=3072 and 289 for K=4096, with 24 and 32 matrix instructions. A rerun on 2026-12-15 counted 298 and 347 instructions for the same two variants. The cause is not checked yet, so treat these counts as this run's only.

### Thread trace: where each variant's cycles go

A rocprofv3 thread trace (`--att`) shows each variant instruction by instruction. It traced six launches of each on one compute unit, over kernel iterations `[300-305]`, and saved the code object each launch ran. rocprofv3 documents this mode for MI200 and MI300; on gfx950 it completed. Both saved code objects are byte-identical to the Triton builds the assembly listing disassembled. `/mad-profile <tag> thread_trace` runs these flags through the profiler shim, and the table below is that depth's output:

```text
rocprofv3 --kernel-trace --att --att-target-cu 1 \
  --kernel-include-regex '^_fw_skmm_kernel$' --kernel-iteration-range '[300-305]'
```

| | K=3072 (2/3 of launches) | K=4096 (1/3 of launches) |
|---|---:|---:|
| traced cycles in `s_waitcnt` | 60% | 67% |
| stall cycles in `s_waitcnt` | 76% | 86% |
| traced cycles in MFMA | 2.0% | 2.6% |

![Both variants spend most of their traced cycles in s_waitcnt. Matrix instructions are the thin orange sliver.](figures/variant-wait.svg)

The `s_waitcnt` instructions that cost the most wait on global loads (`vmcnt`). Both variants spend their time waiting for memory, which matches the PC-sampling row.

The kernel does little arithmetic for each byte it moves: 22.9 FLOP per byte, against a ridge point of 288 on this GPU. More matrix-core work would not help. The published 9.2× came from cutting launches and data movement across the model. What is left for a further edit is the same kind of change at a smaller scale: fewer bytes, or folding the split-K combine, which the model runs in `_fw_skpost_kernel`, into the multiply. Retuning the tile of this one kernel cannot repeat the 9×.

The prompts for the kernel and thread-trace depths are in the appendix.

## 6. Keep or drop: the gate

A kernel or setting that is faster in isolation does not always make the model faster. MAD's tuning workflows measure the whole model before and after a change, and keep the change only if:

- both sides have at least two clean samples,
- lower median latency wins, and
- the improvement beats the larger spread of the two sides and a 1% floor.

`mad-tune-search` walks one model down the solid boxes: TraceLens, rocm-trace-lite, and rocprofv3 each run alone, and assembly reads the compiled kernel the rocprofv3 step kept without launching the GPU again. The thread trace above is a separate GPU run that `mad-tune-search` does not climb. The dashed box is `mad-optimize`, a separate workflow that takes the kernel card and asks GEAK to edit that kernel. A Primus projection step exists too, and it stays off unless `--expect` is set. This post does not use it.

![mad-tune-search: baseline, then TraceLens, rocm-trace-lite, and rocprofv3. Assembly is the compiled kernel that the rocprofv3 run kept. The workflow proposes one lever, measures it cleanly, and keeps a config only when the gate passes. mad-optimize is the separate workflow that hands the kernel card to GEAK.](figures/tune-search.svg)

Three changes went through that rule.

### A GEAK kernel patch (`mad-optimize`, budget 1)

`mad-optimize` hands the top kernel to GEAK with one attempt. GEAK edits the kernel, times the edit on its own kernel test, and commits it only if that test verifies it at least 2% faster. Then the whole model goes through the keep rule. Three budget-1 runs reached GEAK:

- In its first run, GEAK retuned two defaults, the split-K reduction and the tile size for the K=4096 shape. It verified the edit at 1.0378×, the geometric mean of 1.0476× at K=3072 and 1.0282× at K=4096, and committed it.
- In a later run, GEAK tried half as many splits and a narrower tile. It verified that one at 1.0142× and dropped it under the 2% bar. A third run tried deeper pipelining and found nothing.

GEAK's kernel test times the shipped kernel and the edit in separate runs. Timed in alternation in one process on a quiet GPU, both edits are real: 1.046× for the first patch and 1.041× for the later edit, and 1.058× and 1.062× when the weights rotate through more memory than the GPU's 256 MB last-level cache. Then the model ran four times per side under the same keep rule, alternating the shipped tree with each edit. That gate ran outside the workflow, because GEAK had dropped the later edit before `mad-optimize` reached its own gate.

![Both GEAK edits are about 4% faster on the kernel test, timed in alternation. Four GEAK-arm model samples per side put both within 0.6% of the shipped tree, inside the noise, so neither is kept.](figures/optimize-budget-undated.svg)

| edit | arm | shipped (ms) | edited (ms) | gain | noise | kept |
|---|---|---:|---:|---:|---:|---|
| first patch | GEAK | 24.69 | 24.70 | −0.1% | 3.6% | no |
| first patch | GEAK at 2 steps | 9.86 | 9.80 | 0.5% | 1.3% | no |
| later edit | GEAK | 24.69 | 24.55 | 0.6% | 5.1% | no |
| later edit | GEAK at 2 steps | 9.86 | 9.82 | 0.3% | 1.6% | no |

Each entry is the median of four runs. Neither edit moves the model, and the kernel card says why. The kernel test times `fastwam::skmm` as a standalone op, `_fw_skmm_kernel` then `_fw_skred_kernel`. In the model, 57,376 of the 58,680 skmm calls add their partials inside `_fw_skpost_kernel` instead, and `_fw_skred_kernel` runs 1,304 times, 0.31% of GPU time. The first patch's K=3072 gain came entirely from the `_fw_skred_kernel` setting. And `_fw_skmm_kernel` is 14.8% of GPU kernel time, so even a 6% gain on it is worth under 1%. The 2-step smoke with the later edit solved all 40 tasks, so the change does not break the arm. It just does not make it faster. A by-hand rerun on 2026-12-15 of a split-K setting through environment variables (`FASTWAM_SKRED` and `FASTWAM_SKCFG_*`, four pairs a side) measured 24.58 ms for the baseline and 24.78 ms for the candidate, 0.8% slower. It is not kept either.

An earlier comparison of the first patch, two samples a side, was inconclusive: one patched sample took 35.88 ms. The four-sample measurement shows no slowdown, so that result is "not kept," not a regression. A later attempt has to cut launches or bytes on the model's own path. Another pass over the same tile defaults is the change this gate already refused.

### A GEMM setting (`mad-tune-search`)

In plan mode, `mad-tune-search` proposes one lever from the evidence it finds. In this rerun it found no dispatch rank in its own run directory, proposed fewer denoising steps, and flagged that lever itself: it needs a code change and an accuracy check. A second plan on 2026-12-15 proposed `FAM_HIP_GRAPH=1` instead. This post did not measure it, and it probably changes nothing, so plan output varies from run to run. The lever measured here is `PYTORCH_TUNABLEOP_ENABLED=1`, which lets PyTorch time rocBLAS and hipBLASLt GEMM solutions and pick the fastest. It changes no tracked file. On the GEAK arm, two clean baseline runs measured 24.50 and 25.23 ms. The tuning run measured 24.81 ms and wrote no results file. Two candidate runs measured 24.87 and 24.52 ms. The candidate median is 0.7% under the baseline median, inside the 2.95% baseline spread, so TunableOp is not kept. A rerun on 2026-12-15 (two baseline and two candidate runs) measured a 24.42 ms baseline median, and a candidate 2.7% slower at 25.07 ms, inside a 3.0% spread. It is still not kept, but the direction differs from this run's 0.7%. The GEAK tree's hot matrix multiplies are its own Triton kernels, which TunableOp does not touch.

One measurement tip from these runs: `madengine run -m <manifest>` reuses profiling tools a previous run saved into the same manifest. Pass `"tools": []` in the additional context for a clean measurement.

### CPU pinning (`docker_cpus`)

madengine pins a container to CPU cores when the additional context has a `docker_cpus` key. The eager arm waits on the host, so the cores it runs on can matter. On GPU 0, with nothing else on the node, the four-arm run alternated unpinned and pinned to GPU 0's NUMA-local cores, 0–15 and their SMT siblings, two runs each:

| arm | unpinned (ms) | pinned (ms) | gain | noise | kept |
|---|---|---|---:|---:|---|
| eager | 226.91, 224.45 | 218.41, 216.62 | 3.6% | 1.1% | yes, first run only (see below) |
| compile | 88.26, 94.18 | 86.31, 86.89 | 5.1% | 6.5% | no |
| GEAK | 24.53, 24.86 | 24.42, 24.84 | 0.3% | 1.7% | no |
| GEAK at 2 steps | 9.99, 9.81 | 9.84, 9.80 | 0.8% | 1.8% | no |

Each entry is the median of three rounds, and noise is the larger spread of the two sides, with the 1% floor. In this first run, pinning cleared the rule for eager only. Compile's rounds vary more than its gain, and the GEAK tree replays HIP graphs, so it issues few launches from the host and does not move. An eager-only repeat, three runs a side, measured the same 3.6% gain (227.54 ms unpinned, 219.28 ms pinned), but one unpinned run took 247.16 ms, so that repeat's noise is 9.7% and it does not clear the rule. A second eager repeat in the rerun on 2026-12-15 (two runs a side) did not reproduce the gain: 219.03 ms unpinned and 219.97 ms pinned, 0.4% slower, so it is rejected. Across the eager repeats the pinned gain was 3.6%, 3.6%, and −0.4%. That is not stable enough to recommend, and this post does not recommend pinning. The latency table above stays unpinned, like the published one.

**Prompt: plan the optimization, without spending the budget**

```text
Run the mad-optimize workflow in plan mode. Use the Workflow tool. scriptPath is .claude/workflows/mad-optimize.js. args must be a JSON object, not a string:

{"tag":"pyt_fam_fastwam_geak","smokeTag":"pyt_fam_fastwam_geak2_smoke","budget":1,"repeats":2,"execute":false,"additionalContext":{"docker_mounts":{"/myworkspace/fam_cache":"<host-weights-dir>"},"docker_env_vars":{"FAM_CACHE":"/myworkspace/fam_cache"}}}

Do not run madengine run. Do not spend the budget. Quote the commands it plans and confirm execute is false.
```

To spend the budget, send the same object with `"execute": true`. The prompts for the tuning search, the TunableOp lever, pinning, and the by-hand GEAK gate are in the appendix.

A rerun of the execute step on 2026-12-15 did not finish. Other tenants held every GPU at 97–98% VRAM, so the baseline or warm run hit out-of-memory before GEAK ran. An earlier attempt finished its profile phase: `_fw_skmm_kernel` at 12.9–14.5% of GPU time, bandwidth-bound at about 28% of peak.

A follow-up the same night, on a free node, reached GEAK and spent the budget of 1. GEAK found no speedup (geomean 1.0, `workload_aligned` false) and wrote no patch, so the kernel test and the four-sample gate did not run. The profile again named `_fw_skmm_kernel` (12.7% of GPU time, bandwidth-bound), and two clean baseline runs had a median of 24.55 ms. This is a null result, not a new measurement, so the verdicts above stand.

## 7. A smoke at 2 steps, and a second checkpoint

Fewer denoising steps are only useful if the robot still succeeds. These smokes run one trial of each of 40 LIBERO tasks, 10 per suite. They are a check that a broken kernel did not land, not the published accuracy study. That study reports the mean of 11 full LIBERO runs on an MI355X: 96.86% for the shipped GEAK tree and 97.00% at 2 denoising steps. Higher `success_rate` is better:

| arm | spatial | object | goal | long | success_rate |
|---|---:|---:|---:|---:|---:|
| eager | 9/10 | 10/10 | 10/10 | 8/10 | 0.925 |
| GEAK at 2 steps | 10/10 | 10/10 | 10/10 | 10/10 | 1.000 |

Eager missed three tasks: one spatial and two long-horizon. GEAK at 2 steps solved all 40. The three earlier eager smokes solved all 40. Three misses in 40 single-trial episodes is consistent with the published 97% at this sample size, and does not measure a difference between the two arms.

`pyt_fam_fastwam_rollout` saves frames from four tasks, one per suite, for both arms. All eight episodes succeeded. The top row is eager, and the bottom row is GEAK at 2 steps. Two of the four are here, and the other two are in the appendix:

![Spatial: pick up the black bowl next to the ramekin and place it on the plate. Eager on top, GEAK at 2 steps below. Both finished.](figures/rollout-spatial.png)

![Long: put both the cream cheese box and the butter in the basket. Eager on top, GEAK at 2 steps below. Both finished.](figures/rollout-long.png)

**A second checkpoint: CAE-FastWAM.** CAE-FastWAM (`amd/CAE-FastWAM`) is a different checkpoint, so it is its own model, `pyt_fam_cae_fastwam_latency`, not a fifth sweep cell. The run uses the `cae-fastwam` tree at 10 denoising steps with compile enabled. Three runs measured 13.59, 13.59, and 13.61 ms. The published MI355X figure for GEAK plus the Compact Action Expert at 10 steps is 12.82 ms, with 97.28% success over full LIBERO runs. These samples are a latency check on a different GPU. They do not reproduce that success rate. A rerun on 2026-12-15 measured 68.23 ms in one run, about five times these. It was the first use of this checkpoint on the host, so it included a download and probably a cold compile cache. It is one run and is not comparable, so these numbers stay as they are until it is repeated on a warm cache.

## 8. When the number is wrong, not slow: Numeric Doctor

The keep rule judges speed, and the smoke in section 7 is this post's check that the output is still right. That check is coarse. A kernel edit that produces NaN, Inf, or a plausible but wrong number is a different problem from a slow one, and MAD has a pair of skills for it.

**`mad-debug-numeric`** takes the script that runs your PyTorch model and returns three things: a mini-reproducer (the op that first produced the bad value, replayed without your model), a root cause, and a fix or workaround. The last two are best effort, within a time budget. It covers non-finite values and finite but incorrect ones, in PyTorch-based frameworks, for training and inference, on AMD Instinct MI300X and newer. **`mad-validate-examples`** runs its two shipped examples, a DeepSeek MLA decode that returns wrong numbers and a Qwen3 MoE training run with gradient spikes, and compares each result with an expected card.

Numeric Doctor is self-contained in `tools/numeric-doctor/`. It uses neither madengine nor a `models.json` entry, and it writes under `tools/numeric-doctor/artifacts/`. Because both skills stay automatic, a plain request reaches them:

```text
debug <path-to-run-script> with numeric doctor
```

No FastWAM run produced a bad number, so there was nothing for it to debug here; it is the next step if a GEAK edit ever fails the smoke or returns non-finite output. A recorded run on its DeepSeek MLA decode example (2026-12-07, MI355X) shows what it returns. The script printed finite but wrong results in some runs. Numeric Doctor captured the first bad op, `aiter.mla_decode_stage1_asm_fwd`, and replayed it without the model. It traced the fault to one `s_waitcnt vmcnt(19)` in the stock assembly kernel `mla_dec_stage1_bf16_a16w16_subQ128_mqa128.co`, one load too loose; its six sibling waits are `vmcnt(18)`. Over three interleaved runs, the stock kernel gave wrong output in all three, and a patched copy in none (0 of 2,540 calls bad each time). Its [README](../../tools/numeric-doctor/README.md) has the setup and the examples.

## 9. Setup

| | |
|---|---|
| GPU | AMD Instinct MI350X (gfx950), one per run, on an 8-GPU host |
| CPU | 2 × AMD EPYC 9575F. The latency table is unpinned. The parallel runs are pinned with `docker_cpus` to the cores on their GPU's NUMA node |
| MAD | `ROCm/MAD` `develop` at `0bd36fd` (2026-12-14), plus the `pyt_fam` registry (`scripts/pyt_fam`, `docker/pyt_fam`) from the pull request that carries this post. `pyt_fam` is not on `develop` yet |
| Base image | `rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.11.0`, digest `sha256:a223aee17aef5d21c3b9f63436dd19d27d1c665ec8b2f40011c9546cabae2a80` |
| PyTorch | `2.11.0+rocm7.14.0` |
| Model source | `AMD-AGI/faster-action-models` @ `a5fa731` |
| Weights | released FastWAM and CAE-FastWAM checkpoints, mounted from a host directory at `/myworkspace/fam_cache` |
| Benchmark | LIBERO in simulation, one trial per task |

**How the numbers were measured.** The latency table, the pinning comparisons, and the GEAK model gate ran one at a time on GPU 0, with no other job on the node, and only the pinned runs used `docker_cpus`. The profiles, kernel cards, smokes, rollouts, and TunableOp ran at the same time on separate GPUs, each pinned to its GPU's NUMA-local cores. Transcript 16 in `docs/blog/transcripts/` lists every run.

**Rerun on 2026-12-15.** The prompts in this post were rerun in one Claude Code 2.1.316 session on MAD `bd4fe04`, which merges upstream `develop` at `0bd36fd`. The host runs madengine 2.4.0, while the pin is 2.3.0. The rerun's `perf.csv` records the base image digest as `227e834…`, not the `a223aee…` above, so the image was pulled again or changed. The node was shared: other tenants' jobs held GPU memory during parts of the rerun, and some runs failed out of memory. Each result above is marked where it differs. Transcript 17 in `docs/blog/transcripts/17-rerun-2026-12-15/` holds the prompts, replies, and logs.

If Docker Hub refuses to pull the base image, build from a local copy with `madengine build --use-image <local tag>`, then run that manifest with `madengine run -m <manifest>`.

Related reading: [Optimizing World Action Models on AMD GPUs](https://rocm.blogs.amd.com/artificial-intelligence/faster-action-models/README.html).
