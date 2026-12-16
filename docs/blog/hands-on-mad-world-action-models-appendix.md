# Appendix: prompts and evidence for "Hands-on MAD skills, agents, and workflows: World Action Models"

This file holds what the [post](hands-on-mad-world-action-models.md) leaves out to stay short: every prompt, the counter-stall experiment, the eager-GEMM replay, and the extra tables and figures. Section numbers refer to the post.

Every prompt mounts the model weights from a host directory. Replace `<host-weights-dir>` with that directory. Paste a prompt into Claude Code from the MAD repo root. Three prompts stay in the post, where the prompt is the lesson (sections 4.3, 4.5, and 4.7). The sweep and optimization prompts are repeated below, with their execute variants.

## A. Prompts, in the order of the post

### Explain the three layers (section 2)

```text
In the MAD repo, explain how a skill, an agent, and a workflow differ, using mad-benchmark, mad-benchmark-runner, and mad-benchmark-sweep. Then name mad-tune-search and mad-optimize, and say which one is allowed to return a different kernel tree. Do not run anything.
```

### Validate a registered model (section 4.2)

```text
/mad-validate-model pyt_fam_fastwam_latency

Quote the pass or fail line. Do not build an image and do not start a GPU job.
```

### Walk add-model up to the duplicate check (section 4.2)

```text
/mad-add-model

The model is already registered. Do not write files and do not create a second entry. Walk the skill against pyt_fam_fastwam_rollout and stop when the duplicate check finds it.

Answers, so you do not have to ask: framework pyt, project fam, workload fastwam_rollout, full name pyt_fam_fastwam_rollout. Repository URL empty. Inference. 1 GPU. Precision empty. Owner mad.support@amd.com. The directory is scripts/pyt_fam, dockerfile is ../../docker/pyt_fam, scripts is run.sh, args are --mode frames, timeout is 14400. Tags are pyt, pyt_fam, inference, fam, fastwam, rollout.

Run madengine discover --tags pyt_fam_fastwam_rollout and quote the model it lists. Then run python3 tools/validation/model_config_validator.py --model pyt_fam_fastwam_rollout and quote the pass or fail line.
```

### Run the four sweep cells (section 4.3)

```text
Run the mad-benchmark-sweep workflow. Use the Workflow tool. scriptPath is .claude/workflows/mad-benchmark-sweep.js. args must be a JSON object, not a string:

{"tags":["pyt_fam_fastwam_eager","pyt_fam_fastwam_compile","pyt_fam_fastwam_geak","pyt_fam_fastwam_geak2"],"execute":true,"additionalContext":{"docker_mounts":{"/myworkspace/fam_cache":"<host-weights-dir>"},"docker_env_vars":{"FAM_CACHE":"/myworkspace/fam_cache"}}}

Replace <host-weights-dir> with the directory that holds the weights. This runs four cells, one at a time, on a GPU. Quote each performance line. Lower milliseconds are better.
```

### Benchmark the four arms in one container (section 4.3)

```text
/mad-benchmark pyt_fam_fastwam_latency

Mount the weights: additional-context {"docker_mounts":{"/myworkspace/fam_cache":"<host-weights-dir>"},"docker_env_vars":{"FAM_CACHE":"/myworkspace/fam_cache"}}. The model's multiple-results output has one row per arm, and that is the table to read. Report the four medians in ms. Lower is better.
```

The GEAK arm of this run can fail in Inductor with `CantSplit: 640 not divisible by 392`. One of the six four-arm runs in the Nov 5 run failed that way, after its first round. Run it again if that happens.

### Report the four medians (section 4.3)

```text
/mad-report

Use the multiple-results output of the pyt_fam_fastwam_latency run you just finished. Lower milliseconds are better. Report the four medians and the ratio of each to the eager median. Do not compare them with a success rate.
```

### Profile the eager arm (section 4.4)

```text
/mad-profile pyt_fam_fastwam_eager operator

One run, through mad-run.sh. Mount the weights the same way as the latency run. Set TORCH_PROFILE_ITERATIONS=0, TORCH_PROFILE_DURATION_MS=2000, TORCH_PROFILE_WARMUP_S=25, TORCH_PROFILE_WITH_STACKS=0, and TRACELENS_MODE=pytorch. Tools are torch_profiler_dynolog and tracelens. The performance line from this run is evidence, not a score. Report kernel time by category from the TraceLens summary.
```

```text
/mad-profile pyt_fam_fastwam_eager dispatch

One run, through mad-run.sh. Mount the weights the same way as the latency run. Warm the code-object cache first, then take a rocprofv3 kernel trace and rank it with kernel-tools.py rank. The performance line is evidence, not a score. Report the kernel-time share from kernel_rank.json.
```

### Rank the warm GEAK dispatch (section 4.4)

```text
/mad-profile pyt_fam_fastwam_geak dispatch

One run, through mad-run.sh. Mount the weights the same way as the latency run. Warm the code-object cache first, then take a rocprofv3 kernel trace and rank it with kernel-tools.py rank. Do not use rocm_trace_lite to name the top kernel: it misses kernels replayed from HIP graphs. The performance line from the traced run is evidence, not a score. Report the kernel-time share from kernel_rank.json.
```

### Profile the top kernel (section 4.4)

```text
/mad-profile pyt_fam_fastwam_geak kernel

One run, through mad-run.sh, after the warm dispatch rank above. Collect rocprofv3 counters for _fw_skmm_kernel only, then build the kernel card with kernel-tools.py card. Report the bound, the percent of peak bandwidth, and the percent of peak MFMA. Then run PC sampling and report the top stall reasons. The performance line from a profiled run is evidence, not a score.
```

### Thread-trace the top kernel (section 4.4)

```text
/mad-profile pyt_fam_fastwam_geak thread_trace _fw_skmm_kernel

One run, through mad-run.sh, after the warm dispatch rank. Build the context with kernel-tools.py context --mode thread_trace --kernel '^_fw_skmm_kernel$' --iteration-range '[300-305]', then run kernel-tools.py threadtrace. Report the variants, which saved code object each one matches, and the share of traced cycles in s_waitcnt and in MFMA. The trace is one compute unit. The performance line is evidence, not a score.
```

### Plan a tuning search (section 4.5)

```text
Run mad-tune-search. Use the Workflow tool. scriptPath is .claude/workflows/mad-tune-search.js. args must be a JSON object:

{"tag":"pyt_fam_fastwam_geak","target":"latency","depth":"dispatch","repeats":2,"candidates":1,"execute":false,"additionalContext":{"docker_mounts":{"/myworkspace/fam_cache":"<host-weights-dir>"},"docker_env_vars":{"FAM_CACHE":"/myworkspace/fam_cache"}}}

Do not run madengine run. Quote the proposed lever and confirm execute is false.
```

### Plan the optimization, without spending the budget (section 4.5)

```text
Run the mad-optimize workflow in plan mode. Use the Workflow tool. scriptPath is .claude/workflows/mad-optimize.js. args must be a JSON object, not a string:

{"tag":"pyt_fam_fastwam_geak","smokeTag":"pyt_fam_fastwam_geak2_smoke","budget":1,"repeats":2,"execute":false,"additionalContext":{"docker_mounts":{"/myworkspace/fam_cache":"<host-weights-dir>"},"docker_env_vars":{"FAM_CACHE":"/myworkspace/fam_cache"}}}

Do not run madengine run. Do not spend the budget. Quote the commands it plans and confirm execute is false.
```

To spend the budget, send the same object with `"execute": true`.

### Measure one lever by hand (section 4.5)

```text
/mad-tune pyt_fam_fastwam_geak latency

Mount the weights the same way as the latency run, and pass "tools": [] so no profiler runs. Run two clean baseline repeats. The lever is an environment change: PYTORCH_TUNABLEOP_ENABLED=1, with PYTORCH_TUNABLEOP_FILENAME pointed at the weights cache. Run two candidate repeats. Keep the lever only when the improvement beats max(baseline spread, candidate spread, 1%). Lower milliseconds win. Do not edit a tracked file.
```

### Measure CPU pinning and the GEAK edit by hand (section 4.5)

```text
/mad-tune pyt_fam_fastwam_latency latency

Mount the weights the same way as the latency run, and add "tools": [] and "docker_gpus": "0" to the additional context. The lever is CPU pinning: add "docker_cpus": "0-15,128-143", the cores on GPU 0's NUMA node. Alternate baseline and candidate runs, two of each, with no other job on the node. The model writes one row per arm to its multiple-results CSV, so judge each arm on its own. Keep the lever for an arm only when the improvement beats max(baseline spread, candidate spread, 1%). Do not edit a tracked file.
```

```text
/mad-tune pyt_fam_fastwam_geak latency

Mount the weights the same way as the latency run, and add "tools": [] and "docker_gpus": "0" to the additional context. The lever is the later GEAK edit from section 4.5, set as environment variables that mot.py reads: FASTWAM_SKRED=1024,4, FASTWAM_SKCFG_1024_3072=32,16,256,4,2,2, and FASTWAM_SKCFG_1024_4096=32,16,256,4,2,2. Alternate baseline and candidate runs, four of each, with no other job on the node. Keep the lever only when the improvement beats max(baseline spread, candidate spread, 1%). Then run pyt_fam_fastwam_geak2_smoke with the same variables and report its success_rate. Do not edit a tracked file.
```

### Smokes, the comparison, and the rollouts (section 4.6)

```text
/mad-benchmark pyt_fam_fastwam_eager_smoke,pyt_fam_fastwam_geak2_smoke

Mount the weights the same way as the latency run. Report each performance line. The metric is success_rate. Higher is better. Do not place these rates in a table with milliseconds.
```

```text
/mad-report

Compare the eager smoke with the GEAK-at-2-steps smoke from the runs you just finished. Higher success_rate is better. Do not compare them with milliseconds.
```

```text
/mad-benchmark pyt_fam_fastwam_rollout

Mount the weights the same way as the latency run. It is one trial of four tasks for eager and for GEAK at 2 steps. Report the eight episode lines.
```

### CAE-FastWAM (section 4.6)

```text
/mad-benchmark pyt_fam_cae_fastwam_latency

Mount the weights the same way as the latency run. Report the performance line. It is milliseconds, lower is better.
```

## B. The latency ladder, later runs (section 4.3)

Three later runs of the same container agree with the cited medians. Runs 1 and 2 are the unpinned halves of the Nov 5 pinning comparison, on the same GPU with nothing else on the node. Eager and both GEAK arms stay within 2%. Compile, whose rounds spread the most, moved by up to 4.3%. The Dec 15 rerun ran on a shared node, and every arm is within 2.1%:

| arm | cited median, Nov 5 (ms) | Nov 5 run 1 (ms) | Nov 5 run 2 (ms) | Dec 15 rerun (ms) |
|---|---:|---:|---:|---:|
| eager | 225.90 | 226.91 | 224.45 | 224.82 |
| compile | 90.26 | 88.26 | 94.18 | 88.43 |
| GEAK | 24.85 | 24.53 | 24.86 | 24.89 |
| GEAK at 2 steps | 9.99 | 9.99 | 9.81 | 9.91 |

On this GPU, GEAK is 3.63× faster than `torch.compile` on Nov 5 and 3.55× on Dec 15. The published MI355X comparison is in the same band: `torch.compile` is 1.6–2.6× over eager, and the shipped GEAK tree is 3.7× faster than that compiled path.

![Times faster than eager on the same MI350X, Nov 5 run: compile 2.50×, GEAK 9.09×, GEAK at 2 steps 22.61×.](figures/latency-ratio.svg)

## C. The top eager GEMM, measured inside the model and replayed (section 4.4)

The kernel serves two `F.linear` shapes, both bf16 with bias: 32×1024 by 1024×3072, and 32×1024 by 1024×4096. The card is a short run, one warm-up inference and one timed one, 3,000 dispatches across the five counter passes. Its duration is the median of those launches, 7.16 µs, within 1% of the 7.12 µs median of the same kernel in the model's kernel trace. The trace mean is 7.51 µs. The right-hand column replays the kernel outside the model. The replay's median is 7.44 µs, 4% above the in-model card, with the same bound.

| | top eager GEMM, in the model | replayed outside the model |
|---|---|---|
| duration under counters | 7.16 µs | 7.44 µs |
| workgroups per launch | 192 or 256, on 256 compute units | 192 or 256 |
| achieved bandwidth | 13.2% of peak | 12.8% of peak |
| achieved matrix-core throughput | 1.3% of peak | 1.2% of peak |
| bound | bandwidth | bandwidth |

The card's rule labels a kernel latency-bound only when both rows are under 10% of peak, so 13.2% puts this GEMM just on the bandwidth side of that line. With only 32 rows, the multiply cannot fill the GPU: each launch has at most one workgroup per compute unit, and finishes in a few microseconds.

The card came from these commands:

```text
python3 .claude/skills/mad-common/kernel-tools.py context --mode counters --group compute --serialize \
  --kernel '^Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x32x512_.*_SK5_' \
  --run-dir <run-dir> --context '<weights mount>'
madengine run --tags pyt_fam_fastwam_eager --additional-context-file <run-dir>/context.json
python3 .claude/skills/mad-common/kernel-tools.py card --run-dir <run-dir>
```

The same 65-inference run profiled 97,500 dispatches and gave 7.20 µs, 13.1% of peak bandwidth, and 1.3% of peak matrix-core throughput, the short run's numbers. An earlier 65-inference counter run reported a larger matrix-op count on about one dispatch in five. This one did not.

### The replay script

This was the only counter source before serialization. It calls the two `F.linear` shapes in the model's 4:1 ratio and rotates through 80 weight tensors, 512 MB, more than the GPU's 256 MB last-level cache. hipBLASLt picks the same kernel, with an identical name. The first loop warms the GPU. The card averages every launch from both loops.

```python
# gemm_iso.py
import torch
import torch.nn.functional as F

bf = dict(device="cuda", dtype=torch.bfloat16)
x = torch.randn(32, 1024, **bf)
w3 = [(torch.randn(3072, 1024, **bf), torch.randn(3072, **bf)) for _ in range(64)]
w4 = [(torch.randn(4096, 1024, **bf), torch.randn(4096, **bf)) for _ in range(16)]

def step(i):
    for j in range(4):
        F.linear(x, *w3[(4 * i + j) % 64])
    F.linear(x, *w4[i % 16])

for i in range(50):
    step(i)
torch.cuda.synchronize()
for i in range(600):
    step(i)
torch.cuda.synchronize()
```

```text
rocprofv3 --kernel-trace -i counters.txt \
  --kernel-include-regex '^Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x32x512_.*_SK5_' \
  -d <run-dir>/rocprof/counters -- python3 gemm_iso.py
python3 .claude/skills/mad-common/kernel-tools.py card --run-dir <run-dir>
```

## D. Where the eager counter stall shows up (section 4.4)

Counter collection on the eager arm stops at the GPU-to-CPU copy at the end of an inference, GPU idle, including with a kernel filter that matches nothing and with `HSA_ENABLE_SDMA=0`. A kernel trace and PC sampling finish, and the GEAK arm finishes under the same counters. `AMD_SERIALIZE_KERNEL=3` makes the host wait after every launch, and `kernel-tools.py context --serialize` sets it. With that set, the original configuration, 25 warm-up and 40 timed inferences, finished in about 9 minutes. Before the change it ran for more than 30 minutes and wrote no counter file. The root cause, in rocprofiler-sdk or the HSA runtime, is still open.

A script that launches N tiny kernels on one stream, then copies a tensor to the CPU, reproduces it under the same counters and a kernel filter that matches nothing:

| launches | result |
|---:|---|
| 1,000 to 10,000 | finishes |
| 20,000, 30,000, 60,000 | hangs at the host wait, GPU idle |
| 100,000 | finishes |
| 300,000 | hangs in its first counter pass |

At 60,000 launches, `AMD_SERIALIZE_KERNEL=3`, `HIP_LAUNCH_BLOCKING=1`, and a `synchronize()` every 1,000 launches finish. One `synchronize()` just before the copy hangs. A kernel trace with no counters finishes. Launch count is not a clean threshold: 100,000 launches finished while 20,000 to 60,000 hung.

## E. More figures

The FastWAM model's two transformers, which share attention (section 4.1):

![FastWAM's video DiT and action DiT share attention. The action chunk is 32 by 7. The video prediction is not displayed.](figures/dual-dit.svg)

A zoom into the cold GEAK capture, 50 microseconds. The wide slices are `triton_mm` autotune candidates (section 4.4):

![Perfetto, 50 microseconds of the cold capture. The wide slices are triton_mm autotune candidates.](figures/perfetto-dispatch-zoom.png)

The kernel card for `_fw_skmm_kernel` as a chart (section 4.4):

![_fw_skmm_kernel reaches 28.3% of peak bandwidth and 2.2% of peak matrix-core throughput.](figures/kernel-bound.svg)

The other two rollouts (section 4.6). The top row is eager, and the bottom row is GEAK at 2 steps. All four tasks finished for both arms.

![Object: pick up the alphabet soup and place it in the basket. Eager on top, GEAK at 2 steps below. Both finished.](figures/rollout-object.png)

![Goal: open the middle drawer of the cabinet. Eager on top, GEAK at 2 steps below. Both finished.](figures/rollout-goal.png)
