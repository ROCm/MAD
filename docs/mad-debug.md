# mad-debug

`mad-debug` is a Claude Code workflow (`.claude/workflows/mad-debug.js`) for one MAD model that misbehaves in training or inference. It takes a symptom and an optional log, decides the route in code, and runs one of four analyses: Numeric Doctor (NaN, Inf, wrong values), slowdown analysis (training or vLLM/SGLang serving), hang classification, or OOM classification (with automatic `expandable_segments:True` verification for GPU fragmentation). It writes one report with the evidence level of every finding, a draft Jira ticket and draft PR text. Nothing is posted.

It is lightweight on purpose. It reuses the helpers that already exist (Numeric Doctor, `madengine`, `mad-run.sh`, `kernel-tools.py`, `geak-run.sh`'s pattern) and adds four small ones: `debug-tools.py`, `gpu-monitor.sh`, `nd-session.sh` and an opt-in probe. It covers both training slowdowns and vLLM/SGLang inference serving slowdowns.

## Usage

```bash
# Plan mode (the default): resolve and triage only read; the route and every command are printed.
mad-debug --tag vllm/pyt_vllm_qwen3-8b --symptom "throughput drops after ~2k steps" --log train.log

# Numeric route on a run script you already have (no madengine):
mad-debug --script repro/run.sh --symptom "loss NaN at step 150"

# Run it:
mad-debug --tag vllm/pyt_vllm_qwen3-8b --symptom "..." --log train.log --execute
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--tag` / `--script` | (one required) | A madengine model, or a plain run script (numeric route only) |
| `--symptom` | (required) | What you see; the triage reads it |
| `--log` | none | Training log. Used for triage and the curve |
| `--kind numeric\|slowdown\|hang\|oom` | from triage | Forces the route when triage is ambiguous |
| `--max-hours` | 8 | Lease runtime (node-hours on the run's GPUs) |
| `--max-gpus` | 8 | Lease GPU cap; a run asks for the model's `n_gpus` |
| `--max-usd` | 20 | Lease LLM budget; passed to `claude --max-budget-usd` for Numeric Doctor |
| `--gpus` | 1 | GPUs to ask for when the model's count is unknown (script mode) |
| `--nodes` | 1 | Nodes in the job. A slow-rank finding on more than one node stays `claimed` |
| `--probe` | off | Turn on the in-process probe for the sample run |
| `--tokens-per-step` | none | With `--probe`: tokens per optimizer step, for the workload check |
| `--arg` | none | A model argument for the data and periodic tests, e.g. `num_workers=8` |
| `--run-id` | generated | Folder name under `.mad-debug/` |
| `-c` | none | Base additional-context (mounts, env). Profiler tools are always removed from it |

Plan mode writes nothing and starts nothing except read-only checks: `madengine discover`, the pre-flight, and `debug-tools.py triage`.

## Routing

`debug-tools.py triage` decides the route from the log and the symptom:

- **numeric**: log lines with NaN, Inf or a non-finite value, or a symptom that says so (including wrong values, parity, or non-determinism).
- **slowdown**: a lasting drop or periodic/intermittent dips in the per-step or serving throughput series, or a symptom that describes a slowdown with no log yet.
- **hang**: watchdog, collective timeout, deadlock, or stuck-run evidence in the log or symptom. Classifies into `collective_hang`, `gpu_busy_hang`, `dataloader_hang`, or `host_deadlock`.
- **oom**: GPU or host out-of-memory evidence in the log or symptom. Classifies into `gpu_fragmentation` (automatically tested with `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` when `--tag` is given), `gpu_leak`, `gpu_capacity`, or `host_oom`.
- **out_of_scope**: a fatal non-OOM crash (segfault, HIP illegal memory access). The workflow writes a card and stops.
- **unknown or ambiguous**: the workflow stops and asks for `--kind`.

Triage never calls a language model. A model only writes up what the code decided.

## Numeric route

1. `bridge`: `madengine discover --json` and `build_manifest.json` become a plain `docker run` script (`.mad-debug/<run>/run.sh`). It mounts the repo at `/myworkspace`, runs the model's run script in its own folder, and applies the context's env and mounts, as madengine does. The image is built with the run helper if it is missing.
2. `nd-session.sh start/wait`: a headless `claude -p "/mad-debug-numeric ..."` session, detached, under `/tmp/mad-gpu.lock` (the same lock as `mad-run.sh` and `geak-run.sh`). It gets the NaN symptom, the budget and a time limit up front, so it never waits for a person. Its status line is `ND_SESSION_STATUS=succeeded|failed`. `succeeded` needs three things: exit 0, a `result.json` under `tools/numeric-doctor/artifacts/` written after the start, and `check_run.sh` printing `CHECK_RUN=PASS` or `NO_CARD`.
3. Verify: a fresh agent with none of Numeric Doctor's context runs the reproducer from the artifact, and the fix package's `validate.sh` if there is one. A reproduction makes the finding `verified`.

## Slowdown route

The question is not "how do I make it faster". It is "what changed after N steps". The workflow compares the run with its own early steps, never with another model.

1. **Sample.** One clean run through `madengine run` with no profiler. `gpu-monitor.sh` samples the GPUs every 5 s (`amd-smi metric --json`: clocks, temperature, power, utilization, VRAM, throttle flags, ECC) and the host (`/proc`: `iowait`, training-process memory). HIP's device index is not amd-smi's, so `score` averages only the GPUs that carry the run (those holding at least 0.5 percentage points more VRAM than the quietest GPU) and lists them as `monitor_gpus`. With `--probe`, the run also loads `debug-probe/sitecustomize.py`, which writes one JSONL row per optimizer step (tokens, allocator stats, dataloader wait, GC pause, recompiles). The probe is read-only; an error in it disables it and training continues. When the log has no throughput lines (Hugging Face progress bars, for example), `curve --probe` takes tokens/s from the probe's step times instead.
2. **Score.** `debug-tools.py score` applies each cause's checks to the curve, the monitor and the probe, and gives each cause `supported`, `contradicted` or `no_data`. A cause with `no_data` is not ruled out.
3. **Test the top two.** Each test tries to break the explanation:
   - **memory**: a run with `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`. The drop should go away or shrink by half.
   - **data** and **periodic**: a run with a model argument changed (`--arg`), such as more loader workers or a longer checkpoint or eval interval. Without `--arg` the test is not run and the report says so.
   - **throttle**: a second clean run after a 10-minute cool-down, with its own monitor. The drop should come back with the same clock signature.
   - **workload** and **slow_rank**: two profiled windows, before and after the drop (`kernel-tools.py context --mode dispatch --window START:DUR`, then `kernel-tools.py diff`). New kernels and kernels that got slower per call are the evidence. These findings are not verified by a second run.
4. **Verify.** `debug-tools.py verify` confirms a cause only from the curves: the intervention removes or shrinks the drop, or, for throttle, the second run shows it again at a similar step with the throttle score supported.

### The six causes

| Cause | Checks in code | Owner |
|-------|----------------|-------|
| Memory growth or fragmentation | allocated memory grows at least 2% from the middle to the last third; the drop comes after growth starts; with the probe, the reserved-minus-allocated gap grows | model owner |
| Thermal or power throttling | shader clock falls at least 5% at the drop; the slowdown matches the clock ratio within 10%; a throttle flag turns on at the drop (a flag that reads active for the whole run does not count) | node owner |
| Data loading stalls | GPU utilization falls at least 10% while the clock holds (a stalled GPU also draws less power, so power is not tested); with the probe, time waiting on the next batch doubles and is at least 10 ms | model owner |
| Periodic work that gets more expensive | dips repeat at one interval; dip height grows with the step; with the probe, GC pause grows at least 50% | model owner |
| Changes in the workload | with the probe, work per step grows at least 5% while time per token does not rise more than 10% (it may fall when the GPU is used better); recompiles rise at the drop | model owner |
| Communication or synchronization with one slow rank | ranks drop at different steps, or their drop sizes differ by at least 10 points (from per-rank logs). Ranks that move together are `no_data`, not ruled out: a synchronous step (all-reduce) makes every rank wait for the slow one, so their step times match | cluster or node owner |

A profiled run is evidence, not a throughput score. The report says which runs were profiled.

### Notes on the workload check

A throughput metric in tokens per second cannot show "step time per token does not rise": tokens per second is tokens divided by time. The check therefore uses the probe's own step times and token counts, so it works when the probe runs. Without the probe the workload cause is `no_data`, except for recompiles that show up in the profiler windows.

Tokens come from `MAD_DEBUG_TOKENS_PER_STEP` when it is set. Otherwise the probe takes batch size times sequence length from the batch the DataLoader yields, so a run whose sequence length changes is still counted correctly.

## Evidence levels

Every finding carries one level, decided by `debug-tools.py card`:

- `claimed`: a worker said it, and no check passed in code. A slow-rank finding from several nodes that only has per-rank logs also stays here.
- `self_checked`: the code check passed (the cause is `supported`, or the Numeric Doctor check printed `CHECK_RUN=PASS` or `NO_CARD`).
- `verified`: a second run or an intervention confirmed it, as above.
- `accepted`: a person confirmed it:

```bash
python3 .claude/skills/mad-common/debug-tools.py accept --run-dir .mad-debug/<run> --finding memory --by <name>
```

Nothing is posted. The report and the drafts are written to the run folder:

| File | What it is |
|------|------------|
| `report.md` | The route, the curve, the causes table, the findings with their evidence, and what was not ruled out |
| `result.json` | Everything the workflow decided, with the inputs |
| `jira_draft.md` | One draft ticket per finding above `claimed`, with its owner. Not filed |
| `pr_draft.md` | Draft PR text when a `fix.patch` exists. Not opened |
| `.mad-debug/incidents.jsonl` | One line per run, read as priors by later triage |

## Lease

`debug-tools.py lease` writes `lease.json` in the run folder: `max_runtime_sec` (`--max-hours`), `max_gpus` and `max_llm_usd`. Every GPU step is admitted before it starts, and its measured runtime is recorded after. A step that would go over the limit is refused, and the route stops with the reason. The sample run takes at most half the runtime, each test a quarter.

## Helpers

| Path | Role |
|------|------|
| `.claude/skills/mad-common/debug-tools.py` | Stdlib only: `triage`, `bridge`, `curve`, `sample`, `score`, `intervention`, `verify`, `diagnose-hang`, `diagnose-oom`, `lease`, `card`, `accept` |
| `.claude/skills/mad-common/gpu-monitor.sh` | `start`/`status`/`stop` for the host sampler (no GPU lock; read-only) |
| `.claude/skills/mad-common/nd-session.sh` | `start`/`wait`/`status`/`stop` for a headless Numeric Doctor session |
| `.claude/skills/mad-common/debug-probe/sitecustomize.py` | Opt-in, read-only in-process probe (only on when `MAD_DEBUG_PROBE` is set) |
| `.claude/skills/mad-common/kernel-tools.py` | `context --window START_MS:DUR_MS` for dispatch windows; `diff --before/--after` and `diff --ranks` |
| `.claude/workflows/mad-debug.js` | The workflow |

## Tests

GPU-free checks:

```bash
python3 -m unittest discover -s tools/tests -p 'test_debug_tools.py'     # curve, score, verify, lease, card
python3 -m unittest discover -s tools/tests -p 'test_debug_session.py'   # probe, gpu-monitor.sh, nd-session.sh
python3 -m unittest discover -s tools/tests -p 'test_kernel_tools.py'    # windows and diff
node --test tools/tests/claude_workflows.test.mjs                        # routes, stops, leases, tests
```

`tools/tests/fixtures/debug/` holds a deterministic synthetic series for each cause (with a known drop), a healthy series that must score nothing, and a NaN log. `gen.py` regenerates them.

## GPU validation

Run on one 8-GPU MI350X node with `vllm/vllm-openai-rocm:v0.33.0` (torch 2.13, ROCm). The workload is a toy fp32 MLP (8192 wide, AdamW), 3000 steps, with the slowdown starting at step 500. Each run had the probe and `gpu-monitor.sh` attached, and went through `curve` and `score`. The toy harness lives in the gitignored `.mad-debug/validate/`; it is not part of the repo.

| Run | Injected | Curve | Ranked cause |
|---|---|---|---|
| none | nothing | no drop | none |
| memory | a 64 MB tensor kept every 10 steps | ramp, -15% from step 1675 | memory (score 0.67) |
| data | loader sleep grows to 50 ms | ramp, -63% from step 565 | data (1.0) |
| periodic | checkpoint every 50 steps, growing to 800 MB | 50-step period, spikes 82% taller | periodic (0.67) |
| workload | sequence length 128 to 512 | ramp, -64% from step 508 | workload (0.5) |
| data-fixed | data run with the stall removed | no drop | none; `verify --cause data` confirms the data run |
| slow_rank | 2 ranks, rank 1 sleeps, all-reduce each step | both ranks drop at step 530 by the same amount | slow_rank `no_data` |
| numeric | `qwen3_moe_gradient_nan_nohint` through `nd-session.sh` ($8 cap) | KERNEL_BUG in hipBLASLt; card check PASS | numeric route (not a slowdown run) |

**Numeric route:** one example ran through `nd-session.sh` with an $8 cap: `qwen3_moe_gradient_nan_nohint` (8 x MI350X, `run.sh` in place with Docker). It cost $0.95 and took about 14 minutes. The verdict was a hipBLASLt kernel bug (`aten._grouped_mm`, solution 13817 on gfx950), reproduced by an op capsule. Stock failed 200/200 and the recommended workaround `TENSILE_FIXED_WGMXCCCHUNK=0` gave 0/200. `check_run.sh` returned `CHECK_RUN=PASS`. The example's own "Loss is not finite" signal never fired; only gradient-norm spikes showed. Only one example ran.

Not validated on hardware: **throttle** (cannot be injected without root; the flag reads ACTIVE under load on this node, so the check only counts a flag that turns on at the drop), the full `madengine` plan (the bridge refuses until the image is built), the real Claude Code workflow runtime (only the mock-agent tests), and the inference example (out of scope for v1).

Problems the validation found, now fixed:

- The probe installed from a background thread, which deadlocked against the torch import. It now installs at interpreter start, and it imports `torch.optim.optimizer` itself.
- Tokens were read only from `MAD_DEBUG_TOKENS_PER_STEP`, so a changing sequence length was invisible. It now comes from the batch shape when the variable is unset.
- A healthy run showed a "lasting drop" in its last 10 steps. A lasting drop must now cover at least a fifth of the run.
- Three random dips looked periodic. Periodic needs at least four dips, with gaps within 10% of the median period.
- HIP's device index is not amd-smi's: the job ran on amd-smi GPU 3, and averaging all eight GPUs diluted it to near zero. `score` now averages only the GPUs holding at least 0.5 points more VRAM than the quietest one.
- The data check required power to stay normal, but a stalled GPU draws less power. It now requires the clock to hold.
- The throttle flag was ACTIVE for the whole busy run, so it counts only when it turns on at the drop.
- Time per token must not rise more than 10%. Falling time per token is the GPU working better on more tokens.
- With a synchronous all-reduce, the ranks move together even when one is slow. Those ranks are `no_data`, not `contradicted`.

## Limits

- **Inference serving slowdowns.** When a log contains vLLM (`Avg generation throughput`, `GPU KV cache usage`, `Waiting`/`Swapped`, `Prefix cache hit rate`) or SGLang (`gen throughput (token/s)`, `token usage`, `#queue-req`, `#token`) engine stats instead of training `step N` lines, `curve` automatically tags it `workload_kind: "serving"` and `score` switches to six serving causes: `kv_cache`, `throttle`, `memory`, `host_cpu`, `request_mix`, and `slow_rank`. The opt-in `Optimizer.step` probe is training-only and is not needed for serving logs.
- **Hangs (`--kind hang`).** `debug-tools.py diagnose-hang` classifies hangs from logs and optional `monitor.csv` into `collective_hang` (RCCL/NCCL watchdog or rank timeout), `gpu_busy_hang` (GPU util ≥ 90% with no step progress in the log tail), `dataloader_hang` (worker/shm stall), or `host_deadlock` (GPU idle + Python lock/faulthandler). Busy GPUs with a moving step counter are not a hang: `diagnose-hang` reports `unknown_hang` titled "No hang", and `hang_digest.py` reports `no_hang_progressing`. A run whose log has its `performance:` line finished on its own, so an idle GPU after it is not a deadlock: `diagnose-hang` reports `unknown_hang` titled "No hang: the run completed", and `hang_digest.py` reports `no_hang_completed`. This check comes before every other rule. Utilization is read from the GPUs that carry the run only.
- **OOM (`--kind oom`).** `debug-tools.py diagnose-oom` classifies GPU/host OOMs into `gpu_fragmentation` (reserved-but-unallocated VRAM ≥ 1 GiB — automatically testable with `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`), `gpu_leak` (a leak-snapshot diff, or a VRAM climb of at least 15 points when at least 2 training steps finished before the OOM; with no step counter in the log the climb gives low confidence), `gpu_capacity`, or `host_oom` (`MemoryError` / `oom-killer` / SIGKILL). Fatal non-OOM crashes (segfaults, HIP illegal memory access) remain `out_of_scope`.
- **Long runs cost time.** The sample must be long enough to show the drop. `curve` reports `needed_steps`; the workflow does not extend a run by itself. Pass a model argument such as `--arg steps=<n>` to a run you size yourself.
- **Probe for PyTorch only.** Without it, the fragmentation, data, GC and recompile checks have no data and the cause stays `no_data`.
- **amd-smi field names vary.** The monitor reads `amd-smi metric --json` and fails with a message naming the missing field.
- **Out of scope:** fatal non-OOM crashes (segfaults, HIP illegal memory access), QualityLoop, PR Pundit, and posting anything anywhere.
- **Not yet validated on hardware:** real hang and OOM reproductions through `--execute`, real SGLang serving logs (vLLM V1 logs were verified on 1 MI350X), and thermal/power throttling injection.
