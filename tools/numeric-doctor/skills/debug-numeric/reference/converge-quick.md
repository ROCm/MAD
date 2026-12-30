# The convergence lane: hypotheses first, one round of decisive tests, then the short finish or the kernel

Read instead of `step1-ask.md` when the request is a **convergence gap** -- no NaN, no spike, the run converges
worse than a reference -- and the run fits one node (each arm <= 8 GPUs). It replaces `step1-ask.md`, `env.md`,
`step1-priors.md` and `step1-converge.md` for that case. Read the full file instead, and only it, when you meet:
an `image:` reference (`step1-converge.md`), a multi-node run or a launcher that is not a container around one
command (`step1-ask.md`), `<PRIORS>` other than none (`step1-priors.md`), a runtime failure (`env-runtime.md`), or
no hypothesis left after step 3 (`step2-converge.md`: the statistical ladder). Ask the user only `<RUN_SCRIPT>` and
`<REFERENCE>` (what it converges worse than) if the request lacks them; every other setting is its default.

## 1. Set up (three calls)

`<ARTIFACT_DIR>` = `<REPO_ROOT>/artifacts/<RUN_TAG>`; `LG="python3 <REPO_ROOT>/scripts/ledger.py <ARTIFACT_DIR>/ledger.md"`.
One call: one `$LG note step1 ...` per fact (no start / end lines: `toolbox.md`) -- `SKILL_COMMIT`, `RUN_SCRIPT`,
`REFERENCE`, `PRIORS=none`, and the defaults in one line: `settings (default): seeds wave k=3, steps 7-8 yes,
default budgets`.

**Unwrap the run script** (it starts its own container; `nd` cannot run a container in a container) -- read it
and its README once:
* the **image** it runs (with its digest) -> `IMAGE=`; every `-e K=V` / `--env K=V` -> `EXTRA_ENV="K=V ..."`
  (not `USER`, `LOGNAME`, `HOME`, `HIP_VISIBLE_DEVICES`, `TORCHINDUCTOR_CACHE_DIR`: nd sets those); a cache or
  model dir it mounts -> `$ND_ART/<dir>`; docker flags nd sets (`--device`, `--group-add`, `--ipc=host`,
  `--network=host`, `--shm-size`, `--security-opt`) are dropped, any other -> `DOCKER_ARGS`;
* the **command** inside the container for the bad configuration (A) and, for a `config:` reference, what the
  good one changes: an environment value (-> `REF_SETS='VAR=VALUE'`: REF = A + it, nothing else) or script arguments (-> `REF_ARGS='...'` with
  `REF_PLAIN=1`); paths as `$ND_REPO/...`, the seed as `--seed $ND_SEED` (`$ND_SEED1` if 0 is rejected);
* its **preparation** (a model download, a warm-up): one job before the wave.
* `<HORIZON>`: the run's own length (its default steps) unless the user's logs show an earlier gap.

```bash
<REPO_ROOT>/scripts/nd profile <site> --art <ARTIFACT_DIR> IMAGE=<image@digest> [EXTRA_ENV="..."] [DOCKER_ARGS="..."]
export ND_ENV=<ARTIFACT_DIR>/env.sh   # prefix every later nd call with it: exports do not persist between calls
python3 <REPO_ROOT>/scripts/source_suspects.py <RUN_SCRIPT> --json <ARTIFACT_DIR>/source_suspects.json
nd submit --name prep --gpus 1 -- exec.sh -- '<preparation, if any>; python3 -m gpu_check --torch'
```

Ledger the profile line, the unwrapped command, and the device line of `gpu_check` (`nd wait prep --max 240`).

**Source suspects.** `SOURCE_SUSPECT <file>:<line> kind=... cond=<guard> | <line>` lists the lines of the run's
own code that change numbers outside the libraries. Read each hit's function (a window, not the file).

## 2. Hypotheses first (no GPU)

The reference says what differs between A and REF; that difference is the bisection. Before any wave, write 1-3
ranked hypotheses -- each a component that differs, and its cheapest decisive test -- and ledger them
(`$LG note step2 "H1: <component> -- <why> -- test: <..>"`). Read the script around what differs:

| hypothesis | where it comes from | decisive test |
|---|---|---|
| **a line / setting** of the run's code computes something REF's configuration does not | a source suspect whose guard is A's setting; a `run_diff.py` config value | its arm in the seeds wave: `ARGS_ARMS='<name>=<the flag that disables it>'`, or a patched copy of the script's dir under `<ARTIFACT_DIR>/suspects/<name>/` and `CMD_ARMS='<name>=<A's command on the copy>'` |
| **a module computes wrong** in A: a kernel / library / implementation REF does not use -- an attention backend or its kernel options, a BLAS library or its version (an image reference), a precision / quantisation recipe, a compiled or fused module | the reference's difference names the component; the modules that run it are the suspects | the **module probe** (below): those modules replayed against float64, alone and contended, per variant |
| **run-to-run nondeterminism** in A (the user says the curve changes with the same seed) | the request; a same-seed repeat | the probe's contended replays; the seeds wave's same-seed repeat |

## 3. The decisive tests (one round: both jobs at once)

**The module probe** -- A alone, a short run (`--steps <PROBE_FROM + 4>` or the trainer's equivalent), the
suspected modules captured at one step and each replayed `PROBE_ITERS` times against float64, alone and under
contention (`PROBE_CONTEND`, default `none side-stream`), once per `PROBE_ENV` variant (REF's environment when it
is one, a workaround you suspect). One job, about a minute of GPU:

```bash
CMD='<A command, short>' PROBE='<regex on module names: the suspects, e.g. ^layers\.0\.(attn|mlp)>' PROBE_ITERS=200 \
  [PROBE_ENV='<name>=<VAR=V ...>;...'] [GPUS_PER_RUN=..] \
  ND_ENV=<ARTIFACT_DIR>/env.sh nd submit --name probe --gpus 8 --exclusive --step step2 --wait 200 -- diff_wave.sh
# MODULE_PROBE module=<m> variant=<v> contend=<c> MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> bad=<k>/<N> worst=<rel> result=<r>
# MODULE_PROBE_RESULT=WRONG module=<m> gated=<no|contention> [fixed_by=<variants>] | CLEAN modules=<n> | NO_CAPSULES
```

**An op outside every module** -- a loss, a custom `autograd.Function`, a functional helper in the training loop
(the probe hooks module calls only): add `PROBE_OPS='aten\.(mm|addmm|bmm|baddbmm)'` -- every such GEMM in the
probed step is recomputed in float64 in the run (`OP_PROBE op=... shapes=... rel=.. frac_off=.. rows_off=k/rows
<WRONG|ok>`, `OP_PROBE_RESULT=WRONG|CLEAN`; `rows_off` = whole rows wrong: a store or a bound, not rounding). A
fault that needs contention may not fire in that one step; the module replay's `--contend` is its test.

Any module of the model can be probed (a container without parameters of its own too); a class defined in the
training script replays from `<dir>/model_src/` (the probe copies the run's files there; the script's set-up runs
under the run's own command line, never its loop). Module names are the model's (`named_modules()`: read them from the script's class; a wrapper prefix such as
`_orig_mod.` / `module.` is part of the name). `NO_CAPSULES`: nothing matched or the run ended before
`PROBE_FROM` (2) -- fix the regex / steps, once.

**The seeds wave** -- proves the gap on the model and tests the line / setting hypotheses; submit it in the same
call as the probe:

```bash
CMD='<A command>' SEEDS=3 ARMS='A REF' GPUS_PER_RUN=<GPUs one run uses: 8 for a torchrun of 8> \
  [REF_SETS='VAR=VALUE'] [REF_ARGS='...' REF_PLAIN=1] [MIN_EFFECT='gnorm=<the reported gap / 2>' when it is under 10% gnorm / 1% loss] \
  [ARGS_ARMS='<name>=<args>'] [CMD_ARMS='<name>=<command>'] [ENV_ARMS='<name>=<VAR=V ...>'] \
  [CURVES=log LOGRE='loss=<regex (step, value)>'] \
  ND_ENV=<ARTIFACT_DIR>/env.sh nd submit --name converge --gpus 8 --exclusive --step step2 --wait 200 -- diff_wave.sh
ND_ENV=<ARTIFACT_DIR>/env.sh nd wait probe converge --max 240     # repeat until both are DONE
# CONVERGE_WAVE_RESULT=<verdict> switch=<s|-> dir=<ARTIFACT_DIR>/diff/<job> [same_seed=...]
```

`CURVES=log` when the trainer prints its loss but never calls `clip_grad_norm_` or a scalar `backward()` the tap
sees (Megatron, a custom loop). Leave `PAIRED` unset (the wave re-judges a `NOISE_TOO_HIGH` itself). Ledger both
result lines.

| result | the cause | next |
|---|---|---|
| seeds `DIVERGE switch=<suspect>` (its `CONVERGE_ARM` not `DIVERGE`, `vs_a=DIVERGE`) | that line / setting | the short finish below |
| seeds `DIVERGE switch=<a catalogue switch>`, a `config:` REF that is one environment value, probe `CLEAN` | that setting | the short finish with `--component model_config --verdict none --fix-kind config_change --change VAR=VALUE` |
| probe `WRONG module=<m> gated=no` | `<m>`'s kernel computes wrong on every call | **`kernel-lane.md`** (steps 6-9: the deep job, the fix job beside a seeds wave, `kernel_finish.py`); its capsule `<ARTIFACT_DIR>/diff/<job>/A/modcheck_<m>.pt` is the reproducer |
| probe `WRONG module=<m> gated=dynamic` (or `dynamic+contention`) | `<m>`'s compiled kernel is wrong only as training compiles it -- with dynamic shapes (a shape that changed: a warm-up, a variable length) -- the replay's static compile is another kernel | **`kernel-lane.md`** (every replay `--dynamic`, carried by its jobs); `fixed_by=` are the first fix candidates |
| probe `WRONG module=<m> gated=contention` | a race in `<m>`'s kernel, needing concurrent GPU work | **`kernel-lane.md`** (every replay contended, carried by its jobs: the solution sweep, the barrier / wait patch sweep, every candidate); `fixed_by=` are the first fix candidates |
| `OP_PROBE_RESULT=WRONG op=<op> shapes=<..>` | that library call computes wrong (`rows_off` > 0: rows never written or written wrong -- a store / bound fault; `near=2^k`: the wrong region starts at a power-of-two byte offset -- a bound) | **`kernel-lane.md`** *The op case* |
| no hypothesis survives (probe `CLEAN`, no suspect closes the gap, or `CONVERGE_NONDETERMINISTIC` unexplained) | not where you looked | **the survey** below -- measurements that make new hypotheses |

## 4. The survey: when the first hypotheses fail

Measure broadly, once, to make new hypotheses -- two jobs at once, then back to step 3 with what they name (at
most two rounds; then `step2-converge.md`'s statistical ladder: Locate, lockstep):

* **the wide probe**: `PROBE='.' PROBE_MAX=12 PROBE_OPS='aten\.(mm|addmm|bmm|baddbmm)'` -- every module with
  parameters and every GEMM, alone and contended;
* **the catalogue + Locate wave**: `SEEDS=3` with the catalogue's switches (`EXTRA=train` and what `run_diff.py`
  names) -- the switch that closes the gap names a component family; then one `TELEMETRY=1 ARMS='A A2 REF'` short
  wave (`step2-converge.md` *Locate*): the first tensor / phase that leaves REF (`INTERMITTENT`: a race; `GLOBAL
  phase=fwd first=<m>`: a formula / implementation; `TELEMETRY_HPARAM`: a schedule; `TELEMETRY_DATA`: data).

Each finding becomes a hypothesis with its decisive test (a named module -> the probe on it; a switch family -> its
modules; a library version (`run_diff.py`) -> the probe in both images via `ND_ENV`).

## The short finish (one call, steps 3-9)

Say why the line is wrong (against the library's own behaviour, the formula it replaces, the docstring's
premise) -- from the function you read -- then:

```bash
python3 <REPO_ROOT>/scripts/converge_finish.py <ARTIFACT_DIR> --wave <wave dir> --arm flip_<name> \
  --source <file.py:function> [--config key=value] [--env VAR=VALUE] \
  --component <model_code|model_config|data> --verdict <MODEL_WRONG_VALUE|none> --mechanism '<one line>' \
  --defence '<none | the guard and why it missed>' --fix-kind <source_patch|config_change> \
  --change <file.py:function | key=value> [--alt <the flag / value that avoids it>] [--condition '<..>'] \
  [--reproducer '<stock k/N -> fixed 0/N>' --repro-cmd '<command>']   # the smallest script that shows it
# CONVERGE_FINISH=DONE card=OK escalate=no report=<ARTIFACT_DIR>/report.md
```

`--config` / `--env`: A's setting under which the faulty code runs (`splitk_dither=on`), never the fix's value -- that
goes in `--change` / `--alt`. `--component` / `--verdict`: a line of the run's code computes wrong (a hook, a formula, a patched function, a
hand-written schedule or update) -> `model_code` + `MODEL_WRONG_VALUE`; the code is right and a value is wrong (an
lr, eps, batch size in a config or the launcher) -> `model_config` + `none`; which samples a rank reads (sampler,
shard arithmetic, duplication) -> `data` + `none`. `REFUSED`: the full path (`step2-converge.md`). `card=` not
OK: fix the named field in result.json, re-run `result_card.py check`. The run ends there: final message = the
report's verdict line, its path, and any defect you hit in the skill or scripts.
