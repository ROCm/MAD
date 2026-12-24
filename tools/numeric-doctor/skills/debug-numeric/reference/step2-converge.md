# Step 2, a convergence gap: the seeds wave -- is it real, and which switch removes it

Read after `step1-converge.md` (a convergence gap, `<REFERENCE>` and `<HORIZON>` set), or when a differential
wave prints `ND_DIFF_TREND` (`step2-diff.md`). Two runs of one training configuration drift apart by themselves
(backward atomics, amplified step by step), so one pair of curves can never show a slow divergence: each arm runs
k times and `scripts/curve_compare.py` tests the gap against the spread of the seeds.

## Run

```bash
CMD='<the model for <HORIZON> steps, once, as nd run takes it -- with --seed $ND_SEED>' SEEDS=3 \
  ND_ENV=<ENV> scripts/nd submit --name converge --gpus 8 --exclusive --step step2 -- diff_wave.sh
nd wait converge --max 240     # last line: CONVERGE_WAVE_RESULT=<verdict> switch=<s|-> dir=<ART>/diff/<job>
```

The arms: A (the user's configuration), REF and one `flip_<s>` per switch of the catalogue (`python3
scripts/configs.py list`; `ONLY` / `DROP` / `EXTRA=fp32`, `SETS='VAR=VALUE'`), each run k times as `<arm>.s<i>`
with `ND_SEED=<i>` (`$ND_SEED1` = i + 1 for a trainer that rejects seed 0: Megatron); no A2 (the seeds are the noise). **`<REFERENCE>` decides REF:** `none` -- the catalogue's
reference (every switch on its safe side); `config:` -- REF is A with the good configuration: its
environment flags as `ARMS='A REF' SETS=...`, its script arguments as `REF_ARGS='--precision bf16'` (appended to
REF's command) with `REF_PLAIN=1` (REF gets none of the catalogue's switches: A + `REF_ARGS`, nothing else); each `run_diff.py` suspect (`step1-converge.md`) is one more arm (a `SETS` value, or
an `ARGS_ARMS` entry when it is a script argument). **Script-argument bisection:** `ARGS_ARMS='<name>=<args>;...'`
adds one `flip_<name>` arm per entry -- A's command + `<args>` -- judged like a switch's arm: the trainer's own
options (a `--use-*` / `--no-*` flag of the trainer), which no environment switch reaches. `CMD_ARMS='<name>=<command>;...'`:
`flip_<name>` runs `<command>` instead of A's -- a source suspect's patched copy (`step1-converge.md`). With
`REF_PLAIN=1`, A and REF run the same kernels, so *Locate* uses its tighter same-kernel floors (`--same-kernels`).

**The training switches** are extras, never in the default arms -- each is inert where the run does not use its
component and would cost k runs for nothing. Add them by what the run uses (the `run_diff.py` manifest, the
script): `EXTRA=train` is all of them but `fp32` (add it by name: `EXTRA=train,fp32`), or name them -- `optimizer` (fused / foreach -> for-loop: any training
run), `deterministic`, `te_fp8` / `te_triton` (TransformerEngine installed and used: fp8 / MX recipes, ROCm's
Triton cast-transpose), `fa_bwd_asm` (Dao flash-attention's CK backend), `nccl_proto` (world size > 1), and
`fp32` (autocast off: a precision question; weights stored in bf16 stay bf16). **A low-precision recipe
(fp8 / MXFP4) converging worse than bf16:** keep the recipe in REF -- add `te_triton` (and the kernel switches),
not `te_fp8` -- so the bisection asks which kernel of the recipe, not whether 4 bits cost accuracy; a separate
`ONLY=te_fp8` wave answers that question if the kernels come back clean (2026-12-16, an MXFP4
example: native MXFP4 ended within 2% of bf16, the Triton cast-transpose path 22% above it).

**The user's settings live in the environment, never in `CMD`**: a `VAR=value` in front of the command wins over
the arm's environment, so every arm would run the user's value; the wave refuses it
(`DIFF_WAVE_RESULT=CMD_PINS_SWITCH <VAR>`): put it in the profile (`nd profile ... EXTRA_ENV="VAR=value"`), as
the run script's `-e VAR=value` is unwrapped (`step1-ask.md`).

`image:` -- REF runs in the good image, in a wave of its own, and A's wave reads it:

```bash
CMD=... SEEDS=3 ARMS=REF REF_PLAIN=1 ND_ENV=<good env.sh> nd submit ... -- diff_wave.sh
#   CONVERGE_WAVE_RESULT=RECORDED arms=REF runs=3 dir=<good dir>
CMD=... SEEDS=3 ARMS='A <flips>' REF_FROM=<good dir> ND_ENV=<ENV> nd submit ... -- diff_wave.sh
```

**The same-seed repeat** (on by default, `DETCHECK=0` turns it off): A and REF run seed 0 a second time
(`<arm>.d0`, two runs). A deterministic configuration repeats itself bit for bit; the result line ends
`same_seed=A:<identical|differs@t>,REF:<..>`. **`A:differs`, `REF:identical`** (also printed as
`CONVERGE_NONDETERMINISTIC`): A's configuration computes differently run to run where REF's does not -- a race,
a contention-dependent kernel, uninitialised memory, atomics A uses and REF does not. That is the strongest clue a
gap can give: the fault is random, so (a) read the seeds verdict unpaired, with 5 seeds if it is `NOISE_TOO_HIGH`;
(b) a switch the wave names may only move the race (a slower path, fp32 changing the kernels), not name it -- treat
it as a workaround, not a cause; (c) *Locate* with `ARMS='A A2 REF'` and look for `INTERMITTENT`; (d) lockstep's
module check and the contended replay (`step4-lockstep.md`). Both arms differing: nondeterminism is not what tells
them apart (ordinary atomics) -- go on as usual.

**REF is not always the safer side.** The catalogue's REF turns every switch to its conservative side, which is
not always the more accurate one: rocBLAS's bf16 GEMM with a very long K (~1M) can be ~20x further from float64
than hipBLASLt's (2026-12-16: REF and `flip_blas` converged *worse* than the user's good run). A `DIVERGE` with `direction=-`
(A lower than REF), or a REF worse than the user's own good run: REF is the odd one -- name the reference with
`<REFERENCE>` (`config:` / `image:`, `REF_PLAIN=1`), not the catalogue.

**Curves.** By default the tap's `outputs.jsonl` (the loss of every scalar `backward()`, the grad norm of
`clip_grad_norm_`). A trainer that computes them elsewhere (Megatron, a custom clip, a loss averaged over
micro-batches): `CURVES=log` reads each run's log with the built-in patterns or `LOGRE` (one `NAME=REGEX` per line,
groups (step, value)) -- an eval metric the trainer logs is one more `LOGRE` line. **`PAIRED=1`** for a short
horizon or a very noisy loss (a loss that moves by more than ~10% from batch to batch: 2026-12-16, 3 unpaired seeds
`NOISE_TOO_HIGH`, the same seeds paired `DIVERGE` at p < 0.001) (seed i of A and of REF see the same batches; with 3 pairs the test has 2 degrees of
freedom and loses to the default when the runs drift apart -- `curve_compare.py`). Not when the fault is random (`same_seed=A:differs`): A's runs then vary by more than
the batches, and pairing throws the pairs' spread at the test (2026-12-16: paired 3 seeds `NOISE_TOO_HIGH`,
unpaired 5 `DIVERGE`). An unpaired `NOISE_TOO_HIGH` with >= 3 seeds and a
deterministic A is re-judged paired by the wave itself, on the same runs (`CONVERGE_PAIRED unpaired=... paired=...`;
`curve.unpaired.txt` kept) -- no second wave for it. Ledger the result line and
`curve.txt`'s `CONVERGE_ARM` lines.

## Read the verdict

| `CONVERGE_WAVE_RESULT` | meaning | next |
|---|---|---|
| `DIVERGE switch=<s>` | A's curve leaves REF's seed band from step `at` (3 windows in a row, p < 0.01, >= 1% for the loss / 10% for the grad norm), and flipping `<s>` alone brings it back (that arm does not diverge from REF, and A diverges from it: `vs_a=DIVERGE`) | **the signal.** `<s>` names the component; the broad workaround is the switch itself (ledger it now -- step 8 reports it). Then *Into the ladder* below |
| `DIVERGE switch=<suspect>` (a source-suspect arm, `step1-converge.md`) | the suspect line alone closes the gap: the arm is `SAME` as REF and diverges from A | **the cause is that code**: the wave was already the per-factor experiment (on: the gap; off: none) and the fix's validation on the model. *The short finish* below -- the run ends there |
| `DIVERGE switch=NONE_SINGLE` | real, but no single switch removes it | two switches together (`ARMS`), the fp32 extra, the `run_diff.py` suspects as arms; or a config / data bug -- re-read `run_diff.json` |
| `DIVERGE switch=-` | real; no flip arms ran (`ARMS='A REF'`, an image reference) | the bisection: a wave with the catalogue's arms, in the bad image |
| `SAME` | equivalence shown: over the last third of `<HORIZON>` the gap's 90% interval lies inside +-1% | report it: no convergence difference between these configurations at this horizon. A gap the user still sees later: a longer `<HORIZON>` |
| `NOISE_TOO_HIGH` | neither: the seeds' spread hides a gap of 1% | the tensor level first -- *Locate*, then `step4-lockstep.md`: one step's numbers resolve a bias the curves cannot (2026-12-16: a planted kernel bias `NOISE_TOO_HIGH` at 600 steps, `MODCHECK WRONG` ratio 60 in a 6-step lockstep). Then, for the curve itself: more seeds (`SEEDS=5`), a longer horizon, `PAIRED=1` on a noisy short run; the user's `first_gap` was clear but the wave's is not: the wave did not reproduce the user's setup (image, data, steps) -- check before spending more |
| `NONFINITE` | a run went NaN | the NaN path: step 4 with this run's command (`step4-run.md`) -- a NaN is the better signal |
| `NO_OUTPUTS` / `NO_OVERLAP` | the tap saw no step / the arms logged different steps | `CURVES=log` (+ `LOGRE`); the same logging interval in every arm |

`growing=yes` on a DIVERGE = the gap widens over the run (a bias that accumulates: a wrong kernel, precision, an
optimizer term); `growing=no` = an offset from early on (a config difference, a wrong scale, data). `direction=-`
(A converges *lower* than REF) is still a difference: a training loss below the reference can be a leak (a
duplicated batch, a mask), report it the same way.

## The short finish

A source suspect's arm (or a `run_diff.py` config value's) closes the gap: `DIVERGE switch=<arm>`, its
`CONVERGE_ARM name=<arm>` not `DIVERGE` against REF and `vs_a=DIVERGE`. Read the suspect line's function once more
if you have not (why is it wrong? against what -- the library's own behaviour, the formula it replaces, the
docstring's premise), then ONE call does steps 3-9 -- no Locate, lockstep, capture, reproducer package, fix
harness or NaN report, and no step 3-9 file to read:

```bash
python3 <REPO_ROOT>/scripts/converge_finish.py <ARTIFACT_DIR> --wave <wave dir> --arm flip_<name> \
  [--curve <a re-judged curve_compare output>] --source <file.py:function> [--config key=value] [--env VAR=VALUE] \
  --component <model_code|model_config|data> --verdict <MODEL_WRONG_VALUE|none> --mechanism '<one line>' \
  --defence '<none | the guard and why it missed>' --fix-kind <source_patch|config_change> \
  --change <file.py:function | key=value> [--alt <the flag / value that avoids it>] [--condition '<..>']
# CONVERGE_FINISH=DONE card=OK escalate=no report=<ARTIFACT_DIR>/report.md
```

It writes ROOT_CAUSE.md, fix/README.md, report.md and result.json (step9-report.md's spellings: `--component`
and `--verdict` by its rules -- a line of code computes wrong: `model_code` + `MODEL_WRONG_VALUE`; the code is
right, a value wrong: `model_config` + `none`; which samples a rank reads: `data` + `none`), checks the card and
logs steps 3-9. `REFUSED` (the wave is not `DIVERGE`, the arm does not close it, or A is nondeterministic): the
full path. `card=` not OK: fix the named field in result.json and re-run `result_card.py check`. Then the run's
final message: the report's verdict, its path, and the defects you hit.

## Locate: the first tensor that leaves the reference

After a `DIVERGE`: which tensor, in which phase of the step, computes differently first. One wave, one seed (the
same batches in every arm), a short horizon -- a fault in a kernel shows from the first steps, while two correct
implementations drift apart step by step and only blur it later:

```bash
CMD='<the model for 20-50 steps, a fixed seed>' TELEMETRY=1 ARMS='A A2 REF' \
  ND_ENV=<ENV> scripts/nd submit --name locate --gpus 8 --exclusive --step step2 -- diff_wave.sh
nd wait locate --max 240     # TELEMETRY_RESULT=... before the last line; <dir>/telemetry.txt, telemetry.json
```

The tap (`scripts/diff_tap/nd_train_tap.py`, no model edit) records per optimizer step every module's output,
every parameter's gradient and every parameter after the step -- its norm and 4 random-sign projections, so two
runs' relative difference is estimated without a copy of the model; `scripts/telemetry_compare.py` judges each
tensor against a calibrated floor, the run-to-run noise (A vs A2), the other tensors, the same tensor in the other
layers and its own earlier steps (the rules: its docstring).

| `TELEMETRY_RESULT` | meaning | next |
|---|---|---|
| `FIRST step=<t> phase=bwd kind=grad layers=<i,..> top=<p>` | these parameters' gradients differ first, with the forward still the same: a backward kernel (wgrad / dgrad GEMM, attention backward, a fused norm backward) of those layers | `step4-lockstep.md` with `MODCHECK` on the module owning `<p>` |
| `CLASS step=<t> phase=<p> group=model.layers.#.<x>` | one tensor in every layer moves far above the rest: the same op everywhere -- a kernel wrong for one shape | `step4-lockstep.md` with `MODCHECK='<x without .weight>$'` |
| `FIRST ... phase=fwd kind=act top=<module>` | that module's output differs with the same weights: a forward kernel | `step4-lockstep.md` with `MODCHECK` on that module |
| `FIRST ... phase=optim kind=param` | same gradients, different update: the optimizer (fused vs for-loop, eps, a master-weight cast) -- `grad_ratio=` on the line and phase `bwd` instead: the gradients were already off, under their floor, and Adam scaled the error up | the `optimizer` arm, then *Into the ladder* |
| `GLOBAL step=<t> phase=<p> kind=<k>` | every tensor of that kind moves at once: a global setting (precision, a library everywhere, the optimizer on all parameters) | the switch the seeds wave named is the answer; report it |
| `INTERMITTENT run=<A\|A2> step=<t> phase=<p> kind=<k> tensor=<n> rel=<..> agree=<..> x<j> spikes=<n>` | ONE of A's two runs jumps away from both others at step t while those two still agree (x`<j>` their agreement): a fault that fires in some runs and steps -- a race, a contention-dependent kernel. `TELEMETRY_SPIKE` lines list each. The run is off everywhere afterwards (its weights moved); the first tensor and phase are what counts | lockstep with `MODCHECK` on the module owning `<n>` (a weight's gradient: that module; `phase=fwd`: the module itself), and the contended replay (`step4-lockstep.md`). 2026-12-17: a fault that fired in one run of three, `x182` at step 2, where the rules below said `NONE_ABOVE` |
| `NONFINITE step=<t> phase=<p> kind=<k> tensor=<n> runs=<..> tensors=<c>` | `<n>` is NaN / Inf in `<runs>` and finite in the others: the first such tensor in the order the step computed them, so the one nearest its producer. `runs=A` or `A2` alone: a fault that fires in some runs. `nonfinite_step=<t>` on another result: that one came first, the NaN later. `nonfinite_all=<c>`: tensors non-finite in every run (a skipped fp16 step, a placeholder gradient): not a difference | lockstep with `MODCHECK` on the module owning `<n>` (its `origin=` says made there or received); a NaN that recurs: the NaN ladder, `step4-run.md` |
| `NONE_ABOVE` | no tensor leaves the noise within the horizon | the fault needs state (fp8 amax history, optimizer moments): a longer horizon, or `TELEMETRY=<N>` with a later start; or it is in data / config, not a kernel |

**Several ranks** (`GPUS_PER_RUN=8`, `CMD` = the `torchrun` line): every rank records; the comparison runs rank by
rank (`TELEMETRY_RESULT[rank k]`), and each arm's own ranks are checked against each other --
`TELEMETRY_DATA shared=<ranks>` (those ranks read the same batches: in a data-parallel group, duplicated data) and
`TELEMETRY_REPLICAS=DIVERGE step=<t> tensor=<t> ranks=<r>` (replicated weights or gradients that should agree bit for
bit do not: a collective, an RNG, data or ordering fault on those ranks; FSDP shards, `@shard` (Megatron's
distributed optimizer too: `<param>@shard`, `module.` stripped; pipeline stages reuse local layer indexes, so
`decoder.layers.0` exists on every stage -- read names per rank, `topology.r<k>.json` says each rank's pp / tp / dp), are not compared
across ranks). Ranks are grouped first (`TELEMETRY_GROUPS`), by what holds before training: Megatron's topology files,
else equal weights before the first update (the `init` record), else -- nothing replicated: FSDP, a distributed
optimizer -- the same module and parameter set; data and replicas are checked within a group only. A group smaller than
another with the same tensors is odd ranks, compared with the piece they are closest to: a rank off from the start is
`DIVERGE`, `kind=init` when it was off before training (weights never broadcast, a seed per rank). `NONE groups=0`: no two
ranks are replicas, nothing was compared -- not an `AGREE`. A kind with under 4 tensors (a pipeline stage's few parameters) that moves as a
whole is reported `FIRST` with the tensors named, not `GLOBAL`. `COLLCHECK=1` adds the collective check (`step4-lockstep.md`). Validated 2026-12-16 on planted faults in an
FSDP2 run of 8 ranks (data, a collective, a gradient on every replica): each localised; a clean pair `NONE_ABOVE`.

**Compare against the fixing arm** when REF changes many switches at once: `ARMS='A A2 flip_<s>'` and
`telemetry_compare.py --a A/... --a2 A2/... --ref flip_<s>/telemetry.jsonl` by hand -- only that switch differs.
A marginal verdict (score near 1): calibrate on a clean pair of this model (`telemetry_compare.py --calibrate`)
and pass `--floor kind=<p99>`. Limits: tensors under 256 elements (per rank) are not recorded; gradients are read as backward writes them,
before any clipping;
modules inside a torch.compile'd region are seen at its boundary only (`TORCHDYNAMO_DISABLE=1` on all three arms
when the switch is not compile). Validated 2026-12-16 (Qwen2.5-0.5B fine-tune, 50 steps, MI350X): 4 clean pairs
`NONE_ABOVE`; gradient biases planted in several layer sets (and a weak one, invisible to the seeds wave) each
`FIRST step=0 phase=bwd` with exactly the planted layers. Cost ~0.1 s a step on top of the run.

## Into the ladder

A located tensor goes to `step4-lockstep.md` (lockstep + the module check: the module that computes wrong, and its
reproducer). When that ends `CLEAN`, or no tensor was located:

* **The switch names a kernel or library path** (attention backend, BLAS, TF32, an aiter / TE / Triton kernel):
  step 4 with `step4-explode.md`'s value checks narrowed to that component -- `NAN_CAPTURE_TWIN_EVERY` /
  `NAN_CAPTURE_VERIFY_EVERY` / `NAN_CAPTURE_RERUN_EVERY` with `NAN_CAPTURE_OP_CLASSES` / `NAN_CAPTURE_TWIN_OPS`
  for it -- narrowed further to the layers and phase *Locate* named --, armed from the step it named (else the
  window before `at`; `NAN_CAPTURE_ARM_AFTER_STEPS`); `<NAN_SIGNAL>` = the capture's own
  `WRONG VALUE` hit. A hit: steps 5-9 as usual. No hit: the error is below the checks' per-call floors (a small
  bias): report the switch as the workaround and `NO_ROOT_CAUSE` with the wave's evidence.
* **The switch is a configuration** (a flag `run_diff.py` found, an optimizer choice, overlap / defer, the
  collective protocol): validate the switch as the fix -- a seeds wave of A with it set must come back `SAME`
  against REF -- and report it (step 9); a collective protocol: `step7-case-collective.md`.
* **The fix is validated by the same test**: A with the fix vs REF, k seeds, `<HORIZON>` steps -> `SAME`
  (in step 8 this test stands where a NaN fix compares NaN rates).

## Cost

One wave = (arms x k) runs of `<HORIZON>` steps, side by side on one node. Measured 2026-12-16 (MI350X node,
Qwen2.5-0.5B fine-tune, 600 steps, batch 16): 6 arms x 3 seeds 5-6 min, 3 arms x 3 seeds 3 min, image cached. Narrow the arms (`ONLY`) to the `run_diff.py`
suspects and the components the model uses before a long horizon.
