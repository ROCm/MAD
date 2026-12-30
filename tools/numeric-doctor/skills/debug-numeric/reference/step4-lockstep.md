# Step 4, a convergence gap: lockstep and the module check -- from a tensor to a module that computes wrong

Read after `step2-converge.md` *Locate* named a tensor or a class of tensors (`FIRST` / `CLASS`), or when the seeds
wave says `NOISE_TOO_HIGH` while the user's gap is real: a small bias the curves cannot resolve is often plain in
one step's numbers. Free-running arms drift apart step by step, so beyond the first steps they never compare the
same computation; **lockstep** makes every step of a window start from the same state in every arm, and the
**module check** recomputes a module's call in float64 to say which of its results is wrong in A and not in REF.
Its output is the reproducer: the module, one call's inputs and output gradient, replayed without the model.

## Run

```bash
CMD='<the model for FROM+STEPS+2 steps, one fixed seed>' TELEMETRY=1 LOCKSTEP=1 [LOCKSTEP_FROM=1 LOCKSTEP_STEPS=3] \
  MODCHECK='<regex on module names>' [MODCHECK_MAX=2] ARMS='A A2 REF' \
  ND_ENV=<ENV> scripts/nd submit --name lockstep --gpus 8 --exclusive --step step4 -- diff_wave.sh
nd wait lockstep --max 240     # TELEMETRY_RESULT=..., MODCHECK_RESULT=... before the last line
```

* **The window** (`LOCKSTEP_FROM`, default 1): REF saves, after each optimizer step, the state the next step starts
  from -- parameters, optimizer state, random-number state -- and A, A2 load it (`scripts/diff_tap/nd_lockstep.py`).
  ~3 x the parameters' bytes per step on disk (fp32 Adam: 6 GB for a 0.5B model), removed at the end. A fault that
  needs state built up (fp8 amax history, optimizer moments) shows only in a window where that state exists:
  `LOCKSTEP_FROM=<the step Locate named>`.
* **`MODCHECK`**: the module(s) *Locate* named -- `FIRST top=model.layers.12.self_attn.o_proj.weight` ->
  `'layers.12.self_attn.o_proj$'`; `CLASS group=model.layers.#.<sub>.<proj>.weight` -> `'<sub>.<proj>$'` (the first
  `MODCHECK_MAX` matches, by name). The phase picks what to look at: `bwd` -> the `grad.*` / `grad_in*` results,
  `fwd` -> `out`. A whole block (`'layers.12$'`) works too, at more float64 cost.
* **`OPTCHECK=1`**: the optimizer check -- each parameter's update against the same optimizer class run in float64
  as a for-loop from the same state (`module=optim:<param> result=update` in `modcheck.txt`): a wrong foreach /
  fused optimizer. Turn it on when *Locate* says `phase=optim`, or the `optimizer` switch is the seeds wave's; each
  arm keeps its own optimizer settings when it loads REF's state.
* **`COLLCHECK=1`** (several ranks): every all-reduce / reduce-scatter / all-gather in the window (FSDP2's included,
  DDP's buckets through a comm hook) is checked from the ranks' random-sign projections -- linear, so a correct
  SUM's output projection is the sum of the inputs' (`scripts/collcheck_compare.py`, per arm:
  `COLLCHECK_RESULT=WRONG step=<t> seq=<s> op=<op> ranks=<r> rel=<..>` / `OK calls=<n>`). A WRONG on A and OK on REF
  = the collective path A takes (protocol, algorithm, the transport) -> `step7-case-collective.md`.
  `NONFINITE ... ranks=<r> origin=output`: finite inputs, a NaN / Inf output -- the collective made it (same next
  step); `origin=input`: it came in on `<r>`, made before the call on those ranks -- not the collective. Calls are
  numbered per process group (tensor-, pipeline- and data-parallel groups each count their own); calls queued in
  torch's coalescing manager (Megatron's gradient sync) cannot be read before they run and are recorded `skipped`
  -- a Megatron run's `OK` covers its other collectives only. R3
  (`collective_r3.py`) records one call in full for the replay.
* Several ranks: each rank saves and loads its own state (`state_<t>.r<k>.pt`: local shards, the optimizer's
  per-parameter state), REF runs first; the module check compares outputs and input gradients only for sharded
  modules (a shard's gradient is reduced over ranks, not one call's); files per rank (`modcheck.r<k>.jsonl`).
* Telemetry in lockstep is judged on the window only, with lockstep floors (`telemetry_compare.py --lockstep`:
  one step's numerics -- ~10 x tighter than free-running).

## Read

`<dir>/modcheck.txt` (`scripts/modcheck_compare.py`), one line per module and result:

| `MODCHECK_RESULT` | meaning | next |
|---|---|---|
| `WRONG module=<m> result=<r> rel=<e> ratio=<x> consistency=<c>` | from the same state, A's `<r>` (out, grad_in0 = the gradient it passes down, grad.weight / grad.bias) is `<x>` times further from float64 than REF's. `consistency` ~1: the error repeats every step (a kernel wrong the same way -- the stuff of a slow convergence gap); ~0: noisier, not biased | the reproducer, below; then step 6 |
| `WRONG module=<m> result=<r> step=<t> rel=<e> x<s> intermittent=<k>/<n>` | no result is off on its median, but at `<k>` of the window's `<n>` steps this one is `<s>` x its own median (`MODCHECK_SPIKE` lines): one call wrong, the others right -- a race or a contention-dependent kernel (clean modules stay within 1.2x of their median). The capsule of that call reproduces it only under contention | the reproducer with contention (below); a window of 10+ steps (`LOCKSTEP_STEPS`) gives a rare fault a chance to fire |
| `NONFINITE module=<m> result=<r> step=<t> origin=<o> nonfinite=<k> [wrong=<m>:<r>]` | `<r>` is NaN / Inf in A and finite in REF, first at `<m>` (before any `WRONG`, which is often its victim). `origin=here`: the float64 recompute of the same call is finite -- `<m>`'s kernel made it; `math`: float64 is non-finite too, from finite inputs -- the formula (0/0, an overflow); `input`: it came in, from a module that was not checked | `here`: the reproducer, below (its capsule is the window's first step: a NaN at a later step may need more `--iters` or the contention); `math`: `step7-case-model.md`; `input`: `MODCHECK` on the module *Locate*'s `NONFINITE` line names, or the one before `<m>`. A NaN on most runs: the NaN ladder (`step4-run.md`) captures it directly |
| `CLEAN results=<n>` | the checked modules (and, with `OPTCHECK=1`, the optimizer) compute alike in A and REF | not a kernel in what was checked: `step7-case-convergence.md` routes it (a formula, a schedule / config -- `TELEMETRY_HPARAM` --, the loop, the data) |
| `NO_OVERLAP` | the arms checked different modules | the same `MODCHECK` on every arm (diff_wave does it) |

`nonfinite_both=<n>` on any line: results non-finite in both arms at the same step (an fp16 loss-scale step that is
skipped) -- no difference between them, left out of the judgement.

`MODCHECK_NOTE ref_precision=higher`: REF runs in a higher precision than A (the `fp32` switch as REF): its float64
distance is no yardstick for A's bf16, so A's results are judged against their own median instead -- a module
wrong on every call still stands out from the others, a rare one by its spike. Better: keep REF in A's dtype for
lockstep (`REF_PLAIN=1`, or the catalogue without `fp32`) -- the seeds wave needs the precision switch, lockstep
does not.

**TransformerEngine modules** refuse float64: they are recomputed in float32 (`ref` on each record), with TE's
fp8 / fp4 recipe of the call recorded for the replay. **In fp8 / fp4 the ratio is the evidence, not the
consistency**: a correct quantizer rounds the same way every step, so REF's errors repeat too (2026-12-16, native
MXFP4: consistency 0.63-0.71 with ratio 1; the Triton cast-transpose: ratio 32, consistency 0.95). And in such a
run *Locate* often says `GLOBAL fwd`: two quantizers that are both correct already round differently everywhere --
the module check is what separates a wrong kernel from a different rounding.

What it can and cannot see: the float64 recompute runs the **same code** at high precision, so it finds a kernel
or precision fault (a wrong GEMM, a lossy cast, a fused op's error) -- not a wrong formula, which float64
reproduces (that one shows as A and REF agreeing with float64 while the curves differ: a model / config bug,
`step7-case-model.md`). A module called more than once per step (gradient accumulation, a shared module) has its
parameter gradients summed over calls: those are not compared (`calls` > 1 in `modcheck.jsonl`).

## The reproducer

Each arm leaves `<arm>/modcheck_<module>.pt`: the module (its class must import -- the model's image), one call's
inputs, the gradient its output received, the autocast state and the float64 results. Replay it without the model,
in A's configuration and in the configuration the seeds wave's switch names:

```bash
R='python3 $ND_REPO/scripts/modcheck_replay.py $ND_ART/diff/<job>/A/modcheck_<module>.pt'
nd submit --name rp-a --gpus 1 -- exec.sh -- "$R"                                     # A's configuration
nd submit --name rp-s --gpus 1 -- exec.sh -- "TORCH_BLAS_PREFER_HIPBLASLT=0 $R"       # the switch flipped
nd wait rp-a rp-s --max 240
# MODCHECK_REPLAY_RESULT=<WRONG|CLEAN|ERROR> bad=<k>/<N> worst=<rel> result=<r> ...  -- WRONG in one, CLEAN in the other
```

Every iteration is judged against float64 (`--iters N`, default 10): `bad=<k>/<N>` counts the wrong ones.
**A fault that fires in some calls only** (`INTERMITTENT`, `intermittent=<k>/<n>`, `CONVERGE_NONDETERMINISTIC`):
a lone replay never shows it -- the GPU is idle, nothing races. Replay it beside GPU work:
`--contend side-stream` (a thread loading the GPU on its own stream, as a data loader does) or `--contend process`
(a second process on the same GPU; `--contend-with '<cmd>'` for your own load), `--iters 100`. WRONG `bad>0`
contended, CLEAN solo and CLEAN contended with the switch (or in the good image): a race in A's kernel, needing
concurrency (2026-12-17: solo 0/100 bit-identical, side-stream 5-9/100 wrong, the switch 0/100). The switch's
environment is applied by the replay itself (`ND_DIFF_AUTOCAST=0`, `ND_DIFF_TF32=0`, ...; one it cannot apply says
`MODCHECK_REPLAY_SWITCH=NOT_APPLICABLE`). Then which kernel: `torch.profiler` around the replay in both images /
configurations names the GEMM kernels (`step7-case-gemm.md`), and the library's own switches for that kernel family
are the per-factor experiments. A GEMM module (a Linear) WRONG contended: `scripts/gemm_solution_sweep.py <capsule>
--contend <the same>` -- one whole-node job pins every key's candidate solutions in turn and names the WRONG set,
what it shares, and a checked pin file (`step7-case-gemm.md` *Solution sweep*).

Ledger both lines. Then **step 6** packages and verifies it in one job -- never by hand (2026-12-16: a hand-built
package took 12 min and six retries -- user name, aiter's cache dir, a /tmp docker cannot see):

```bash
$LG start 'step6[G1]'          # the packaging job is step 6's: open its visit first
CAPSULE=diff/<job>/A/modcheck_<module>.pt SWITCH_ENV='<the switch, e.g. TORCH_BLAS_PREFER_HIPBLASLT=0>' \
  [CONTEND=side-stream [ITERS=200]] nd submit --name modpkg --gpus 1 --step 'step6[G1]' --wait 240 -- modcheck_package.sh
# MODCHECK_PACKAGE_RESULT=<WRONG|CLEAN|ERROR> validate=<PASS|FAIL|-> tarball=<ART>/repro-mod-<module>.tar.gz
```

The package: the capsule, `scripts/modcheck_replay.py`, the runtime layer with the profile's image and knobs baked
in (as the capsule packages: `scripts/env/package_lib.sh`; an `EXTRA_ENV` path in the artifact dir -- aiter's JIT
cache -- is shipped and pointed at), `run.sh`, `validate.sh` (WRONG as is, CLEAN with `SWITCH_ENV`; with `CONTEND`
both contended, over `ITERS` iterations: `bad=` counts) and a
README; verified from the extracted tarball in an empty environment; the ledger gets step 6's `TARBALL` line.
`WRONG` + `validate=PASS` is a finished reproducer: step 6's other checks (`step6-finish.md`) apply to it as to a
capsule package. **Step 7**: the module names the kernel family -- a Linear's `grad.weight` is
its weight-gradient GEMM (`out = grad_out^T @ input`, shapes from the capsule) -> `step7-case-gemm.md`; attention ->
the attention backend's kernel; a norm -> its fused kernel (`step5-kinds.md` twins). **Step 8**: the fix is
validated twice -- the replay `CLEAN`, and a seeds wave of A with the fix `SAME` against REF
(`step2-converge.md`).

## Validated (2026-12-16, MI350X)

**A real bug** (ROCm/TransformerEngine#665, open; an MXFP4 training example, not shipped): the seeds wave
`DIVERGE switch=te_triton`; *Locate* `GLOBAL step=0 phase=fwd`; lockstep `MODCHECK_RESULT=WRONG layers.3.proj
grad.weight ratio 32.5` (out 10x); the reproducer replays `WRONG` (rel 1.56) with the Triton cast-transpose and
`CLEAN` (rel 0.158, plain fp4 error) without it.

**A planted bias** (Qwen2.5-0.5B fine-tune, `tests/converge`): a GEMM bias planted on one shape, below the
capture's per-call floor -- the seeds wave `NOISE_TOO_HIGH` at 600 steps; *Locate* and lockstep `CLASS` on the
affected weights, `phase=bwd`; `MODCHECK_RESULT=WRONG` on that module's `grad.weight` (ratio 60, consistency 0.999);
the replay `WRONG` with hipBLASLt, `CLEAN` with rocBLAS. The clean lockstep pair: `CLEAN`, `NONE_ABOVE`. Cost: a
6-step lockstep wave ~2 min with the model load.
