---
name: mad-debug-numeric
description: Finds why a PyTorch model on an AMD Instinct GPU (MI300X or newer) produces NaN, Inf, a loss or gradient blow-up, wrong finite values, or a training run that converges worse than a reference (another GPU, an older image). It captures the first operation that went bad from the live model, replays it without the model as a small reproducer, then finds the root cause and tests a fix. Also called Numeric Doctor (mad-numeric-doctor). Use for "my training run NaNs", "debug this NaN", "the loss explodes", "the model outputs garbage / wrong values", "is this a kernel or library bug", "root cause the NaN", "my loss curve is higher than on H100", "it does not converge after the ROCm upgrade", "debug <script or example> with numeric doctor". Not for JAX or TensorFlow models (refused with a warning), non-AMD GPUs, throughput tuning (use mad-tune), or hyperparameter tuning of a model that converges the same everywhere.
allowed-tools: Read Grep Glob Agent Edit(**/artifacts/**) Write(**/artifacts/**) Bash
---

# Debug a numeric failure

A NaN, an Inf, a magnitude spike or a wrong finite value: "NaN" below means all of them unless a step says otherwise (magnitude / wrong-value signal: `step4-explode.md`). A ladder (*The ladder* below), each rung able to end the search; step 6 finishes the reproducer -- the failure is **not** fixed yet -- then steps 7-8 (on by default, budgeted, most expensive) root-cause and fix it. Every investigation closes with step 9.

**Few words, one question.** By default the only question is step 1's question 1 (`<RUN_SCRIPT>`); every other choice takes its default (`step1-ask.md`). **First output of every investigation, right after step 0:** one line saying what the skill will do, then question 1 -- no scope notice, no overview table:

```markdown
I'll first generate a standalone mini-reproducer for the numeric failure, then
root-cause and fix it, using defaults throughout (say *show the steps* or *ask me the
options* at any time). How do I run the model?
```

**This holds whenever the skill is loaded or invoked**, even with no failure or run script given (e.g. "load the skill", `/mad-debug-numeric` alone): run step 0 silently and **end that turn with those lines, with no tool call after them** (text before a tool call can collapse under its output). Once per investigation (not after a compaction or resume). Delegated / non-interactive (step-1 answers given up front): take them and go on without ending the turn.

**Scope notice and overview table: only on request** -- the user asks for the steps, the scope, what the skill does or supports ("show the steps", "what will you do?"): read `reference/overview.md` and print its block verbatim, notice first. A gate warning (`step0-gates.md`) is not this block: it prints whenever its gate fires.

**GPUs.** MI300X/MI325X (gfx942), MI350X/MI355X (gfx950), MI455X (gfx1250), treated alike (arch from the device, or the kernel's path / `_ISA` tag). Measured numbers here are gfx950 (MI355X: 288 GiB, 256 CUs, 8 XCDs) unless stated; on MI300X (192 GB, 304 CUs, 8 XCDs) re-derive memory caps, tile/CU arithmetic and timings on the device.

**This file is the map. On entering a step, read its file** (`reference/`); a *conditional* file only when its trigger fires; never a skipped step's file.

| step | read | conditional: only when |
|---|---|---|
| 0 | -- (the step-0 command reads `step1-ask.md`; `env.md` follows in step 1) | `step0-gates.md`: a gate did not pass (`SKIP`/`ASK`/`UNTESTED`) |
| 1 | `step1-ask.md`, then `env.md` | `step1-askme.md`: the user asks to choose the options. `step1-converge.md`: a convergence gap -- no NaN or spike, the run converges worse than a reference. `step1-priors.md`: an earlier investigation of the same script, or `<PRIORS>` = none. `step1-serve.md`: preflight prints `VLLM` / `SGLANG` lines. `step1-contention.md`: the launcher is not the simple `gpu=trial%N` concurrent loop. `env-runtime.md` (any step): an image to pull/build/load, `RUNTIME=apptainer`, or an environmental failure |
| 2 | folded into step 4 (`<NODES>` = 1, the default): `step2-folded.md`; a step-2 wave of its own: `step2-rate.md` | `step2-rate.md` *The model does not run*: all controls `ERROR` / `DIED`. `step2-diff.md`: no `<NAN_SIGNAL>` at all (the user suspects silently wrong outputs), or the user asks to compare configurations. `step2-converge.md`: a convergence gap (from `step1-converge.md`), or a diff wave's `trend=` hint -- its *Locate* names the first tensor and phase that differ |
| first model wave (2, 3, 4) | `waves.md` | |
| 3 | `step3-raise.md` | |
| 4 | `step4-run.md` | `step4-compiled.md`: a vLLM / SGLang run, the preflight's `VLLM` line says torch.compile + HIP graphs, or `LAZY` shows `torch.compile` over most of the step. `step4-trigger.md`: step 1 ledgered a load note. `step4-capture.md`: no capture launcher for this run script yet (`ls` its dir for a `capture.spec` first -- one there is the validated setup, `step4-run.md`), or its source/arming/filter/cap changed. `step4-capture-memory.md`: untested setup, an OOM, snapshot-skip lines to judge. `step4-capture-speed.md`: setup dominates time to capsule. `step4-distributed.md`: ONE job over several ranks (torchrun, FSDP/TP/EP/PP, any node count). `step4-explode.md`: a magnitude signal (grad norm / loss spike), a wrong finite value (no NaN), or finite spikes before a rare NaN. `step4-lockstep.md`: a convergence gap whose *Locate* named a tensor or class, or a seeds wave `NOISE_TOO_HIGH` on a real gap |
| 5 | `step5-read.md` | `step5-empty.md`: `CAPTURE_TO_REPRO_RESULT=NO_CAPSULE`, `NO_REPLAYABLE_GROUP`, or `KERNEL_CAPSULE=`. `step5-kinds.md`: the `[C1]` walk ends at a wrong-value, twin, rerun, `triton.` or `inductor.` op. `step5-collective.md`: G1 is `COLLECTIVE`. `step5-run.md`: running 5a/5b yourself (a failed capture-to-reproducer job, or groups beyond `next_groups.sh`). `step5-replay-env.md`: an `env:` banner not `matches capture`. `step5-replay-guardrail.md`: walk non-finite with no `DIVERGED`, or reproduces at concurrency 1. `contention-replay.md`: a single-process replay outside 5b. `step5-pressure.md`: 5b `NOT_SET_UP`, or `NOT_REPRODUCED` while the model reproduces, or a step-1 `TRIGGER` hint. `step4-distributed.md` (*Reading*, *Replay ladder*): world size > 1 |
| 5N | `step5n-native.md` | only from its exits: no capsule (4), G1 (the largest group) did not reproduce (5), or a setup the capture cannot reach (1/4: `CAPTURE_UNREACHABLE`). `step5n-compiled.md`: N1 finds the NaN may be born in torch.compile'd code (capsule `PROPAGATED` at the first eager op after a compiled module, or no capsule with most of the step compiled) |
| 6 | `step6-finish.md` | `step6-native.md`: the 5N path (a 5N hit, or `KERNEL_CAPSULE=`) |
| 7 | `step7-rootcause.md` | `step7-recipe-sweep.md`: the reproducer's NaN is non-deterministic (recipe track (b)). One `step7-case-*.md` per case, named in step7-rootcause.md with its condition: `nondet` / `deterministic` (`<NAN_KIND>`), `gemm` (a GEMM op wrong on every run), `uninit` (5N poison hit), `compiled` (a Triton / Inductor `tl.*` fault), `model` (`<NAN_ORIGIN>` = model), `collective` (a COLLECTIVE reproducer), `convergence` (a convergence gap: routes the seeds wave / Locate / lockstep evidence) |
| 8 | `step8-fix.md` | entered only with a valid `<ROOT_CAUSE>` from step 7. `step8-binary.md`: a patched code object (CLEAN mutation row, hipBLASLt overlay, aiter / CK `.co`). `step8-compiled.md`: a torch.compile model or an Inductor override. `step8-multirank.md`: a COLLECTIVE reproducer, a multi-rank model, or `<CAPTURE_NODES>` > 1 |
| 9 | `step9-report.md` | `step9-report-sweep.md`: step 7's recipe track ran |


## Rules and placeholders

The ladder's rules at every step (cited as *rule N*) and its placeholders are in `reference/rules.md`: read it
whole in step 0's turn, with `step1-ask.md`. A convergence gap does not need it.

## The ladder (the step files hold the rules)

**A convergence gap** (no NaN or spike; the run converges worse than a reference) on one node: not this ladder. Run
only step 0's first loop (`<REPO_ROOT>`; no GPU / PyTorch gate), then `cat <SKILL_DIR>/reference/toolbox.md` --
the contract, the tools and the observed facts that make each one decisive, no fixed procedure -- and work from it
alone. `<ARTIFACT_DIR>` = `<REPO_ROOT>/artifacts/<RUN_TAG>`. Read `converge-quick.md`, `kernel-lane.md` or a step
file only for the part toolbox.md points you to. The ladder's step bookkeeping does not apply there: no step
start / done ledger lines and no per-step verdicts -- one ledger line per decision, as toolbox.md says.

**A NaN / Inf in an unattended or delegated run whose request names `<RUN_SCRIPT>`** (one process per GPU): read
`reference/repro-command.md` first, before `rules.md` and step 0. One command does steps 0-6 and prints what step 7
needs; it answers `ROUTE=LADDER <why>` when the case is not its own, and then you start here at step 0. Any other case
(an interactive session, a wrong finite value, a spike, several ranks) starts at step 0.

**0. Resolve `<REPO_ROOT>` and run the gates -- ONE call, silently.** With `<SKILL_DIR>` = this file's directory, and `<RUN_SCRIPT>` if the request names it:

```bash
S=<SKILL_DIR>; R=; G=$(git rev-parse --show-toplevel 2>/dev/null)
for d in "$NUMERIC_DOCTOR_ROOT" "$S/../.." "$PWD" "$PWD/tools/numeric-doctor" "$G" "$G/tools/numeric-doctor"; do
  [ -n "$d" ] && [ -f "$d/scripts/replay_nan_op.py" ] && { R=$(cd -P "$d" && pwd -P); break; }
done
echo "SKILL_DIR=$(cd -P "$S" && pwd -P) REPO_ROOT=${R:-NONE} SKILL_COMMIT=$(git -C "$S" rev-parse --short HEAD 2>/dev/null || echo none)"
for t in nd compare_nan_capsules.py op_nan_capture.py kernel_mutations.py kernel_patch.py replay_nan_op.py; do
  [ -e "$R/scripts/$t" ] || echo "MISSING scripts/$t"; done
python3 "$R/scripts/gpu_check.py"                    # GPU gate: no torch needed
python3 "$R/scripts/framework_check.py" <RUN_SCRIPT>  # PyTorch gate: only if <RUN_SCRIPT> is known
```

In the same turn, read `<SKILL_DIR>/reference/rules.md` and `<SKILL_DIR>/reference/step1-ask.md` whole, one call each (together they pass one call's output limit); env.md gets its own call, in step 1.
(A convergence gap does not come here: *The ladder*'s first paragraph.)

`REPO_ROOT` is the first match, verbatim. **`NONE` or a `MISSING` line: stop and ask**
-- never guess. `NONE` usually means this skill was installed on its own (the tools are
not in the skill folder) and the session is not in a ROCm/MAD checkout: ask for the path
of a checkout, or offer `git clone https://github.com/ROCm/MAD.git`; the root is its
`tools/numeric-doctor`, which the user can also give as `NUMERIC_DOCTOR_ROOT`. No artifact dir or ledger yet: `<RUN_TAG>` names the model, so step 1
creates both once `<RUN_SCRIPT>` is known. The gates, each on its last line:

* **PyTorch gate** (`FRAMEWORK=<f> VERDICT=<v>`; static, login node) -- the first thing done with `<RUN_SCRIPT>`, before anything is created: here if the request names it, else right after step 1's question 1. Every rung hooks PyTorch's dispatcher, so a non-PyTorch model gets nothing. `RUN` (`pytorch`): continue; step 1 ledgers the line.
* **GPU gate** (`GPU=<name> ARCH=<arch> VERDICT=<v>`): `SUPPORTED` (gfx942, gfx950, gfx1250, newer Instinct MI<n>, n >= 300): nothing to say; step 1 ledgers the line. `NO_GPU` (exit 5, a login node): step 1's `<ENV>` check decides, on the model's GPUs, before any wave.
* **Anything else** -- `SKIP`, `ASK`, `UNTESTED` (here or in step 1's `<ENV>` check): read `step0-gates.md` before printing anything; it holds the warning to print and what to do.

1. **Ask** only for the run script (PyTorch gate after it); everything else takes its default unless the user asks to choose.
2. **Run and measure** (default on): the model must run by itself, else stop and tell the user. `<NODES>` = 1: folded into step 4's job (its control arm is the rate, `step2-folded.md`) -- ledger `$LG skip step2 "folded into step 4 ..."`, **no `start`** (a folded step has no visit); a separate wave only on request or for step 3. Skipped = *unmeasured*, never a prior run's rate. No signal at all (silently wrong outputs): differential mode first (`step2-diff.md`) -- its check mode is then `<NAN_SIGNAL>`. A convergence gap: step 1 reads the run's own code first (`source_suspects.py`, `step1-converge.md`); the seeds wave (`step2-converge.md`) proves the gap and names the switch -- or the source suspect, which ends the search: `converge_finish.py` does steps 3-9 in one call (`step2-converge.md` *The short finish*).
3. **Raise** (default off; only on request): skip if high; else oversubscribe.
4. **Capture** with a control arm, as the capture-to-reproducer job (capture -> 5a -> 5b(G1) -> package); `<NODES>` > 1: the node-count ladder first.
5. **Read** the grouping and each 5b verdict (`<GROUPS_TO_REPLAY>`); clean while the model is not: `step5-pressure.md`.
5N. **Native fallback** (automatic): no capsule, G1 clean, or the capture cannot reach the model (`CAPTURE_UNREACHABLE`: skips 4-5) -> a standalone script; a hit goes to 6.
6. **Finish the reproducer** (tarball + README). Not root-caused or fixed yet. Announce the hand-over to root-causing and fixing.
7. **Root-causing** (default on, `<RC_BUDGET>` defaulted; a system bug and a model bug alike): track (a) always, (b) a recipe for `<NAN_KIND>` (system bugs).
8. **Fixing** (default on, `<FIX_BUDGET>` defaulted, needs `<ROOT_CAUSE>`): look for all three kinds -- the real fix (kernel / library / model / config), a targeted workaround (only the affected calls), a broad one -- and ship every one that exists, labelled, recommended first.
9. **Close**: restore the source, hand over `<ARTIFACT_DIR>`, `$LG table`, report (reproducer, `<ROOT_CAUSE>`, `<FIX>`).
