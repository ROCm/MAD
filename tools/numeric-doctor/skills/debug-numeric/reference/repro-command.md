# The reproducer in one command (steps 0-6 of the ladder, for a simple NaN / Inf)

`scripts/nd_repro.py` does steps 0-6 itself: gates, profile, image, wired copy, capture spec, the capture-to-reproducer
job, the check on two other nodes, the ledger. It decides from the run script whether the case is its own; if not it prints
`ROUTE=LADDER <why>` with nothing started: go to SKILL.md step 0 and work the ladder from there. Don't work around the
reason. **While it runs the case, read none of `rules.md`, `step0-*` ... `step6-*`, `env.md`, `waves.md`**: this page and
its digest replace them. Steps 7-9 keep their files and their full rules.

## Start

Read the run script and the model source, whole, and nothing else. Then, in one call (Bash timeout 300000 ms):

```bash
cd <REPO_ROOT>; A=artifacts/<RUN_TAG>        # a fresh directory
python3 scripts/nd_repro.py start $A --run-script <run.sh> --source <model.py> --signal '<NAN_SIGNAL>' --site <profile> \
  --procs-per-gpu <processes the run script puts on one GPU> --data <public|private>
```

* `--data public`: random, synthetic or public inputs (the capsule keeps the operands' values); else `private`.
* A `capture.spec` beside the run script is used as it is. Without one add `--cmd`: the model command the run script gives
  its container, one line, single-quoted, the script as `$ND_REPO/<path from REPO_ROOT>`, `{seed}` where a trial's seed
  goes; `--trial-env 'K=V'` for a variable that differs per trial (`{gpu}`). It makes 6 capture + 2 control trials.
* Check the printed `image=` and `env=` against the run script: a variable it sets for the container that is missing there is
  `--env 'K=V'`, another image `--image`. Wrong after the start: `nd stop`, a fresh directory, `start` again.
* `python3 scripts/nd_repro.py wait $A` (timeout 300000 ms), again while it ends `ND_REPRO=RUNNING` (typical: 3-10 min,
  more with an image build). Nothing else is needed meanwhile: a launch that a node kills is resubmitted without it.
* `ND_REPRO=LADDER <result>`: the job gave no reproducer. Read `rules.md` and the files the line names; steps 1-4 are done.

## Confirm the verdict (the digest proposes, you decide)

| the walk (`REPLAY WITHOUT THE MODEL`) shows | verdict |
|---|---|
| the terminal op non-finite, `terminal fp64 ref on replay operands: finite` | `KERNEL_BUG`: the op's *call* is wrong -- the kernel, or the caller that passed it wrong arguments; step 7 says which |
| the terminal op non-finite, `terminal fp64 ref` / `fp64` line `NON-FINITE` | `FP32_OVERFLOW?`: `exceeds <dtype> max` = overflow, `true result non-finite` = undefined arithmetic (0/0, 0*inf). Not a kernel bug |
| no reference (`unavailable`, `-`), or an ancestor `DIVERGED` | `KERNEL_BUG_UNVERIFIED`: `step5-replay-guardrail.md` before you trust the named op |
| `inputs_finite=False` (an operand the op only reads) | `PROPAGATED`: the fault is upstream -- `rules.md`, `step5n-native.md` |

An `env:` line other than `matches capture` whose difference is not just a path under `out/` or `tunableop/`:
`step5-replay-env.md`. Then `python3 scripts/nd_repro.py finish $A [--note '<what only you know>']` (`--verdict V --note
'<why>'` when the walk says another). It waits for the two other nodes; exit 3 = still running: start step 7, `finish` again
later, before step 8. A `finish` that ends `ND_REPRO=DONE` is step 6 closed and the hand-over ledgered.

## Rules that steps 7-9 cite

* **Every GPU command goes through `nd`** with `ND_ENV=$A/env.sh`: `nd submit --name N --gpus K --step 'step7[G1]' --wait 200
  -- exec.sh -- '<command>'`, then `nd wait N --max 240` in the foreground, repeated. No `sleep`, no `squeue` loop, no
  background wait. Paths inside a command: `$ND_REPO`, `$ND_ART`, single-quoted. `scripts/nd` with no argument lists the rest.
* **Every file you write goes under `$A`.** The model source and the run script are never edited.
* **Ledger** (`python3 scripts/ledger.py $A/ledger.md start|note|end 'step7[G1]' ...`): each number or verdict when it lands,
  one line; re-read it for every number in the report. `skip <step> "<why>"` for a step not run.
* **Rates belong to their environment** (image, node, processes per GPU). A clean run of a non-deterministic reproducer
  alone on a GPU means nothing.
* **Calls x context is the cost**: batch independent commands, read each file once and whole, never `cat` a model log, a
  disassembly or a capsule (`grep -m`, `capsule_info.py`, `kernel_patch.py`'s own output).
* A second, independent NaN met on the way: record it with a reproducer, don't root-cause it (`step8-fix.md` *A second fault*).
* Budgets, unattended: step 7 1 h for a deterministic reproducer, 4 h otherwise; step 8 1 h (4 h for a kernel patch).
