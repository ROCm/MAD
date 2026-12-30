# numeric-doctor as a toolbox: debug with your own judgment, reach for a tool when it is decisive

No fixed procedure. Work as an experienced engineer would: read the request, the reference, the run script and
the code; form hypotheses from what is unusual or what differs between the bad run (A) and the reference (REF);
test them directly -- short scripts you write, run in both configurations, in your first GPU job together with a
reproduction of the gap; read public library source (a version diff when REF is another version); validate once.
The tools below answer questions that are slow or impossible to answer by hand. Use one when its trigger is an
observed fact in front of you -- not by default, not "to be thorough". A tool that does not fit says so in under
two minutes: take the answer and move on.

## The contract (fixed: what must be true at the end)

1. **Reproducer**: the smallest standalone script that fails without the full model, with its failure rate
   (k/N) in A and in REF (or with the fix).
2. **Root cause**: which component / kernel / code computes wrong, under which conditions, and the evidence (a
   comparison against a reference: float64, chunked, another version -- never "it changed so it must be it").
   **Depth**: when the cause is inside a library or compiled kernel, name the instruction, code-generation or source
   difference behind it if a tool (kernel diff, patch sweep, a source diff) or the known-issue search below reaches
   it within the budget; otherwise state the kernel and its conditions, and what is still open.
3. **Known issues -- once, as soon as a library / compiler / kernel component is implicated** (when the web is available): one round of 2-3 web
   calls (`scripts/known_fixes.py <component> --since <the image's version> --words <op, kernel type>` first: what upstream fixed since) on that component's tracker and source for the symptom (`<library> <arch> <op or kernel> wrong <condition>`;
   the issue tracker, then the source at the versions in play). A hit is a hypothesis: confirm it on your reproducer
   (the workaround or variable it names is a fix candidate and, for a compiled kernel, the fixing variant for the
   kernel diff), never take it on trust. Ledger the calls and what they gave.
4. **Fix or workaround, validated as an A/B with counts**: the reproducer stock vs fixed, AND the model trained
   with the fix against REF (the gap closes).
5. **Report + card**: `<ARTIFACT_DIR>/report.md`, `result.json` (`python3 scripts/result_card.py check
   <ARTIFACT_DIR>` = `RESULT_CARD_CHECK=OK`; spellings in `step9-report.md` *Result card* -- read only that table).
   The finishers below write both.

Evidence rules: a gap or a fix is real only by a comparison that settles it -- one A/B when the effect is far
beyond run-to-run noise, seeds (the seeds wave) when it is not. If the fault may be random (results differ with
the same seed), check same-seed determinism before trusting any single run. Stay within the compute budget.
Ledger decisions in one line each: `python3 scripts/ledger.py <ARTIFACT_DIR>/ledger.md note <step> "<what it
means>"` (a `--step` job ledgers its own result line) -- only decisions: no step start / done lines, no per-step
verdicts, no restating what a job's result line already says. Edit a file only to make a test or a fix.

## Running things (always available)

* Profile, once: `scripts/nd profile <site> --art <ARTIFACT_DIR> IMAGE=<image@digest> [EXTRA_ENV="K=V .."]`
  (a run script that starts its own container: its image to `IMAGE`, its `-e K=V` to `EXTRA_ENV`; the command
  inside the container with `$ND_REPO` / `$ND_ART` paths). A second image (REF): another `--art <dir>/good`.
* Many experiments (more than a couple): a **warm session** -- one node held for the investigation, each
  experiment then starts in about a second instead of paying a job, a node start and maybe an image pull:
  `ND_ENV=<ARTIFACT_DIR>/env.sh scripts/nd session start --images <ARTIFACT_DIR>/good/env.sh` (prints
  `ND_SESSION=<id> NODE=<host> IMAGES=ready`), then `scripts/nd x [--gpus 0] [--env-file <REF env.sh>] -- '<cmd>'`
  (output, then `ND_X rc=..`). Several hypotheses at once: `scripts/nd x --fan '<cmd1>' '<cmd2>' ...
  [--env-file <REF env.sh>] '<cmd3>' ...` -- each on its own GPU, the rest queued, one `ND_X cmd=<i> rc=..` line
  and the last lines per command. It holds a whole node even while idle: `scripts/nd session stop` at the end
  (it also ends by itself at `--time`, default 3 h). Details: `env.md` *Warm session*.
* A job: `ND_ENV=<ARTIFACT_DIR>/env.sh scripts/nd submit --name <n> --gpus 8 [--exclusive] [--step <s>] --wait 240
  -- exec.sh -- '<cmd>'`, then `scripts/nd wait <n> --max 240` until DONE (one foreground wait per call). Your own
  test scripts go under `<ARTIFACT_DIR>/` and run as `python3 $ND_ART/<path>` inside the job.

## Tools and their triggers

| trigger (an observed fact) | tool | what it answers | cost |
|---|---|---|---|
| the gap is small or noisy -- one A/B cannot settle it; or you need curves of several candidate fixes at once | **seeds wave** (`diff_wave.sh` `SEEDS=3`) | is the gap real; which arm (a flag, a variable, a patched copy) closes it; same-seed determinism of A and REF | 3-15 min |
| you suspect a module's kernel computes wrong but cannot isolate it by hand quickly (many modules, compiled code, a class defined in the script) | **module probe** (`diff_wave.sh` `PROBE=<regex>` [`PROBE_OPS=..`] [`PROBE_ENV=..`]) | each captured module replayed against float64, alone / contended / per variant / dynamic-shape compile: `MODULE_PROBE_RESULT=WRONG module=.. gated=.. fixed_by=..`; GEMMs outside modules too (`OP_PROBE`) | 1-3 min |
| results differ run to run with the same seed, or only under concurrent GPU work | **contended replay** (`modcheck_replay.py <capsule> --contend side-stream --iters 200`) | wrong only beside other GPU work (`bad=k/N`), alone clean: a race | 1 min |
| a GEMM in a closed library (hipBLASLt / rocBLAS) is implicated | **solution sweep** (`kernel_deepen.sh`, or `gemm_solution_sweep.py <capsule>`) | which solutions are wrong, what they share, a clean pin file (a shippable workaround) | 10-20 min |
| the wrong solution / kernel is known and the question is *which instruction* (a race: a missing wait / barrier) | **patch sweep** (inside `kernel_deepen.sh`; growth mutators incl. `back_jump`) | the one site whose wait / barrier makes the kernel CLEAN -- the exact cause | +5-10 min |
| a compiled / Triton kernel is wrong and a configuration (a variable, a kernel option) makes it right | **kernel diff** (`kernel_diff.py <capsule> --a '' --b '<fixing env>' [--dynamic]`) | the instruction class only the bad build emits (`lead=`; `spread>0.2` = weak lead) | 1 min |
| a line of the run's own code may be the cause | **source scan** (`source_suspects.py <run script>`) | the lines that change numbers outside libraries, with their guards | seconds |
| a setting or line of the run's own code is the suspect and a script argument / variable switches it | **the short finish**: one seeds wave with that arm (`ARGS_ARMS` / `ENV_ARMS`), then `converge_finish.py` (*Finishing*) | the gap closes with the switch; report, card and fix in one call | 5-15 min |
| no hypothesis survives your direct tests | **the survey**: wide probe (`PROBE='.' PROBE_OPS=..`) + catalogue / Locate waves (`step2-converge.md`) | which module / switch family / first tensor leaves REF | 15-30 min |

Commands and outputs in detail, when you use the tool: the module probe and seeds wave -- the header of
`scripts/jobs/diff_wave.sh`; the deep and fix jobs -- `kernel-lane.md`; the patch sweep -- `step7-recipe-sweep.md`
(growth mutators); the survey -- `step2-converge.md`. Read only the part you need.

## Finishing (one call each)

* A line / setting of the run's code is the cause and a seeds-wave arm closes the gap:
  `python3 scripts/converge_finish.py <ARTIFACT_DIR> --wave <dir> --arm flip_<name> --source <file.py:function>
  --component <model_code|model_config|data> --verdict <MODEL_WRONG_VALUE|none> --mechanism '..' --fix-kind
  <source_patch|config_change> --change <..>` (`converge-quick.md` *The short finish* for the arguments).
* A kernel / library computes wrong: `python3 scripts/kernel_finish.py <ARTIFACT_DIR> --probe <probe dir> --fix
  <fix.json> --wave <fix wave dir> --mechanism '..'` (`kernel-lane.md`), or -- when you validated with your own
  scripts -- write report.md yourself (root cause and evidence, fix and its A/B counts, how to run the reproducer;
  no other write-ups: no ROOT_CAUSE.md, no READMEs) and fill result.json from `result_card.py draft
  <ARTIFACT_DIR>`, then `check`. Field spellings: step9-report.md's *Result card* table only -- not
  result_card.py's source.
