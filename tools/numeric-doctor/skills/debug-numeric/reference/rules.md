# Rules at every step and placeholders (the NaN / wrong-value ladder)

Read whole once, right after step 0 (SKILL.md). A convergence gap does not use this file (`toolbox.md`).

## Rules at every step

1. **Paths.** `<REPO_ROOT>` (step 0) is substituted everywhere; it is the `tools/numeric-doctor` directory of a ROCm/MAD checkout, not this skill folder. Tools: `<REPO_ROOT>/scripts/*.py` (flat; on `PYTHONPATH` in every runtime); the execution environment `<REPO_ROOT>/scripts/nd` (below: `nd`), its layers in `scripts/env/`, its jobs in `scripts/jobs/` (`env.md`).
2. **Every GPU command runs through `nd` with `ND_ENV=<ENV>`** (steps 4-8; export it, or prefix each call where exports do not persist): `nd run` for one command on this GPU node, `nd submit -- <job>` for a job. Blocks show the command as `nd run` takes it: single-quoted, paths as `$ND_REPO` / `$ND_ART` (repo and artifact dir as the runtime mounts them), never host paths.
3. **Every file written goes under `<ARTIFACT_DIR>`** -- the runtime mounts only the repo and the artifact dir, and a bad path fails only after the GPU work:

   ```bash
   ARTIFACT_DIR=<REPO_ROOT>/artifacts/<RUN_TAG>   # fresh per investigation, e.g. 2026-10-05-llama-pretrain
   mkdir -p "$ARTIFACT_DIR"/capsules "$ARTIFACT_DIR"/asm &&
     chmod 777 "$ARTIFACT_DIR" "$ARTIFACT_DIR"/capsules "$ARTIFACT_DIR"/asm   # not -R: a rerun hits root-owned job files
   ```

4. **The ledger** (`<LEDGER>` = `<ARTIFACT_DIR>/ledger.md`, append-only) survives compaction; memory does not. **Append the moment a rung yields a number or verdict, before reporting it; re-read it before a choice that depends on an earlier rung** and for every number in the report. One line each, **<= ~200 characters** (detail in a file, the line gives its path): `<NAN_RATE>`/`<FULL_MODEL_RATE>` with script and environment (or the step-2 skip); image (from `<RUN_SCRIPT>`); `<CAPTURE_NODES>`; saved model-source path; `<CONTENTION>`; each 5b verdict **with `n/N`, concurrency, iterations, host**; each tarball path + `sha256sum`; each step-7/8 budget, iteration and outcome; each recipe-sweep row.
5. **Rates are environment-bound** -- (script, image, host and GPU arch, step count, containers per GPU, host threads per process, node count) -- and so are decisions cached from them (step-3 skip, step-4 length and geometry). **Environment changed or a re-measurement disagrees: re-read `<LEDGER>`, re-enter the lowest dependent rung** (usually 3). A low rate is a step-3 problem before a hardware one. Never carry a rate over from a previous run: unmeasured is unmeasured. **The step a NaN or spike appears on is non-deterministic** (MoE: always) unless proven for this case -- bit-identical per-step values from >= 2 runs on different nodes, same flags; environment-bound like a rate (`step4-explode.md`).
6. **Contention travels with every rate**: a contention-gated capsule replayed alone gives a meaningless clean `0/N` (`step1-ask.md`).
7. **Time steps with `scripts/ledger.py`** (writes ledger lines, does the arithmetic):

   ```bash
   LG="python3 <REPO_ROOT>/scripts/ledger.py <LEDGER>"
   $LG start step4;  $LG note step4 "<text>";  $LG job step4 <jobid> "<what>"   # quote: ( ) break the shell
   $LG wait step4 start <question>;  $LG wait step4 end
   $LG end step4     # queue/compute (sacct; overlap once)/waiting-user/other
   $LG skip step2 "<why>"   # a step not run: no start/end; the table lists it as skipped
   $LG table         # step 9
   ```

   Record **every** batch job with `job` (`nd submit --step TAG` does it); relay the `TELL USER:` line `end` prints. Steps 5b-8 are per group: `start step6[G1]` (`[native]` for 5N's package); a bare `start step6` is refused. A re-entered step gets a new `start`.
8. **No skipping ahead, per group**: a group may go to 6-8 while others are in 5b; step 9 waits for every replayed group (`<GROUPS_TO_REPLAY>`) -- and, if G1 did not reproduce or the capture could not reach the model, for step 5N's verdict. Step 7 only from a finished step-6 reproducer, whatever its verdict: a kernel / library fault and a model / numerics bug (undefined arithmetic, an overflow, a bad config or input) both go on to 7-8; step 8 only with a valid `<ROOT_CAUSE>`.
9. **Spend tokens on decisions, not output.** Every call re-reads the whole context (late ~150-190k tokens): cost = calls x context.
   * **Fewer calls.** Batch independent work: the ledger lines a result needs, the next step's file and its first command go in the call that reads the result. Don't list the repository (`ls -R`): the step files name every path. Read each step's file once, whole, in one `cat` (no `sed -n` slices, no offset); after a compaction re-read `<LEDGER>`, then only the current step's file. Never check what a pending job's wait will report anyway. Keep one call's output under ~25k characters (more spills to a file read again): batch two small step files (5-20k) at most; read the one over it (`step7-recipe-sweep.md`: 28k) alone, whole, with the Read tool (no offset / limit). `wc -c` the set when unsure.
   * **Write less.** A job submitted with `--step` ledgers its own `*_RESULT=` line when `nd wait` sees it end
     (`LEDGERED <step>: ...`): don't copy result lines into `$LG note`; a note is one line of what the result
     *means* (the decision, the next test).
   * **Smaller outputs.** Never `cat` a model log (~2,600 lines), job output, capsule dump, kernel disassembly (tens
     of thousands of lines: `grep -n` the instructions you need with <= 3 lines of context, <= 100 lines a look;
     2026-12-17: 34 disassembly reads put 74k characters in a run's context) or model source (map it with `find_capture_points.py`, step 4; read the windows it names). Summarizers: a capsule -- `capsule_info.py <pt>` (op, dirty operands, dtypes/shapes/strides, small integer operands, the `rows` line -- zero / non-finite rows and the ids that fed them --, chain, model frames, the CPU fp64 0/0 check; `capsule_operands.py` loads its operands in an experiment), never an ad-hoc torch.load (no torch on the login node: a one-minute `exec.sh --gpus 0` job, or `apptainer exec <SIF>`); a model wave -- `wave_summary.py <logs> --signal '<NAN_SIGNAL>'` (per-trial verdicts, per-arm rates, `!!` alerts); what the capture did (any log or `logs.json.gz`) -- `capture_digest.py`, never zgrep/unescape JSON by hand; exploding values -- `grad_trajectory.py`; 5b -- the attempt's `summary.txt` / `LADDER_RESULT=`. Else `grep -m` / `tail -n` for the line the decision needs; widen only if ambiguous. Filter a runtime's per-kernel warnings off ad-hoc commands (`2>&1 | grep -vE '<pattern>'`). Quiet flags (`git --no-pager`, `-q`); quote the line that matters and give the path, don't echo files or JSON.
   * **Wait on a job with the prompt cache warm.** After 5 idle minutes the cache expires and the next call
   re-writes the whole context (~150-190k tokens at 1.25x, ~10 warm checks). **Submit and wait in one call**:
   `nd submit ... --wait 200 -- <job>` (no separate `nd status`: every call re-reads the whole context --
   158 wait/status calls were 22% of a batch's tokens, 2026-12-07-4; `ND_JOB=pending`: the per-user submit
   limit, the wait follows it, `env.md`); then, with nothing else to do, **wait in the foreground on every job
   in flight at once: `nd wait <a> <b> ... --max 240`** (`--any`: back at the first that ends; Bash timeout
   >= 300000 ms), repeated. Exit 0: terminal, its last
   lines printed (judge a short job -- `capsule_info.py`, a probe -- from its `LOG=` file, not the tail;
   2026-11-19 a full capsule summary read as "failed" from its last line); exit 3: still running (state, the
   log's last line; `LOG_IDLE=` = silent 10+ min: a quiet phase or a stalled node); exit 4: `HELD` (a launch
   failure never starts by itself) -- `nd stop`, resubmit at once with `--exclude <node>`. A package's
   `run.sh` / `validate.sh` as a vendor runs it: `PACKAGE=<dir> [SCRIPT=validate.sh] nd submit ... --step
   <TAG> -- package_run.sh` (empty environment, from the package's dir), same wait; a job `sbatch`ed outside
   nd: `nd adopt <name> <id> --step <TAG>` first -- never a `squeue` / `sleep` loop. After a resume, ledger
   job ids work (`nd status 144302`). **Never idle 5-40 min** (a `sleep`, a scheduled wakeup, a background
   wait: a cache miss for nothing). Only a job with > 40 min left (`PENDING` after ~15 min, a long sweep tier)
   gets ONE check near its expected end: a background `nd wait <name>` where `SINGLE_SESSION` is unset, else a
   scheduled `nd status`. **`SINGLE_SESSION=1`**: only the foreground `--max <= 300` wait, never a background
   wait loop (it holds the single SSH session; every other command fails: `flock: No locks available`). Useful
   work (step 7's track (a) while (b) sweeps) beats waiting. Typical: a reproducing capture-to-reproducer job
   2-6 min; a reproducing 5b ~40 s (deterministic: ~1 min, the solo probe), a clean 5b attempt +5-20 min; an
   enumerate/`--list-mutations` job ~1 min; a sweep tier 4-10 min; fix validation ~10 min; a values check ~15
   s. A user's status question: `tail -n 5 <LEDGER>` (the capture-to-reproducer job writes phase lines live)
   plus one `nd status <name>`, nothing more. A finished job: read only its last line
   (`CAPTURE_TO_REPRO_RESULT=`, `LADDER_RESULT=`) and the files it names.
10. **Report, then keep climbing.** A rung's result: a line or two, then continue *in the same turn* to the next rung needing no user decision (a reproducing 5b -> 6 -> 7 -> 8 -> 9; interactive: steps 7-8 run in a background fork and the turn ends on the step-6 hand-over, `step6-finish.md` *Then*; 7-8 turned off: 6 -> 9 once every replayed group has a verdict; no capsule, G1 clean, or a capture that cannot reach the model -> 5N -> 6). Never end a turn on "next I'll ...". Stop only for a user decision (compute beyond the step-1 estimate or its threshold, extending a spent step-7/8 budget, an unresolvable CHECK, a model that does not run by itself -- `step2-rate.md`) or to wait on a queued job (rule 9). Inside a step-7/8 loop, iterate until it ends. **One status line per milestone, also between rungs** (image building / ready; capture-to-reproducer job submitted / caught a capsule / replayed; a tool or setup problem and its fix; a test job's result); never > ~5 tool calls or a few minutes of setup without one (2026-11-19/20: user asked "where are we?" three times -- image build, tool fix, multi-item change). One line: what just happened, what runs now.
11. **Talk in the user's terms.** `scripts/jobs/capture_to_repro.sh` is **"the capture-to-reproducer job"**; the first time, say what it does: one 8-GPU job that runs the model until it captures the NaN, replays the capture without the model, and packages the reproducer. **Step 0 is internal: never mention it to the user** -- not by number, not as "step 0", "steps 0-6" or "the step-0 check"; report its results (repo root, GPU and PyTorch gates) only as what they found (e.g. the untested-GPU warning); user-facing step ranges start at 1.
12. **Two announcements are never skipped**: a model that does not run by itself (step 2, `step2-rate.md` *The model does not run*) and the hand-over from the finished reproducer to root-causing and fixing (step 6, `step6-finish.md` *Then*) -- each a short, clearly marked block of its own, not a clause in a status line. **The hand-over ends the turn** (interactive): text printed mid-turn folds under tool output unseen (2026-11-19; twice on 2026-11-24, once after step 7's first submit) -- so steps 7-8 go to a background fork (`step6-finish.md` *Then*) and the block is the turn's last text. Step 9 repeats it at the top of the report.
13. **`<ARTIFACT_DIR>/status.json`**: the investigation's state as data (reproducer, root cause, fix, current step and job), rewritten by `ledger.py` on every ledger line; the numeric-doctor panel and status line read it. Keep the milestone lines exact (`TARBALL`, `LADDER_RESULT=`, `HANDOVER announced`, `ROOT_CAUSE=` / `NO_ROOT_CAUSE`, `FIX=`). `python3 <REPO_ROOT>/scripts/ledger.py <LEDGER> status` rewrites it and prints its one line -- also the answer to a status question while a step-7/8 fork runs; the user can run it (`! <command>`, in the hand-over block) at no token cost, where a "where are we?" turn re-writes the idle context into the cache (2026-11-24/25: 3-5 per session, 0.1-0.2M tokens each).

## Placeholders (the step that sets each; its file defines it)

| name | what | step |
|---|---|---|
| `<REPO_ROOT>` | the checkout (in a runtime: `$ND_REPO`) | 0 |
| `<ARTIFACT_DIR>`, `<LEDGER>` | rule 3, rule 4 | 1 |
| `<RUN_SCRIPT>`, `<NAN_SIGNAL>`, `<ENV>` | runs the model; how its output shows a NaN (or a magnitude threshold regex / wrong-value line, `step4-explode.md`); `<ARTIFACT_DIR>/env.sh`, read as `ND_ENV` (`env.md`) | 1 |
| `<WORLD_SIZE>`, `<NODES>` | ranks / nodes of ONE job (1: independent trials / one node); > 1 -> `step4-distributed.md` (node-count ladder for `<NODES>`) | 1 |
| `<REFERENCE>`, `<HORIZON>` | a convergence gap only: what the run converges worse than (`log:` / `image:` / `config:` / `none`); the seeds wave's steps per run (`step1-converge.md`) | 1 |
| `<PRIORS>` | `use` (default: earlier investigations of the script order the work, a prior root cause re-tested first) or `none` (fresh eyes; `NUMERIC_DOCTOR_NO_PRIORS=1`) | 1 |
| `<GROUPS_TO_REPLAY>` | `largest` (default: G1 only, first line of `groups_priority.txt`; world size > 1: the origin group) or `all` (`next_groups.sh`) | 1 |
| `<NAN_RATE>` | e.g. "3 of 8 trials" **with its environment** (folded: the step-4 job's control arm), or *unmeasured* (step 2 skipped) | 2 (4) |
| `<MORE_NANS_RUN_SCRIPT>`, `<MORE_NANS_RATE>`; `<FULL_MODEL_RUN_SCRIPT>`, `<FULL_MODEL_RATE>` | step 3's rate-raising variant and rate; the step-3 versions if it ran, else the originals (5N's and step 8's baseline) | 3 |
| `<CAPTURE_NODES>` | fewest nodes still producing the same bug (`CAPTURE_NODES=` ledger line; `<NODES>` without a ladder); every later model run uses it | 4 |
| `<CAPSULE_DIR>` | `<ARTIFACT_DIR>/capsules/`, empty before capture | 4 |
| `<CONTENTION>`, `<OUT_JSON_PATH>`, `<ORIGIN_RANKS>` | processes per GPU at capture, sources, env amplifiers; `<ARTIFACT_DIR>/groups.json`; the manifest's origin rank(s) (world size > 1) | 5a |
| `<CAPSULE_FILE>`, `<CAPSULE_ITER_COUNT>`, `<CAPSULE_CONCURRENCY>` | a group's representative `.pt`; chain runs per copy (1000000); copies per GPU (capture's processes per GPU + 1; one less per OOM, down to 1) | 5b |
| `<RC_BUDGET>`, `<FIX_BUDGET>`, `<NAN_KIND>`, `<NAN_ORIGIN>` | step-7 / step-8 wall-clock budgets; `deterministic` or `non-deterministic` (step-6 reproducer); `system` (kernel / library fault) or `model` (overflow, undefined arithmetic) -- both go through 7-8 | 7, 8 |
| `<REPORT_JSON>`, `<ASM_DIR>`, `<MUTATE_ONLY>` | `<ARTIFACT_DIR>/mutations.json`; `<ARTIFACT_DIR>/asm/`; the current sweep tier's `--mutate-only` flags | 7 (recipe) |
| `<ROOT_CAUSE>`, `<FIX>` | a validated root cause, or `NO_ROOT_CAUSE`; the fix artifact's path, or `NO_FIX` | 7, 8 |
