# Numeric Doctor

Numeric Doctor is a set of agent skills, plus the tools they call, for debugging numeric failures
in AI models on AMD GPUs. It covers:

* non-finite values (NaN, Inf);
* finite but incorrect values that affect model accuracy or convergence (magnitude spikes, wrong
  outputs).

Given the command that runs a model, it produces three things: a **mini-reproducer** (the op that
first produced the bad value, replayed without the model), a **root cause**, and a **fix or
workaround** -- the last two best effort, within a time budget.

Expected use:

* numerical issues in models or in system libraries (hipBLASLt, aiter, Triton, ...);
* PyTorch-based frameworks and models (other frameworks are refused with a warning);
* AMD Instinct GPUs, MI300X and newer;
* training and inference, on one GPU or many nodes.

Numeric Doctor is self-contained in this directory. It does not use madengine and needs no
`models.json` entry: you point it at the script that runs your model.

## 1. Get it

```bash
git clone https://github.com/ROCm/MAD.git
cd MAD
claude          # or: codex, or open the folder in Cursor
```

There is nothing to install. The skills live in `tools/numeric-doctor/skills/` and are linked into
`.claude/skills/` (Claude Code, Cursor) and `.agents/skills/` (Codex CLI), so an agent started at
the MAD root sees them. Starting it in the package (`cd MAD/tools/numeric-doctor`, then `claude`)
works too, and paths may then be given relative to it (`examples/training/...`). The skill folder
holds only the instructions; the tools it calls stay in this directory. If the skill is installed on
its own (for example from the AMD skills catalog), start the agent inside a MAD checkout, or set
`NUMERIC_DOCTOR_ROOT` to its `tools/numeric-doctor`; with neither, step 0 asks for the path. The
skills may write files only under an `artifacts/` directory (Claude Code's `Write` and `Edit` are
limited to it), so when the checkout is not the agent's own working directory, Claude Code asks
before the first write there. The model itself runs in a container (docker, podman or apptainer) or a
Python venv, chosen by an execution profile:

| Profile (`tools/numeric-doctor/scripts/env/profiles/`) | For |
|---|---|
| `local-docker.env`, `local-podman.env`, `local-venv.env` | a machine that has the GPUs, no scheduler |
| `slurm-docker.env`, `slurm-apptainer.env` | a Slurm cluster; copy it and set your account and partition |

Numeric Doctor picks a profile for your site and overlays what your run script says (runtime, image,
container flags); name a profile in your request to choose one. By default it asks one question, how
to run the model, and takes a default for everything else: root cause and fix on (with time budgets),
earlier investigations of the script used as priors, and an allocation it confirms only above 8
node-hours or for a multi-node job. Say *ask me the options* to choose them.

**Part of a shared host.** When some GPUs of the machine are in use by someone else, give the run
only the others: set `GPU_IDS` in the profile (or `GPU_IDS=... nd profile ...`). The runtime then
sees just those cards, and device 0 in every log is the first one listed. An entry is a runtime
index or a PCI address as `amd-smi list` shows it:

```
GPU_IDS=0000:05:00.0,0000:15:00.0     # or 05:00.0,15:00.0, or runtime indexes such as 1,3
```

The runtime counts devices in its own (ROCR / HIP) order, which is **not** the numbering
`rocm-smi` and `amd-smi` print: on one MI350X host, runtime device 0 was `amd-smi` GPU 3. So do
not turn an `amd-smi` GPU number into an index; name the card by its PCI address, or read the
index from the table that `tools/numeric-doctor/scripts/nd info` prints (runtime index and PCI
address for every GPU of the node, the selected ones starred). An address that is not a GPU of
the node is refused.

### 1.1 Validate with the provided examples

To check the install, run the examples against their expected outcomes. At the agent prompt:

```
> validate numeric doctor
```

or a subset, e.g. `> validate numeric doctor qwen3_moe_gradient_nan_nohint`. The name `mad-numeric-doctor` works
in any prompt as well (`> validate mad-numeric-doctor`, `... with mad-numeric-doctor`), and so does the
standalone package's path: `mad-numeric-doctor/examples/...` and `mad-numeric-doctor/artifacts/...` are
`tools/numeric-doctor/examples/...` and `tools/numeric-doctor/artifacts/...` here. Each example's expected result card
is in `tools/numeric-doctor/validation/expected/`. The examples and the GPUs they need are listed in
`tools/numeric-doctor/examples/training/README.md` and
`tools/numeric-doctor/examples/inference/README.md`; examples that need hardware you do not have are
skipped. On one machine without a scheduler (`local-*` profiles) the examples run one after another
-- each uses all 8 GPUs -- and the check on other nodes is skipped. Budget 10 minutes to 2 hours per
example: in two rounds on one 8 x MI350X host, the 20 sessions took 9 to 118 minutes (23 to 35 minutes
on average per round) and $1.51 to $7.37 of agent spend each.

After a run, `bash tools/numeric-doctor/scripts/check_run.sh <artifact dir | tag> [example]` makes
the four post-run checks in one call: the result card, the report, the comparison with the
example's expected card, and the timing table. It ends with `CHECK_RUN=PASS` or `FAIL` (an example
without an expected card is `NO_CARD`, which is not a validation pass).

**Unattended runs** (CI, a script, `claude -p`): start `claude` interactively in the MAD root once and
trust the folder, or Claude Code ignores `.claude/settings.json`; allow the skill tool explicitly,
e.g. `claude -p "<prompt>" --allowedTools "Skill,Read,Glob,Grep,Bash,Write,Edit,TodoWrite"` -- without
`Skill` the agent reads `SKILL.md` by hand instead of loading it.

## 2. Debug a job

Tell Numeric Doctor which job to debug. For the bundled Qwen3 MoE training example (8 gfx950 GPUs):

```
> debug tools/numeric-doctor/examples/training/qwen3_moe_gradient_nan_nohint with numeric doctor
```

For a wrong-value case with no NaN, try `tools/numeric-doctor/examples/inference/deepseek_mla_decode_wrong` instead; for a
training run that converges worse than a reference (no NaN; one gfx950 GPU, two public PyTorch images),
`tools/numeric-doctor/examples/training/rom_autoencoder_convergence`. For your own model, name the script that runs it:
`> debug path/to/run.sh with numeric doctor`.

Numeric Doctor then works toward the three outputs. Everything the session writes goes under
`tools/numeric-doctor/artifacts/<date>-<tag>/` (for example
`artifacts/2026-11-24-qwen3_moe_gradient_nan_nohint/`), which git ignores.

1. **Mini-reproducer.** Capture the chain of ops that produced the bad value from the running
   model, replay it without the model, and package the replay as a tarball with its own README. It
   reports what was captured, whether the replay reproduces the failure, and where the tarball is.
2. **Root cause and fix.** From the reproducer, it looks for the root cause and a fix or workaround,
   tests the fix on the reproducer and on the full model, and packages it as a tarball. If it finds
   no root cause, or a cause but no fix, it says so.
3. **Wrap-up.** It writes `report.md` (the investigation report) and `result.json` (a result card),
   and prints the time spent on each step.

In an interactive session, the turn ends with a hand-over once the reproducer is finished, and the
root cause and fix continue in a background fork. To check progress at no token cost, type
`! python3 tools/numeric-doctor/scripts/ledger.py <ledger> status` (the hand-over prints the exact
command). Say *stop at the reproducer* to end early. The fix section of `report.md` lists every fix
found (real, targeted, broad) with what each was validated on. **Read all of it**: the recommended
fix is a choice among valid ones and can differ between runs of the same example, while the root
cause was stable.

The reproducer is bound to the GPU architecture it was captured on (hipBLASLt solutions and aiter
code objects are built per architecture): a clean replay on another architecture says nothing about
the bug.

To call a skill by name instead: `/mad-debug-numeric <script>` in Claude Code, `$mad-debug-numeric <script>`
in Codex CLI; in Cursor, name the skill in your request. Validation is `mad-validate-examples`.

**Codex CLI:** the jobs need the Docker socket and network access, which Codex's default sandbox
blocks. Approve those commands outside the sandbox, or start Codex with
`--sandbox danger-full-access` on a dedicated GPU host.

## Layout

| Path | What it holds |
|---|---|
| `skills/debug-numeric/` | the debugging skill (`mad-debug-numeric` in a MAD checkout): `SKILL.md` and one reference file per step |
| `skills/validate-examples/` | the validation skill (`mad-validate-examples` in a MAD checkout) |
| `scripts/` | capture, replay, packaging, root-cause and fix tools; `scripts/nd` runs every job |
| `scripts/env/` | the execution environment: runtimes, schedulers and site profiles |
| `examples/` | training and inference models that fail, with their run scripts |
| `validation/expected/` | the expected result card of each example |
| `tests/` | the tools' own tests |

## Development

GPU-free checks, from the MAD root (CI runs the first, third and fourth):

```bash
python3 -m unittest discover -s tools/tests -p 'test_numeric_doctor.py'
NAN_DOCTOR_UPSTREAM=<standalone package>/mad-numeric-doctor \
  python3 -m unittest discover -s tools/tests -p 'test_numeric_doctor.py'   # adds the parity tests
python3 tools/validation/skill_validator.py
python3 tools/numeric-doctor/tests/diff/test_unit.py
```

This directory is kept in step with the standalone `mad-numeric-doctor` package it came from.
With `NAN_DOCTOR_UPSTREAM` set to that package, `UpstreamParityTest` checks that both ship the same
scripts (this one adds only `check_run.sh`; see `MAD_ONLY_SCRIPTS` in the test), the same reference
files and the same tests, and that `result_card.py escalate` and `compare_results.py` give the same
answers on the expected cards. Tests that need PyTorch, and for some a GPU, run in a ROCm PyTorch
image on one GPU, for example `python3 tests/scaled_mm_bound/test_bound.py` from this directory
(each test's header says what it needs).

The two skills carry different names in two places. The folders `skills/debug-numeric` and
`skills/validate-examples` keep the names the standalone package uses, so a sync from it stays a plain
copy. A MAD checkout exposes them as `mad-debug-numeric` and `mad-validate-examples`: the links in
`.claude/skills/` and `.agents/skills/`, and the `name:` line of each `SKILL.md`, which
`skill_validator.py` requires to equal the link name. After a sync, put those two `name:` lines
(and the `/mad-debug-numeric` mention in the debug skill) back. In the tests, `PACKAGE_SKILLS` holds
the folder names and `SKILLS` the exposed ones.

Keep this directory public-clean: no personal paths, cluster or partition names, job ids or
internal links. `tools/tests/test_numeric_doctor.py` checks for them; set
`NUMERIC_DOCTOR_DENYLIST` to a file of extra terms (one per line) to check terms that cannot be
listed in a public repo. Keep example READMEs and comments free of root causes, and the skill's worked
examples free of any example's buffer, function, site or fix value: the validation runs are blind.

### Security scan

A pull request runs bandit, zizmor, trivy and CodeQL (`.github/workflows/pr-security-scan.yml`). The
findings in this directory that stay on purpose, so a later change does not "fix" them:

* **`scripts/hsa_shim/hsa_patch_shim.c` opens paths from `NUMERIC_DOCTOR_HSA_*` (CodeQL path injection).**
  The harness that `LD_PRELOAD`s the shim sets them for its own trial; whoever controls that environment
  can already run code as the same user. The shim does name the mode of the files it creates (0644).
* **`scripts/ledger.py` makes `/tmp/numeric-doctor-sessions` mode `1777` (bandit B103, CodeQL).** It is a
  shared drop box like `/tmp` (one small file per session, sticky bit) that an outside panel reads.
* **`os.chmod(..., 0o777)` on a capture directory in `scripts/sglang_capture/sitecustomize.py` and
  `scripts/nd_repro.py`, and `chmod 777` in the job scripts.** A container may run under another uid and
  must write there.
* **`urlopen` in `scripts/known_fixes.py` (bandit B310).** Its URLs always start with `https://api.github.com/`.
* **`shell=True` for `--contend-with` in `scripts/replay_nan_op.py`.** The command is the user's own.
* **The two example Dockerfiles end with a non-root `USER`.** `run.sh` and `nd` always pass `--user`
  (or `--userns=keep-id`), which overrides it.

Bandit honors `# nosec <ID> # reason` on the flagged line; CodeQL has no inline suppression, so a
maintainer dismisses its alerts as "won't fix". Digests that only name a file or a key use
`hashlib.sha1(..., usedforsecurity=False)`. Third-party actions in `mad-validate.yml` are pinned to a
commit SHA. trivy also reports `docker/*` Dockerfiles outside this directory; they are not ours.
