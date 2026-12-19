# The kernel lane: steps 6-9 when the probe found a kernel computing wrong

Read from `converge-quick.md` on `MODULE_PROBE_RESULT=WRONG` (or `OP_PROBE_RESULT=WRONG`), instead of
`step7-rootcause.md`, `step7-recipe-sweep.md`, `step7-case-gemm.md`, `step8-fix.md` and `step9-report.md`: one deep
job, one fix job beside one seeds wave, one finishing call; a big doc only on a named exception (last section). `<P>` = the probe's dir (`<ARTIFACT_DIR>/diff/<job>`);
`<CANDS>` = the probe's `fixed_by=` variants with the values you gave in `PROBE_ENV` (`'<name>=<VAR=V ...>;...'`).

## 1. The deep job (step 7, one whole-node job, ~15-25 min)

```bash
PROBE_DIR=<P> CANDS='<CANDS>' ND_ENV=<ARTIFACT_DIR>/env.sh nd submit --name deepen --gpus 8 --exclusive \
  --time 01:00:00 --step 'step7[G1]' -- kernel_deepen.sh
nd wait deepen --max 270          # repeat until DONE; grep the lines below, never cat the log
grep -E '^KERNEL_DEEPEN' <ARTIFACT_DIR>/jobs/deepen_*.out
```

By the probe's finding, its contention / dynamic compile (`gated=`) carried to every replay: **GEMMs** in the WRONG capsules -> one hipBLASLt solution sweep over every GEMM key of every WRONG
capsule (pin files merged), then the **patch sweep** on the WRONG family's default kernel (waits, barriers incl.
growth and back edges, one mutator per GPU, the module replay as the trial), the weakest CLEAN mutator localised per
site, an overlay of the minimal CLEAN patch; **no GEMM** (compiled / Triton) -> `scripts/kernel_diff.py` (bad vs
fixing build) when present; **an op outside every module** -> its op capsule, the same path (*The op case*).

```
KERNEL_DEEPEN_SOLSWEEP module=<m> keys=<n> SOLSWEEP_RESULT=WRONG_SET n=.. sols=.. common=.. families=.. shared=..
KERNEL_DEEPEN_PINCHECK module=<m> SOLSWEEP_PIN_CHECK=CLEAN bad=0/<N> ...
KERNEL_DEEPEN_WRONG_DEFAULT key=<op>,<params> sol=<idx> bad=<k>/<N> results=<r> kernel=<name>
KERNEL_DEEPEN_PATCH sol=<idx> mut=<mutator[@addr]> outcome=CLEAN|WRONG|UNDERPOWERED|VOID|TIMEOUT|ERROR bad=<k>/<N> ...
KERNEL_DEEPEN_PATCH_MIN sol=<idx> minimal=<rows> sites=<0x..> overlay=<libpath> READBACK=OK
KERNEL_DEEPEN_CANDS='<name>=<VAR=V ...>;...'
KERNEL_DEEPEN_RESULT=GEMM|COMPILED|OP|NO_TARGET ... json=<P>/kernel_lane/deepen.json
```

Reading it (ledger each):
* **The family**: `common=` (what every WRONG solution has and no CLEAN one), else `families=` (a greedy cover:
  `<tokens>(<n>)`) with `shared=` (what every WRONG one has and at most half the CLEAN do): the option the
  families share is the lead, the tiles say where it bites. `ALL_WRONG`: not the solution choice (an exception).
  `power=` < 0.95: a CLEAN could be a fault too rare to show.
* **The patch rows** read as pairs, weaker / stronger: weaker CLEAN = the minimal mechanism; weaker WRONG and
  stronger CLEAN = what the stronger adds (the barrier: a sibling wave; the drain) is needed; both WRONG = not those
  sites. A per-site row CLEAN among WRONG siblings names the site. `UNDERPOWERED` / `VOID` / `TIMEOUT`: nothing.
  Read the minimal row's `.native.diff` (`kernel_lane/patch_*/asm/`).
* **The candidates**: `pin` (the merged pin file), `patch` (the minimal CLEAN patch's overlay), your `<CANDS>`.

## 2. The upstream search (once, 2-3 web calls, while the fix job runs)

Once the probe names the component and symptom and the deep job the kernel family: one round on that component's
tracker, `<library> gfx<arch> <op or kernel family> wrong <condition>`. A hit is a hypothesis: the fix it names
becomes a `CANDS` entry, confirmed on the reproducer -- never taken on trust. Ledger the calls and the answers.

## 3. The fix job and the seeds wave (step 8, one call)

Every candidate on every WRONG capsule (one process each, stock first, the probe's contention / dynamic), and the
reproducer packaged and verified on GPU 0, in one allocation -- beside ONE seeds wave, every candidate an arm:

```bash
C='<KERNEL_DEEPEN_CANDS value>'
PROBE_DIR=<P> CANDS="$C" ND_ENV=<ARTIFACT_DIR>/env.sh nd submit --name kfix --gpus 8 --exclusive --step 'step8[G1]' \
  -- kernel_fix.sh
CMD='<A command>' SEEDS=3 ARMS='A REF' ENV_ARMS="$C" [the step-2 wave's settings: REF_ARGS, REF_FROM, ...] \
  ND_ENV=<ARTIFACT_DIR>/env.sh nd submit --name fixwave --gpus 8 --exclusive --step 'step8[G1]' -- diff_wave.sh
nd wait kfix fixwave --max 270    # repeat until both are DONE
# KERNEL_FIX cand=<c> module=<m> bad=<k>/<N> verdict=<CLEAN|WRONG|UNDERPOWERED|NOT_APPLICABLE|ERROR> expected=<e>
# KERNEL_FIX_RESULT=<CLEAN|NONE_CLEAN|NO_REPRO> best=<c> package=<WRONG|..> validate=<PASS|..> json=<..>/fix.json
# CONVERGE_ARM name=<c> verdict=SAME ... vs_a=DIVERGE      (the arms that close the gap)
```

`patch.own` (beside `stock.own`): the patch judged on its own kernel's results -- CLEAN there, WRONG on the module =
it fixes that kernel and other WRONG kernels of the family remain: ship a candidate CLEAN on both (the patch goes
in `fix.untested`, its sites stay the root cause's evidence). `UNDERPOWERED` (a capsule too rare) does not veto. `NOT_APPLICABLE`: a run setting
a module call cannot apply. `NO_REPRO`: the stock call did not fire: raise `ITERS`.

## 4. Finish (steps 6-9, one call)

```bash
python3 <REPO_ROOT>/scripts/kernel_finish.py <ARTIFACT_DIR> --probe <P> --fix <P>/kernel_lane/fix/fix.json \
  --wave <the fix wave dir> --mechanism '<one line>' [--defence '<none | the guard and why it missed>'] \
  [--ship <c>] [--kernel '<pkg> <function>'] [--component <c>] [--source <file.py:function>] [--condition '<..>'] \
  [--kind <c>=config_change] [--change <spelling>] [--untested <file:function>]
# KERNEL_FINISH=DONE card=OK escalate=no report=<ARTIFACT_DIR>/report.md
```

It ships the first candidate CLEAN on the reproducer AND closing the gap on the model -- the patch (a binary patch,
`FIX`, its sites), else the pin (`tunableop:<op>=<solution>` per op signature, `WORKAROUND`), else a variable --
or `--ship`; names the kernel (`hipblaslt solution <idx>` from the deep job; a compiled / library kernel: `--kernel
'<pkg> <function>'`); writes ROOT_CAUSE.md, fix/README.md (every candidate), report.md, result.json and the ledger's
step 6-9 lines. The mechanism is yours, one line from the evidence: the family, the condition (contention, a
shape), what the minimal patch adds (a wait, a barrier, where). `--kind <c>=config_change` for a setting of the run;
`--change` when a candidate's variable is an nd switch, not the real setting. `REFUSED <why>`: do what it names,
never a hand-written card. `card=` not OK: fix the named field,
`result_card.py check`. The run ends there: the report's verdict line and its path.

## The op case

The op check saves the worst WRONG call of each op signature as an **op capsule**, `<P>/A/opcheck_<op>_<i>.pt` (its
inputs in the run's layout, the out= tensor's layout, no float64 output; `"capsule"` in `opcheck.jsonl`). The lane
takes it as one more WRONG capsule, replayed alone: the deep job sweeps its key, the fix job judges every candidate
on it, the package ships it (`repro-op-<op>_<i>`), `kernel_finish.py` takes it as the reproducer -- every command
above unchanged. Its replay (`modcheck_replay.py <capsule>`) judges each call the way the op check did (sampled
float64 rows; an out= tensor NaN-filled first, so never-written elements are wrong) and adds
`OP_REPLAY worst rows_off=.. first_bad=row<r>,col<c>@<B>B near=2^k|-`.

```
KERNEL_DEEPEN_OP capsule=opcheck_<op>_<i>.pt op=<op> shapes=<..> key=<key> sol=<default idx> near=<2^k|-> first_bad_bytes=<B>
KERNEL_DEEPEN_OP_RATE capsule=<..> bad=<k>/<N> identical=<n>/<N> deterministic=yes|no -> sweep iters=<N>
KERNEL_DEEPEN_PATCH_SKIP sol=<idx> bad=<N>/<N> nondet=0 near=2^k: ...   (deterministic at a bound: no patch sweep)
KERNEL_DEEPEN_OP_RESULT op=<op> key=<key> sol=<idx> near=<..> kernel=<name> capsule=<path>
```

`near=2^k` = the wrong region starts within a row past 2^k bytes of the output: a bound (an offset width, a buffer
size), not rounding -- the sweep's `common=` / `families=` say which solutions cross it; read the WRONG default's
store / buffer-descriptor bounds and offset arithmetic (`gpu_objects.py` disassembly, grep the stores), and
`gemm_shape_probe.py sweep` / `sentinel` at the bound (`step7-case-gemm.md` *Deterministic GEMM*, only that part)
when the shapes that fail matter. A default WRONG in every iteration, bit-identical, at such a bound skips the patch
sweep (`PATCH_DETERMINISTIC=1` runs it). `--mechanism` names the bound; the card gets it as a condition.

No op capsule (`capsule_skipped` in `opcheck.jsonl`: inputs over `ND_DIFF_OPCHECK_CAPSULE_MAX`, 4 GB):
`KERNEL_DEEPEN_RESULT=OP op=.. sol=<idx>` from the op re-run on random data of its shapes (its layout may differ);
raise the cap and probe again, else probe the module that calls the op -- `kernel_finish.py` refuses without a
reproducer.

## Exceptions (only these send you to a big doc)

| you see | read |
|---|---|
| `KERNEL_DEEPEN_RESULT=COMPILED kdiff=absent`, or the diff names no instruction | `step7-case-compiled.md` |
| `SOLSWEEP_RESULT=ALL_WRONG` (every solution fails: operands, a common path, a switch) | `step7-case-gemm.md` |
| no patch row CLEAN and the instruction is still wanted (wait-count scan, subsets, `vmcnt_minus1`) | `step7-recipe-sweep.md` *Tiers* |
| an aiter / CK module (no GEMM key, not compiled) | `step7-recipe-sweep.md` *What the sweep can reach* |
| a source fix that needs a library rebuild, or `KERNEL_FIX_RESULT=NONE_CLEAN` | `step8-fix.md` |
| `NO_TARGET` | `converge-quick.md` *The survey* |
