# Step 7 case: Deterministic GEMM

Read from `step7-rootcause.md` track (a) when `<NAN_KIND>` = `deterministic` and the culprit is `mm`/`addmm`/`bmm`/`_grouped_mm`,
and from `step4-lockstep.md` when a module replay (`modcheck_<module>.pt`) is WRONG and the module is GEMMs (a Linear).

**Solution sweep: which hipBLASLt solutions compute wrong, and what they share** -- for a module capsule WRONG under
`--contend` (or WRONG with the default solution only, or in one image). Never pin siblings by hand one job at a
time (2026-12-17: ~130 turns listing solutions, finding a pin mechanism torch honours, pinning siblings one by one,
grouping kernel names); one whole-node job does it, every GPU replaying a candidate:

```bash
nd submit --name solsweep --time 00:45:00 -- exec.sh -- \
  'python3 $ND_REPO/scripts/gemm_solution_sweep.py <capsule> --contend side-stream [--iters 300] [--max-per-key 40]'
# SOLSWEEP key=<op>,<params> sol=<idx> bad=<k>/<N> nondet=<n> rel=<..> verdict=WRONG|NONDET|CLEAN|UNVERIFIED [default] kernel=<name>
# SOLSWEEP_RESULT=WRONG_SET n=<n> sols=<..> common=<tok&tok>|.. families=<tok&tok>(<n>)/.. shared=<..> clean_pin=<key>:<idx>,.. power=<..> pin_file=<f>
# SOLSWEEP_PIN_CHECK=CLEAN bad=0/<N> rounds=<r> stock_again=<k>/<N>
# SOLSWEEP_WORKAROUND PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=<f>
```

It records the module's GEMM keys as PyTorch TunableOp names them and the default solution of each (hipBLASLt's
profile log), lists each key's supported candidates (TunableOp's own enumeration; names from the library's
catalog), takes the default, its siblings and nearest relatives and a spread over the rest, and replays the capsule
with each one pinned through a TunableOp results file -- the pin confirmed in that process's log (`UNVERIFIED`
otherwise: not a result). A candidate is judged only on the results its key computes (`SOLSWEEP_KEY_RESULTS`: a
Linear's weight-gradient GEMM -> `grad.weight`), so another key's wrong default does not taint it. Pins go
through TunableOp, not `HIPBLASLT_TUNING_OVERRIDE_FILE` (torch's calls did not honour it, 2026-12-17).

Reading it:
* `common=` -- the smallest sets of kernel-name parameters every WRONG solution has and no CLEAN one has
  (Tensile's abbreviations: `MT` macro tile, `MI` matrix instruction, `GRVW`/`VW` vector widths, `WG` workgroup,
  the load / LDS / split options ...); `NONE` when the WRONG ones fall into several families: `families=` covers
  them greedily (`<tokens>(<n covered>)`, e.g. two tiles), and `shared=` lists the parameters every WRONG one has
  and at most half the CLEAN ones do -- read the two together: the option the families share is the lead, the
  tiles say where it bites. That family, not the one default kernel, is what step 7 names and reads the generator
  for: which code path those parameters switch on, and why it needs concurrency (or this shape) to fail. An answer
  from few WRONG ones is a lead, not a proof: the CLEAN siblings that differ in one parameter are the evidence.
* `power=` per key: the chance a CLEAN of `--iters` would have failed at the key's stock rate; < 0.95, raise
  `--iters`. `NONDET`: never past the judge's floor but not bit-identical across iterations -- a deterministic
  GEMM that races small; suspect, never a pin. A sweep-CLEAN pin that fails its check joins the WRONG set and the
  next one is checked (`SOLSWEEP_PIN_ROUND`, `failing=`). The pin avoids near twins of failing kernels and the
  `shared=` major parameters: a CLEAN sibling that keeps them can fail at a rate the sweep cannot see.
* `SOLSWEEP_ISOLATED ... verdict=BESIDE`: WRONG only while another key ran its default -- re-tested with the
  other keys on their pins it is CLEAN: a victim of (or an interaction with) that other kernel, not a culprit;
  left out of `common=`. Still `WRONG` there: its own fault. The CLEAN near twins of failing kernels (a load
  hint apart) are re-tested there too: CLEAN by chance at a rare rate, they would split a family.
* `ALL_WRONG`: every candidate fails -- not the solution choice (operands, a common library path, a switch);
  `ALL_CLEAN` with a WRONG stock line: the default alone (or the pin path changes the dispatch: compare the
  `[default]` row with the stock line).
* The pin file is **step 8's targeted workaround**: `SOLSWEEP_PIN_CHECK=CLEAN` is the reproducer side of its
  validation; the model side is a seeds-wave arm with the `SOLSWEEP_WORKAROUND` variables (`ENV_ARMS`). Ship every
  `solsweep_pins<d>.csv` (torch puts the device ordinal into the file name it reads) and say its limits: only
  this module's shapes are pinned (others keep the heuristic), and the file's `Validator` lines tie it to this
  torch / hipBLASLt / GPU -- another image is a new sweep.

**What the WRONG solution's code does that a clean one's does not** -- with the sweep's clean pin (or any variable
that makes the capsule CLEAN): `scripts/kernel_diff.py <capsule> --a '' --b 'PYTORCH_TUNABLEOP_ENABLED=1
PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=<pin file>'` (1 GPU, ~1 min) disassembles both solutions'
kernels and diffs their instruction classes (`step7-case-compiled.md` *A configuration fixes it* says how to read
it). Two solutions differ in tile and schedule, so the diff is broad: compare the WRONG family's kernel with its
CLEAN sibling that differs in one parameter (`common=` / `shared=`), and read the data-path, LDS, barrier and wait
classes of the lead -- a lead, proved by the patch sweep's mutators, never by the diff alone.

**Deterministic GEMM** (`mm`/`addmm`/`bmm`/`_grouped_mm` wrong or NaN on every run) --
`scripts/gemm_shape_probe.py` (plain GEMMs; no `_scaled_mm` / FP8 mode -- for those write the
same probes on `torch._scaled_mm` with the capsule's dtypes and scales), one cheap 1-GPU job per step, in this order
(2026-11-09 qwen3 MoE: root cause in 4 iterations, 18 min):

1. `capsule <capsule>`: the culprit call on its recorded operands -- which expert
   groups are wrong (grouped GEMM: per-group row counts from `offs`), repeatable?,
   and one change at a time: contiguous copies, fresh storage, **random data at the
   recorded scale**, the bad group alone, **the bad group as a plain `torch.mm`**.
   Wrong on random data = shape-dependent, not value-dependent; wrong as plain mm =
   the library's GEMM, not the grouped path.
2. `sweep --k K --n N --dtype ...` at the bad group's K/N: every M on fresh data. Bad M
   in **bands** = kernel selection or tiling; it prints each band's tile count for
   the kernel's `MT<m>x<n>` (from `kernel.*.txt`: m tiles the output columns, n the
   rows); pass it as `--tile` (required). Look for what the
   bad counts share, against this device's `DEVICE ... CUs=` line (the XCD count, the CU
   count, the kernel's `_SK<n>_` = stream-K): bands tied to the device's geometry fall
   elsewhere on another GPU.
3. The hipBLASLt problem and solution of the plain mm: `replay_nan_op.py <capsule>
   --bench` (a grouped capsule prints one plain-mm line per group size) or
   `HIPBLASLT_LOG_MASK=32 HIPBLASLT_LOG_FILE=...` on one call.
4. **Causal knobs**, each `sweep` in its own process (`env VAR=VALUE python3 ...`):
   `TENSILE_STREAMK_DYNAMIC_GRID=0`, `TENSILE_FIXED_WGMXCC=1`,
   `TENSILE_FIXED_WGMXCCCHUNK=<0, or a multiple of the XCDs>`,
   `TENSILE_STREAMK_MAX_CUS=<CUs/2>`, `TENSILE_STREAMK_DATA_PARALLEL=1` -- not the
   whole list: list them with `strings libhipblaslt.so.1 | grep -E '^TENSILE_'` in the
   image (`TENSILE_SOLUTION_INDEX` did not change the solution of a hipBLASLt-API
   call on gfx950 2026-11-27: confirm a pin took effect in the log before reading it).
   Bands that vanish under a knob and return without it, in the same job, are the
   causal evidence; re-check the knob on the capsule call (`capsule` mode under the
   env). **Then narrow it**: a knob that turns a whole mechanism off (the XCD remap,
   the dynamic grid) is the broad answer; the kernel's runtime arguments
   (`TENSILE_DB=0x8040` prints them per launch) show which value the library computed
   for a bad M and not for a good one, and forcing just that value -- bad on a clean
   M, good on a bad one -- is both the mechanism and the targeted workaround.
   **Then confirm the kernel-side consumer** before naming the source: which code in the
   dispatched code object reads that argument, and how -- disassemble it (`--list-mutations`
   / `python3 -m gpu_objects <library dir> --kernel <regex> --out <dir>`: a Tensile `.co` is an offload
   bundle, `llvm-objdump` alone rejects it, and the `KRANGE` line it prints is the disassembly command
   for that kernel) or trace it, and match it to the generator's routine for
   that kernel's version. A rule that predicts every bad value is the trigger, not yet the
   faulty code: the host may pack a value for one algorithm into a kernel built with another
   (a host / kernel contract mismatch), and the generator's current source need not be what
   the shipped kernel was built from (2026-12-01: a run named the generator's remap the
   kernel did not contain).
5. `sentinel --m <bad M> --k K --n N --tile <MT>`: every wrong element still holding the
   sentinel = **tiles never written** (the model then reads leftover memory: NaN,
   Inf, or finite garbage = the grad-norm spikes); none = computed wrong.
   `TILE_MISMATCH` = the unwritten elements do not fill whole `--tile` tiles: the tile
   is not the dispatched kernel's -- re-read the kernel name from step 3's log.

rocBLAS is not an independent second implementation for bf16/fp16 here:
`torch.backends.cuda.preferred_blas_library("cublas")` failed identically (the same
Tensile kernels). Use an fp64/fp32 reference, not another library.

**Low-precision operand (fp8 / fp4), value-dependent** -- list which operand codes make the output
non-finite: one job sweeping every code of the format (256 for fp8) into one element of an otherwise
clean operand. Then read the failing set against the formats' tables before blaming a kernel: a set
that is exactly **another format's Inf/NaN encodings** (e4m3fn codes that are e5m2's specials, or the
reverse) means the operand was decoded in the other format -- a type or operand-order swap between the
caller and the kernel. The fault is then where the operand types are set (the framework's dispatch, a
tuning wrapper's argument order), and the causal test is that code with the types put back; every
kernel the dispatch can pick fails the same way, so pinning solutions only moves the blame.
