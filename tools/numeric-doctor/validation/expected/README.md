# Expected results of the examples

One result card per example under `examples/`: what a correct debug-numeric run finds -- the bug
(verdict, kernel, shape), the root cause and the fix -- in the `result.json` format of
`scripts/result_card.py`. Compare a new run against it:

    python3 scripts/compare_results.py validation/expected/<example>.json artifacts/<run>

`RESULT_COMPARE=SAME` is a pass. `REFINED` names the narrower side: the expected card narrower = the
run found the right thing but a less minimal answer (e.g. deepseek_mla_decode_wrong shipping
`vmcnt0@0x2848` where the card has the minimal `vmcnt(18)@0x2848`); the run narrower = a better answer than this card --
update the card. `DIFFERENT` is a failure to explain. Rates, hosts, call sites and the mechanism's
wording are printed as notes and never judged.

These are the answers: they live outside `examples/` on purpose. The skill never reads this
directory, and a `PRIORS=none` run must not be pointed at it (step1-ask.md Q7).

`deepseek_mla_decode_wrong.json` (no NaN: wrong finite values) was added from two blind `PRIORS=none`
runs. Its `fix.alternatives` are accepted answers: a run that ships one of them compares
`REFINED` (`vmcnt0@0x2848` where the card has the minimal `vmcnt(18)@0x2848`). An alternative may be
another kind of fix, so a run that ships one compares `REFINED` on `fix.status` / `fix.kind` too (2026-12-01:
a validated Triton real fix where the card recommends an Inductor override). Env values are compared as
numbers, `<atol>_<rtol>` pairs element by element (`0.1_0.1` == `1e-1_1e-1`).

`dit_fp8_train_nan.json` is a blind `PRIORS=none` run's card (2026-11-27, `PRIORS=none`); it replaced a provisional
card drafted from the example's own investigation. Its primary fix is the targeted one (the mixed-fp8 TunableOp rows set
to `Default`); `PYTORCH_TUNABLEOP_ENABLED=0` and the tuning-time numerical check are accepted alternatives. Which GEMM
shape and hipBLASLt solution TunableOp picks varies per trainer, so `bug.geometry`, `bug.kernel` and
`root_cause.location.kernel` are null: a field an expected card leaves null is open, and `compare_results.py` prints it
under `notes` without judging it.

## Reading the fix level

`compare_results.py` judges three levels (bug, root cause, fix); the overall result is the worst one, and the fix level
compares only the run's **primary** change set with the card's `fix.status` / `fix.alternatives`. A run recommends one
valid fix among several and the choice varies between runs of the same example, so a `DIFFERENT` that is on the `fix`
level alone needs reading before it is called a regression: open the run's `fix/` and see whether it validated.

* `dit_fp8_train_nan`: root cause SAME; bug DIFFERENT when the run's verdict is `KERNEL_BUG_UNVERIFIED` (`_scaled_mm`
  has no reference computation to judge against, so the replay cannot say `KERNEL_BUG`), and fix DIFFERENT when the same
  change to the tuned-results rows is written differently (the run names a results file with those rows set to `Default`).
  A proposed card edit: accept `KERNEL_BUG_UNVERIFIED` for this verdict, and list that spelling.

A card edit is always proposed to the user and never applied by a validation run.
