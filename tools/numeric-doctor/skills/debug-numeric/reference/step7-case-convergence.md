# Step 7 case: a convergence gap -- what the tensor-level evidence says the cause is

Read from `step7-rootcause.md` for a convergence investigation (`step1-converge.md`: no NaN, the run converges
worse than `<REFERENCE>`). The evidence so far is a seeds-wave verdict (`step2-converge.md`), *Locate*'s
`TELEMETRY_RESULT` / `TELEMETRY_HPARAM` and lockstep's module and optimizer checks (`step4-lockstep.md`); this file
says which kind of cause they point at and how to prove it. Ledger the row you take.

| evidence | the cause is | prove it (track (a)) | ROOT_CAUSE.md / card |
|---|---|---|---|
| the seeds wave's `switch=<suspect>` (a source-suspect arm: `step1-converge.md`) | the line the arm disabled: the run's own code computes something REF's configuration does not | the wave already showed it on (gap) and off (`SAME`); write what the line does and why that is wrong (against the library's own behaviour, the formula it replaces, the docstring's premise), with a one-step check where one is cheap (the value it writes, on vs off). No Locate / lockstep / module check | component `model_code` (or `model_config` when a default / flag selects it); location = file:function; fix = the line removed or corrected (`source_patch`), the flag that turns it off as the workaround |
| `MODCHECK_RESULT=WRONG module=<m> result=<out\|grad_in\|grad.*>` | a kernel / library computes `<m>`'s result wrong in A's configuration (float64 runs the same code right) | the module reproducer is the reproducer: replay `WRONG` as is, `CLEAN` with the switch; then the kernel cases -- a Linear's `grad.weight` = its weight-gradient GEMM (`step7-case-gemm.md`), attention -> its backend kernel, a Triton / Inductor kernel (`step7-case-compiled.md`), a TE quantizer -> its source | component = the library; `bug.kernel` / `location.kernel` `<pkg> <function>` (step9-report.md) |
| `MODCHECK_RESULT=NONFINITE module=<m> ... origin=here` (or `COLLCHECK_RESULT=NONFINITE ... origin=output`) | `<m>`'s kernel (or the collective) turns finite inputs into NaN / Inf; float64 does not | as the row above (the collective: the `COLLCHECK_RESULT=WRONG` row); `origin=math`: the formula, `step7-case-model.md`; `origin=input`: not here, go upstream | as the row it follows |
| `MODCHECK_RESULT=WRONG module=optim:<param> result=update` | the optimizer computes the update wrong: its foreach / fused implementation (the check's reference is the same class as a float64 for-loop) | `ND_DIFF_OPTIM=forloop` (the `optimizer` switch) on the model: a seeds wave `SAME` against REF; one step of the class on the saved state (lockstep's `state_<t>.pt`) with `foreach=True` vs `foreach=False` vs `fused=True`, in float64 where it runs: which implementation is off, by how much (`rel` ~ a constant = a wrong factor) | component `pytorch` (or the library that ships the optimizer); location = the implementation function (`adam.py:_multi_tensor_adam`, a fused kernel); workaround: `foreach=False` / `fused=False` |
| `TELEMETRY_HPARAM step=<t> g<i>.<key>:A=..,REF=..` (and an optimizer check `CLEAN`) | the two runs use different hyperparameters from step t: a schedule (warmup, decay), a config value (lr, eps, weight decay, betas), a default that changed between versions | find where A's value comes from: the run script / config (`run_diff.py` on the two configs and command lines), the scheduler's code, the library default (`run_diff.py --collect` versions). Per-factor experiment: A with only that value set to REF's (`REF_ARGS` / a `SETS` arm, `step2-converge.md`) -> `SAME` | component `model_config` (the user's config / script) or the library whose default changed; location = the config line / the scheduler function; fix = the value |
| `GLOBAL ... phase=fwd ... first=<module>` (or `FIRST phase=fwd`) with `MODCHECK` on `<module>` `CLEAN` | `<module>` computes what its code says in both arms, but A's code is a different formula: another implementation path (a `--*-impl` flag, a fused vs plain module, a version), a wrong convention (a normalisation, a rotary layout, a softmax scale) | read `<module>`'s forward in both configurations (the flag or version that selects it; `find_capture_points.py` windows, not whole files); write the two formulas side by side; per-factor experiment: A with REF's path for that module alone -> `SAME`, and back | component `model_code` (or the framework that owns the module); location = the forward that differs; fix = the formula / the path |
| `FIRST` / `CLASS` `phase=bwd` with the module check `CLEAN` on the flagged module | a backward formula (a custom `autograd.Function`, a hand-written backward) differs between the paths -- the float64 recompute differentiates the same forward | as the row above, for the backward: the custom backward vs autograd's gradient of the same forward (`torch.autograd.gradcheck` in float64 on the module's capsule inputs) | as above |
| `GLOBAL ... phase=optim` / `param` with the optimizer check `CLEAN` and no `TELEMETRY_HPARAM` | the update is right for the optimizer's settings, yet the weights move differently: something writes the weights outside the optimizer (an EMA, a hand-written update, weight tying / sharing, gradient clipping of different groups), or the gradients the optimizer reads are not the ones backward wrote (a hook, accumulation not zeroed, loss scaling) | lockstep's per-step state: weights before / after the step vs the optimizer's own update (the optimizer check's records); grep the training loop for writes to parameters or `.grad` between backward and step | component `model_code`; location = the loop line |
| `TELEMETRY_DATA shared=<ranks>` (several ranks) | those ranks read the same batches: the data-parallel sharding (a sampler without the rank, a seed per rank missing) | the data loader / sampler's rank arithmetic in the script; per-factor: the fixed sharding -> `shared` gone and the seeds wave `SAME` | `model_code` / `data`; location = the sampler line |
| `COLLCHECK_RESULT=WRONG ... op=<op> ranks=<r>` on A, `OK` on REF | a collective returns a wrong result on those ranks: protocol / algorithm / transport (RCCL LL, a custom all-reduce, a driver) | `step7-case-collective.md`; the switch (`nccl_proto`, the framework's custom all-reduce off) closes it; R3 for a standalone replay of one call | `rccl` / the framework; fix = the protocol / the library |
| `FIRST` / `CLASS` on the same tensor on EVERY rank, replicas `AGREE`, collectives `OK` | every replica gets the same wrong value: the framework's ordering or scaling around the collective (a gradient drained after its reduce, a sum where a mean is due, a hook) -- no op is wrong | read where that tensor's gradient is reduced and scaled (the framework's overlap / defer options, hooks on it); per-factor: the option off -> the tensor agrees with REF | `framework`; location = the option / the reduce path |
| `GLOBAL ... phase=fwd ... first=<the first module>` (the embedding) on some ranks | those ranks' inputs differ between the arms: data order, sharding or the loader -- not a module | `TELEMETRY_DATA`; the loader | as the data row |
| the seeds wave `DIVERGE` but *Locate* `NONE_ABOVE` and lockstep clean | not in one step's numerics: data (order, shards, duplicates, augmentation), RNG (dropout seeds), or state that builds up (fp8 amax history, optimizer moments over many steps), or a collective (several ranks) | `run_diff.py` on the data / sampler config; a longer *Locate* horizon or a later lockstep window (`LOCKSTEP_FROM`); several ranks: `step4-distributed.md` and the collective check | as found |

**Free-running phases are hints.** A slow fault moves the weights first and the next steps' activations and
gradients after them, so which kind crosses its threshold first depends on sensitivity (2026-12-16: a planted fault
read with the wrong phase free-running, and right in lockstep). Decide the phase in lockstep.

**Each necessary condition gets its own experiment** (`step7-rootcause.md`): the switch / flag / value alone on A
-> the gap closes; undone -> it returns. The seeds wave (`SAME` / `DIVERGE`) is the test on the model; the module
or optimizer replay (`CLEAN` / `WRONG`) the test on the reproducer.

## Step 8

The fix's validation is the convergence path's (`step2-converge.md` *Into the ladder*): the reproducer (module /
optimizer replay `CLEAN`) and the model (A with the fix vs REF, k seeds, `<HORIZON>` steps: `SAME`). A config or
formula fix is a source / config change (`fix.kind` `config_change` / `source_patch`); an optimizer or kernel fault
also gets the switch as a workaround (`library_env`).

**Every candidate in one job each -- never one wave per candidate** (2026-12-17: four fix waves in a row, 37 min of
a 108-min run). List the candidates first (the switch the seeds wave named, the library's own variables for the
kernel family, a pin of the faulty kernel to a sibling, a code change), then:

* **a GEMM pin**: the solution sweep's pin file (`step7-case-gemm.md` *Solution sweep*; its `SOLSWEEP_PIN_CHECK` is
  already the reproducer arm) -- the model arm is `ENV_ARMS='pin=<its SOLSWEEP_WORKAROUND variables>'`; not run in
  step 7? run it now, one job, before any pin by hand;

* **the reproducer, one job**: a loop over the candidates in one `exec.sh`, each its own process (a variable read at
  start-up -- `GPU_MAX_HW_QUEUES`, `HIPBLASLT_*` -- needs its own), the same `--contend` / `--iters`:
  `for c in 'A=' 'hwq=GPU_MAX_HW_QUEUES=1' ...; do env ${c#*=} python3 $ND_REPO/scripts/modcheck_replay.py <capsule>
  --contend side-stream --iters 300 | sed "s/^/[${c%%=*}] /" | tail -1; done` -- `bad=` per candidate, stock first;
* **the model, one seeds wave**: `ARMS='A REF'` + `ENV_ARMS='<name>=<VAR=V ...>;...'` (variables),
  `ARGS_ARMS` (flags), `CMD_ARMS` (a patched copy) -- every candidate an arm, `curve_compare` names those that close
  the gap (`CONVERGE_ARM name=<c> ... vs_a=DIVERGE`), k seeds, `<HORIZON>` steps.

Ship the best one that closes both (fewest side effects: a narrow pin over a global variable over an image change;
say what the others cost -- a slower path, a less accurate library). `step8-fix.md` is needed only to build a
patched library or kernel (`fix.kind` `source_patch` / `binary_patch` of a library); a variable, pin or config fix
is packaged with `make_fix_validate.py` as its header says.
