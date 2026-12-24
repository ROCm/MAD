# Step 7 case: deterministic, value-dependent fault in a compiled kernel

Read from `step7-rootcause.md` track (a) when 5N reduced a Triton / Inductor kernel to one `tl.*` op (`step5n-compiled.md` C2), or the capture caught an `inductor.*` / `triton.*` op directly.

**A configuration fixes it: diff the code first** -- the module probe named a variant that turns the module
CLEAN (`fixed_by=`: a compiler / backend environment variable, a library variable), or a kernel option the model
passes (block sizes, `num_warps`) changes the verdict. Before reading generated code by hand or searching for the
symptom, one 1-GPU job (~1 min) dumps every kernel the module runs in both configurations and diffs them:

```bash
nd submit --name kdiff --gpus 1 -- exec.sh --gpus 0 -- 'python3 $ND_REPO/scripts/kernel_diff.py <capsule> \
  --a "<bad env, often empty>" --b "<the fixing VAR=V>" [--b-set "<NAME>=<python value of a model_src global>"] \
  [--dynamic (the probe said gated=dynamic)] --out $ND_ART/kdiff'
# KERNEL_DIFF_SIDE side=a ... verdict=WRONG / side=b ... verdict=CLEAN     (the capsule's judge: a = the BAD one)
# KERNEL_DIFF pair=<kernel>|<kernel> only_a=<class>:!+<n>,.. only_b=.. config=<key:a->b> spread=<..>
# KERNEL_DIFF_CTX side=a kernel=<k> class=<c> line=<n> | <before> >> <instruction> << <after>
# KERNEL_DIFF_RESULT=DIFFERS kernel=<k> lead=<class> ... (heuristic) | SAME_CODE | NO_KERNELS
```

Reading it: a class is an instruction's mnemonic with the modifiers that change what it computes (operand
selection / negation, cross-lane, direct-to-LDS) and the minor ones (cache hints, offset width, wait counters);
`!` = the other build never uses it. `lead` is a heuristic: the class whose operation the good build never
uses, weighted toward arithmetic, memory, LDS, barrier and wait classes (`missing:<class>`: a barrier / wait only
the good build has). `spread` = the fraction of instructions whose class count changed: small (< 0.2) and one
pair differing = the fix removed a narrow code-generation choice and the lead is likely the mechanism; large = a
different schedule or tile, where most differences are consequences -- read `KERNEL_DIFF_CAT` (per category) and
diff with a second fixing variant: the class absent from BOTH fixing builds is the stronger lead. `SAME_CODE`:
the fix acts outside the kernels' instructions (launch config, workspace, another kernel). Then prove the lead
causally (experiments 1-3 below on the lead's instruction sequence, read from `pair_<n>/a.s` around the
`KERNEL_DIFF_CTX` line): the bad kernel without that class, or the narrowest option that removes it, CLEAN on the
capsule. The lead plus that proof is the root cause's *where*; a search of the compiler's tracker for that class
on this arch is a check of it, not a substitute.

**Deterministic, value-dependent fault in a compiled (Triton / Inductor) kernel** --
5N already reduced it to one `tl.*` op over a value ladder (`step5n-compiled.md` C2).
One 1-GPU job of ~40 s, four experiments (2026-11-11: root cause in 1 iteration, ~5 min):

0. **Captured directly (no 5N reduction): find the op first**, in the same job --
   `replay_inductor_kernel.py <pt> --dump-source k.py` (or the op capsule's kernel source), then a copy of
   that kernel with one `tl.store` per intermediate on the non-finite output's path, run on one failing
   launch's inputs beside the fp64 twin (`inductor_ref.py`): the first intermediate that turns non-finite
   while the twin's stays finite names the `tl.*` op. Then 1-4 on that op (2026-12-07-4: found by reading
   the generated code instead, ~4 calls and an extra job).

1. **Who emits the sequence**: dump `h.asm["ttgir"]`, `["llir"]`, `["amdgcn"]` of
   the one-op kernel. The TTGIR op (`tt.<op>`) and the LLVM IR that replaces
   it tell Triton's own lowering (target intrinsics + arithmetic, e.g.
   `llvm.amdgcn.<intrinsic>` + an fma chain) from LLVM's legalization (a generic
   `llvm.<op>.f32` call); also read the function's `"denormal-fp-math-f32"` and the
   ISA's `.amdhsa_float_denorm_mode_32` -- whether subnormals reach the instructions.
2. **Where it turns non-finite**: re-run the ISA's instruction sequence one
   `tl.inline_asm_elementwise` per instruction (`"=v,v,..."`, `is_pure=True,
   pack=1`) and store every intermediate for one failing input: the first `inf` /
   `NaN` names the instruction. Jit limits: no Python lists or `float("inf")` inside
   the kernel -- one `tl.store` per intermediate, compare against a finite bound.
3. **Causal**: the same instruction sequence with the mechanism removed (e.g. inputs
   pre-scaled by 2^32 and the result by 2^-16) in the same job as the unchanged one --
   correct vs non-finite on the same inputs.
4. **A correct twin in the same toolchain**: `libdevice.<op>` (ocml) and its ISA show
   what a correct expansion does differently (threshold compare, `v_ldexp_f32`).

The source file of the lowering is a reading aid, not required: the LLVM IR lines are
the *where*. (GitHub was not reachable from this session; the IR was.)
