# debug-numeric step 8: a workaround for a broken Triton op that Inductor emits -- rewrite the text Inductor
# generates for one aten-level op, e.g. torch.exp -> libdevice.exp instead of tl_math.exp (fast math).
#
#   PYTHONPATH=<REPO_ROOT>/scripts/inductor_override \
#   NAN_FIX_INDUCTOR_OVERRIDES='exp:tl_math.exp(=libdevice.exp(' python3 train.py ...
#
# NAN_FIX_INDUCTOR_OVERRIDES: comma-separated <TritonOverrides method>:<old text>=<new text> (a new item starts
# at a comma followed by `<method>:`, so a replacement may hold commas); each method's
# generated string has its first <old> replaced by <new>.  Loaded at interpreter start (sitecustomize), so
# neither the model nor torch is edited; prints one `[fix] ...` marker line per override (grep it from every
# trial: a dropped PYTHONPATH reads as a clean pass).  Private Inductor API (torch 2.10
# torch._inductor.codegen.triton.TritonOverrides): re-check after a torch upgrade.  Check the generated code
# too: TORCH_LOGS=output_code shows <new> and no <old>.  An override that fails to install, or whose <old>
# is absent from a text Inductor generates that is not already <new> (a misspelling, a changed expansion),
# stops the process (NAN_FIX_INDUCTOR_OVERRIDES_STRICT=0: warn once and continue stock).  The value is taken
# verbatim: no quotes around it unless a shell (or wave.sh's env field) strips them.
import os
import sys

import re as _re
_spec = os.environ.get("NAN_FIX_INDUCTOR_OVERRIDES", "")
_strict = os.environ.get("NAN_FIX_INDUCTOR_OVERRIDES_STRICT", "1") != "0"
if _spec:
    try:
        from torch._inductor.codegen import triton as _t

        def _make(name, orig, old, new):
            warned = []

            def op(*args, **kwargs):
                text = orig(*args, **kwargs)
                if old in text:
                    return text.replace(old, new, 1)
                # already the fixed form: torch 2.10 emits libdevice.exp unless config.use_fast_math
                if new in text:
                    return text
                msg = f"[fix] inductor {name}: {old!r} not in the generated {text!r} -- this call runs stock"
                if _strict:
                    raise RuntimeError(msg + " (NAN_FIX_INDUCTOR_OVERRIDES_STRICT=0 to continue)")
                if not warned:
                    print(msg, file=sys.stderr, flush=True)
                    warned.append(1)
                return text
            return op

        # an item starts at a comma followed by `<method>:` -- a comma inside a replacement stays (inductor_fix_values.py)
        for item in filter(None, (x.strip() for x in _re.split(r",(?=\s*[A-Za-z_]\w*:)", _spec))):
            name, sub = item.split(":", 1)
            old, new = sub.split("=", 1)
            orig = getattr(_t.TritonOverrides, name)
            setattr(_t.TritonOverrides, name, staticmethod(_make(name, orig, old, new)))
            print(f"[fix] inductor {name}: {old} -> {new}", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[fix] inductor override NOT applied ({_spec}): {e!r}", file=sys.stderr, flush=True)
        # A fix that silently does not load runs the model stock and reads as "the fix fails" (2026-11-23: a
        # quoted value, five A/B trials void).  Stop the process instead -- the trial scores ERROR, not a
        # verdict.  NAN_FIX_INDUCTOR_OVERRIDES_STRICT=0 keeps the old warn-and-continue.
        if _strict:
            raise SystemExit(f"[fix] stopping: the requested inductor override did not apply ({e!r})")
