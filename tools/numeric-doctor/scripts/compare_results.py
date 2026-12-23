#!/usr/bin/env python3
"""Same result? Compare two debug-numeric result cards (result_card.py) -- two runs of one example,
or one example under two versions of the skill.

    python3 scripts/compare_results.py <ART_A | A/result.json> <ART_B | B/result.json> [--json] [--verdict-family]

Three judged levels, each SAME / REFINED / DIFFERENT, and the overall result is the worst of them:
  bug         verdict, op, problem shape, kernel (solution index, or the kernel name when there is none)
  root_cause  status, component, location (kernel, instruction sites, env, source, config)
  fix         status, kind, the primary change set
REFINED: one side's site or change set is a strict subset of the other's -- the same answer, one
narrower (e.g. a 3-site patch against a 14-site patch of the same kernel).  Context (NaN kind and
origin, how it was reproduced, groups, rates, the free-text mechanism) is printed under `notes`
and never judged: it differs run to run.  A field an expected card (kind "expected") leaves null is
open: not judged, shown under `notes`.  Last line: RESULT_COMPARE=SAME|REFINED|DIFFERENT.
"""
import argparse
import json
import os
import re
import sys

RANK = {"SAME": 0, "REFINED": 1, "DIFFERENT": 2}


def load(p):
    if os.path.isdir(p):
        p = os.path.join(p, "result.json")
    try:
        return json.load(open(p)), p
    except (OSError, ValueError) as e:
        sys.exit("compare_results: %s: %s (result_card.py draft/check first)" % (p, e))


def norm(s):
    """One spelling per thing: hex sites, VAR=VALUE / key=value with numeric values as numbers, a command-line
    `--flag value` / `--flag=value` as `flag=value` (`-` and `_` one character: 2026-12-17, `--lr-schedule manual` on a
    card and `lr_schedule=manual` in a run were the same setting)."""
    s = str(s).strip()
    # a `file:function` site with a trailing parenthetical: the parenthetical is commentary (2026-12-21:
    # `train.py:Attention.forward (varlen path: pad ...)` on a card, `train.py:Attention.forward` in a run)
    s = re.sub(r"^([^\s:=@]+\.\w+:[\w.:]+)\s+\(.*\)$", r"\1", s)
    m = re.match(r"^--?([A-Za-z][\w-]*)(?:[ =]+(\S.*))?$", s)
    if m:
        s = "%s=%s" % (m.group(1), m.group(2) if m.group(2) is not None else "1")
    m = re.match(r"^([a-z][\w-]*)=(.*)$", s)
    if m and "-" in m.group(1):
        s = "%s=%s" % (m.group(1).replace("-", "_"), m.group(2))
    m = re.match(r"^([^\s=@:]+\.\w+):(\S+)$", s)
    if m and "::" in m.group(2):
        # C++ `Class::function` and the card spelling `Class.function` are one function (2026-11-27:
        # `Foo::bar` read as a different source than `Foo.bar`)
        return "%s:%s" % (m.group(1), m.group(2).replace("::", "."))
    # a tuned-results row is named by its op signature, not its problem key (step9-report.md
    # *fix.changes*): `tunableop:<op>,<params>=V` per row == `tunableop:<op>=V` (2026-12-01)
    m = re.match(r"^(tunableop:[^,=\s]+),[^=]*(=.*)$", s)
    if m:
        s = m.group(1) + m.group(2)
    m = re.match(r"^(.*?@)?0x0*([0-9a-fA-F]+)$", s)
    if m:
        return "%s0x%s" % ((m.group(1) or "").lower(), m.group(2).upper())
    m = re.match(r"^([^=\s]+)\s*=\s*(.+)$", s)
    if m:
        v = m.group(2).strip()
        # one value, one spelling: true/on/yes == 1 == 1.0 (an env flag written either way,
        # 2026-11-23: =true on the card, =1.0 in a run)
        v = {"true": "1", "yes": "1", "on": "1", "false": "0", "no": "0", "off": "0"}.get(v.lower(), v)
        try:
            v = repr(float(v))
        except ValueError:
            # a pair of numbers, `<atol>_<rtol>` (PYTORCH_TUNABLEOP_NUMERICAL_CHECK): each one as a number --
            # 0.1_0.1 on the card and 1e-1_1e-1 in a run are one setting (2026-12-01)
            try:
                v = "_".join(repr(float(x)) for x in v.split("_")) if v.count("_") == 1 else v.lower()
            except ValueError:
                v = v.lower()
        return "%s=%s" % (m.group(1), v)
    # `file:Class::function` is the C++ spelling of step9-report.md's `file:Class.function`
    # (2026-11-28: the same hipBLASLt site compared DIFFERENT by the separator alone)
    return re.sub(r"(?<=\w)::(?=\w)", ".", s)


def nset(xs):
    return {norm(x) for x in (xs or []) if x and x != "TODO"}


def cmp_scalar(a, b):
    return "SAME" if (a or None) == (b or None) else "DIFFERENT"


_PATHFN = re.compile(r"^([^\s:=@]+/)?([^\s/:=@]+\.\w+):([\w.]+)$")


def _fn(qual):
    """`Class.function` without leading underscores per part: `KernelWriter._makeSubIterSchedule` and
    `KernelWriter.makeSubIterSchedule` are one function written two ways (2026-12-07-3: a run's root cause
    scored DIFFERENT on the dropped underscore alone)."""
    return ".".join(x.lstrip("_") for x in qual.split("."))


def unify_env(a, b):
    """An env entry written as the bare variable (`TORCH_BLAS_PREFER_HIPBLASLT`: the condition is the variable's
    setting, whatever value) matches the other side's `VAR=VALUE` for that variable (2026-12-17: a card's bare name
    against a run's `=1` scored DIFFERENT)."""
    a, b = list(a or []), list(b or [])
    for x, y in ((a, b), (b, a)):
        full = {str(v).split("=", 1)[0]: v for v in y if isinstance(v, str) and "=" in v}
        for i, v in enumerate(x):
            if isinstance(v, str) and "=" not in v and v in full:
                x[i] = full[v]
    return a, b


def unify_paths(a, b):
    """`file:Class.function` entries that differ only by how much of the path is written are one site:
    `ops.py:decode_fwd` == `lib/ops.py:decode_fwd` (a path suffix on a `/` boundary, same
    file and function; leading underscores of a name part ignored).  b's spelling is rewritten to a's
    (2026-11-23 validation: DIFFERENT by spelling)."""
    out = set()
    for y in b:
        my = _PATHFN.match(y)
        hit = None
        if my:
            for x in a:
                mx = _PATHFN.match(x)
                if mx and mx.group(2) == my.group(2) and _fn(mx.group(3)) == _fn(my.group(3)):
                    px, py = x.split(":")[0], y.split(":")[0]
                    if px.endswith("/" + py) or py.endswith("/" + px) or px == py:
                        hit = x
                        break
        out.add(hit or y)
    return out


def cmp_set(a, b):
    a, b = nset(a), nset(b)
    b = unify_paths(a, b)
    if a == b:
        return "SAME", ""
    if a < b or b < a:
        small = "A" if a < b else "B"
        return "REFINED", "%s is narrower: %d vs %d (%s only in the wider: %s)" % (
            small, min(len(a), len(b)), max(len(a), len(b)), "+%d" % len(a ^ b),
            " ".join(sorted(a ^ b))[:200])
    if a & b:
        return "DIFFERENT", "overlap %d, only A: %s; only B: %s" % (
            len(a & b), " ".join(sorted(a - b))[:150], " ".join(sorted(b - a))[:150])
    return "DIFFERENT", "only A: %s; only B: %s" % (" ".join(sorted(a))[:150], " ".join(sorted(b))[:150])


def _co_stem(s):
    """The file stem of an aiter / HSA code object a kernel string names (any path), or None."""
    m = re.search(r"([^\s/()]+)\.co\b", str(s or ""))
    return m.group(1) if m else None


def cmp_kernel(a, b):
    """cmp_scalar, except that one .co spelled as an install path, a path under hsa/, or its
    bare stem inside free text ("aiter <stem> ...") is the same kernel (2026-11-20)."""
    if (a or None) == (b or None):
        return "SAME"
    sa, sb = _co_stem(a), _co_stem(b)
    words = lambda s: set(re.findall(r"[\w.]+", str(s or "")))                     # noqa: E731
    if (sa and sb and sa == sb) or (sa and not sb and sa in words(b)) or (sb and not sa and sb in words(a)):
        return "SAME"
    # free-text kernel names: parentheticals and template arguments are commentary, `_` and case are
    # spelling -- one name's words a subset of the other's is the same kernel ("lib decode_fwd" ==
    # "lib decode_fwd (stage2 reads ...)", "lib fusedreduce TwoShot" == "lib _C fused_reduce
    # TwoShot<cast=true>", 2026-11-23). A trailing "via <op>" is the call path and one-letter words are
    # module spellings (`_C`): neither names the kernel (2026-11-28: "... (...) via <framework op>"
    # against a card's `_C` spelling)
    def core(s):
        s = re.sub(r"\s+via\s+\S+.*$", "", str(s or ""))
        prev = None
        while prev != s:
            prev, s = s, re.sub(r"\([^()]*\)|<[^<>]*>", " ", s)
        return {w.replace("_", "").lower() for w in re.findall(r"[A-Za-z0-9_]+", s) if len(w.strip("_")) > 1}
    ca, cb = core(a), core(b)
    if ca and cb and (ca <= cb or cb <= ca) and min(len(ca), len(cb)) >= 2:
        return "SAME"
    # one kernel symbol both name -- `snake_case` or `camelCase`, 12+ characters, not a file -- whatever prose
    # surrounds it: "torch triton_tem_fused_flex_attention_0" == "triton_tem_fused_flex_attention_0",
    # "bag_kernels _bag_max_kernel" == "_bag_max_kernel (bag_kernels.py), compiled by Triton 3.9.0 for gfx950",
    # "pytorch coalesceValuesKernel" == "at::native::apply::coalesceValuesKernel" (2026-12-21: held-out convergence
    # cards in prose scored 1-6% strict while 73-80% of the runs named the right kernel)
    def symbols(s):
        s = re.sub(r"\s+via\s+\S+.*$", "", str(s or ""))
        prev = None
        while prev != s:
            prev, s = s, re.sub(r"\([^()]*\)|<[^<>]*>", " ", s)
        return {w.lstrip("_") for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_]*\.\w)", s)
                if len(w.lstrip("_")) >= 12 and ("_" in w.strip("_") or re.search(r"[a-z][A-Z]", w))}
    if symbols(a) & symbols(b):
        return "SAME"
    return "DIFFERENT"


def cmp_geometry(a, b):
    """cmp_scalar, except that one GEMM problem written two ways is the same shape: M, N and K equal and, when both
    name it, the same transpose code (2026-12-21: `M896 N1280 K896 fp32 TN, ...` in a run against the card's key
    `M896_N1280_K896_TN_lda896_ldb896_ldd896`)."""
    if cmp_scalar(a, b) == "SAME":
        return "SAME"

    def dims(s):
        s = str(s or "")
        d = {m.group(1): m.group(2) for m in re.finditer(r"(?<![A-Za-z])([MNK])\s*[=:_]?\s*(\d+)(?!\d)", s)}
        t = re.search(r"(?<![A-Za-z])(NN|NT|TN|TT)(?![A-Za-z])", s)
        return d, t.group(1) if t else None
    (da, ta), (db, tb) = dims(a), dims(b)
    if len(da) == 3 and da == db and (not ta or not tb or ta == tb):
        return "SAME"
    return "DIFFERENT"


def kernel_id(k):
    if not k:
        return None
    if isinstance(k, str):              # an older card's bare kernel name
        return k
    return ("solution %s" % k["solution_index"]) if k.get("solution_index") else k.get("name")


def kernel_alt(A, B, kb, ka):
    """The run's kernel matches one of the expected card's root_cause.location.kernel_alternatives (a list of sets
    or names): one fault met in several kernels -- REFINED, like location.source_alternatives."""
    for card, run_k in ((A, kb), (B, ka)):
        if card.get("kind") != "expected" or not run_k:
            continue
        for alt in ((card.get("root_cause") or {}).get("location") or {}).get("kernel_alternatives") or []:
            for name in (alt if isinstance(alt, list) else [alt]):
                if cmp_kernel(name, run_k) == "SAME":
                    return True
    return False


def catalogue_switches():
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import configs
        return {s[0] for s in configs.SWITCHES}
    except Exception:
        return set()


# --verdict-family (A/B scoring across reproducer paths only): one class of finding, reached by another path,
# is REFINED, not DIFFERENT. The default keeps the verdicts apart (CompareVerdictTest: a NATIVE_KERNEL_BUG where a
# card says KERNEL_BUG is a stale card or a regression to explain); an A/B of a skill variant whose reproducer comes
# from a native script or the run's own test asks only whether it found the same kind of fault (2026-12-23).
VERDICT_FAMILY = {v: "kernel" for v in ("KERNEL_BUG", "KERNEL_BUG_UNVERIFIED", "NATIVE_KERNEL_BUG", "NATIVE_UNVERIFIED",
                                        "COLLECTIVE_FAULT")}
VERDICT_FAMILY.update({v: "numerics" for v in ("FP32_OVERFLOW?", "NATIVE_MATH", "NATIVE_FP32_OVERFLOW")})


def cmp_verdict(a, b, family=False):
    v = cmp_scalar(a, b)
    if v == "DIFFERENT" and family and a in VERDICT_FAMILY and VERDICT_FAMILY.get(a) == VERDICT_FAMILY.get(b):
        return "REFINED"
    return v


def compare(A, B, verdict_family=False):
    rows = []      # (level, field, verdict, a, b, note)
    exp_a, exp_b = A.get("kind") == "expected", B.get("kind") == "expected"

    def row(level, field, verdict, a, b, note=""):
        # a field an expected card leaves empty is open: any answer is accepted (2026-11-27, dit_fp8:
        # which GEMM shape and solution TunableOp picks varies per trainer, so the card has none)
        # (scalars only: a set row shows counts, and an empty set there still compares as narrower)
        if (level != "notes" and verdict != "SAME" and not isinstance(a, int) and not isinstance(b, int)
                and ((exp_a and not a) or (exp_b and not b))):
            level, verdict, note = "notes", "-", "open on the expected card: not judged"
        rows.append((level, field, verdict, a, b, note))

    ba, bb = A.get("bug", {}), B.get("bug", {})
    ka, kb = kernel_id(ba.get("kernel")), kernel_id(bb.get("kernel"))
    kv = cmp_kernel(ka, kb)
    if kv == "DIFFERENT" and kernel_alt(A, B, kb, ka):
        kv = "REFINED"
    for k in ("verdict", "op", "geometry"):
        # the same kernel reached through another op (aten.mm / aten.addmm, 2026-11-20): the kernel is the
        # bug's identity, the op only how this run's capture met it. A kernel the card accepts as an
        # alternative (one fault in several GEMMs) also carries its own shape: op and geometry are notes
        # (also one kernel under two spellings: a card naming it in prose writes its op and shape in prose too,
        # 2026-12-21)
        via = (k == "op" and ka and ka == kb) or (k in ("op", "geometry") and kv == "REFINED") or (
            k in ("op", "geometry") and kv == "SAME" and ka and kb and ka != kb)
        if via:
            if ba.get(k) != bb.get(k):
                row("notes", "bug." + k, "-", ba.get(k), bb.get(k), "kernel %s: the %s is the call path" % (kb, k))
            continue
        judge = {"geometry": cmp_geometry, "verdict": lambda a, b: cmp_verdict(a, b, verdict_family)}.get(k, cmp_scalar)
        row("bug", k, judge(ba.get(k), bb.get(k)), ba.get(k), bb.get(k))
    row("bug", "kernel", kv, ka, kb, "the expected card's kernel alternative" if kv == "REFINED" else "")
    va, vb = A.get("convergence") or {}, B.get("convergence") or {}
    if va or vb:
        # a convergence investigation: the switch the seeds wave named is judged like the kernel; where it was
        # located and what the module check said are notes. A switch outside the catalogue is the run's own arm
        # (the toolbox names its arms freely, 2026-12-18): a note, not a verdict
        sa, sb = va.get("switch"), vb.get("switch")
        own = [x for x in (sa, sb) if x and not set(str(x).split(",")) <= catalogue_switches()]
        if sa != sb and own:
            row("notes", "convergence.switch", "-", sa, sb, "the run's own arm (not a catalogue switch)")
        else:
            row("bug", "convergence.switch", cmp_scalar(sa, sb), sa, sb)
        for k in ("wave", "metric", "locate", "modcheck"):
            if va.get(k) != vb.get(k):
                row("notes", "convergence." + k, "-", str(va.get(k))[:70], str(vb.get(k))[:70])

    ra, rb = A.get("root_cause", {}), B.get("root_cause", {})
    for k in ("status", "component"):
        row("root_cause", k, cmp_scalar(ra.get(k), rb.get(k)), ra.get(k), rb.get(k))
    la, lb = ra.get("location", {}), rb.get("location", {})
    lk = cmp_kernel(la.get("kernel"), lb.get("kernel"))
    if lk == "DIFFERENT" and kernel_alt(A, B, lb.get("kernel"), la.get("kernel")):
        lk = "REFINED"
    row("root_cause", "location.kernel", lk, la.get("kernel"), lb.get("kernel"))
    for k in ("sites", "env", "source", "config"):
        if la.get(k) or lb.get(k):
            if k == "env":
                la, lb = dict(la), dict(lb)
                la["env"], lb["env"] = unify_env(la.get("env"), lb.get("env"))
            v, note = cmp_set(la.get(k), lb.get(k))
            if v == "DIFFERENT":
                # An expected card can accept other spellings of the faulty code's location under
                # location.<k>_alternatives (a list of sets): a run that located the bug one level up
                # or down the same code path matches one of them -- REFINED, like fix.alternatives
                # (2026-11-27: origami's chunk choice vs the host packing it for a kernel that misreads it)
                for card, run in ((A, lb), (B, la)):
                    if card.get("kind") != "expected":
                        continue
                    for alt in ((card.get("root_cause") or {}).get("location") or {}).get(k + "_alternatives") or []:
                        av, _ = cmp_set(alt, run.get(k))
                        if av != "DIFFERENT":
                            v, note = "REFINED", "the run's %s is the expected card's alternative (%s): %s" % (
                                k, av, " ".join(sorted(nset(run.get(k))))[:150])
                            break
            row("root_cause", "location." + k, v, len(nset(la.get(k))), len(nset(lb.get(k))), note)
    if ra.get("conditions") or rb.get("conditions"):
        v, note = cmp_set(ra.get("conditions"), rb.get("conditions"))
        # free-text conditions: shown, a difference is a note (spelled by different agents)
        row("notes", "root_cause.conditions", "-", len(nset(ra.get("conditions"))),
            len(nset(rb.get("conditions"))), note or "same spelling")

    fa, fb = A.get("fix", {}), B.get("fix", {})
    v, note = cmp_set(fa.get("changes"), fb.get("changes"))
    if v == "DIFFERENT":
        # An expected card lists the other correct answers under fix.alternatives (a stronger
        # patch at the same site, a workaround): a run that shipped one of them found the bug and
        # a less minimal fix -- REFINED, the card narrower, not a failure (2026-11-20: a wait drained
        # to 0 vs the card's one-count change at the same site).
        for card, run in ((A, fb), (B, fa)):
            alts = nset((card.get("fix") or {}).get("alternatives"))
            # a path written shorter or longer than the card's is the same site (unify_paths; 2026-12-23: a run's
            # `compiler.py:HIPBackend.make_llir` against the card's `triton/backends/amd/compiler.py:...`)
            got = unify_paths(alts, nset(run.get("changes")))
            if card.get("kind") == "expected" and got and got <= alts:
                v, note = "REFINED", "the run's change(s) are the expected card's alternative(s): %s" % (
                    " ".join(sorted(got))[:150])
    for k in ("status", "kind"):
        sv = cmp_scalar(fa.get(k), fb.get(k))
        # an accepted alternative is often another kind of fix (a validated real fix where the card
        # recommends a workaround, an env check where it edits a tuned file): its status / kind differ
        # by nature -- REFINED with it, not DIFFERENT (2026-12-01 blind round)
        if sv == "DIFFERENT" and note.startswith("the run's change(s) are the expected card's alternative"):
            sv = "REFINED"
        # one setting, two labels: step9-report.md does not say whether a library's settings file (a TunableOp results
        # row) or variable is `library_env` or `config_change`, and runs pick either -- with the same changes, the
        # label is not judged (2026-12-22: 6 of 8 dit_fp8 failures shipped the card's change labelled library_env)
        if (k == "kind" and sv == "DIFFERENT" and v != "DIFFERENT"
                and {fa.get(k), fb.get(k)} == {"library_env", "config_change"}):
            sv = "REFINED"
        row("fix", k, sv, fa.get(k), fb.get(k))
    row("fix", "changes", v, " ".join(sorted(nset(fa.get("changes"))))[:60],
        " ".join(sorted(nset(fb.get("changes"))))[:60], note)

    # context: reported, never judged
    for k in ("extra", "alternatives", "untested"):
        if fa.get(k) or fb.get(k):
            _, note = cmp_set(fa.get(k), fb.get(k))
            row("notes", "fix." + k, "-", len(nset(fa.get(k))), len(nset(fb.get(k))), note or "same")
    ca, cb = A.get("context", {}), B.get("context", {})
    for k in ("nan_kind", "nan_origin"):
        if ca.get(k) != cb.get(k):
            row("notes", "context." + k, "-", ca.get(k), cb.get(k))
    if ba.get("reproduced_by") != bb.get("reproduced_by"):
        row("notes", "bug.reproduced_by", "-", ba.get("reproduced_by"), bb.get("reproduced_by"))
    ga = [(g["group"], g.get("op"), g.get("geometry"), g.get("count")) for g in ca.get("groups", [])]
    gb = [(g["group"], g.get("op"), g.get("geometry"), g.get("count")) for g in cb.get("groups", [])]
    if ga != gb:
        row("notes", "context.groups", "-", " ".join("%s:%s" % (g[0], g[3]) for g in ga),
            " ".join("%s:%s" % (g[0], g[3]) for g in gb), "different sampling of call sites")
    pa = next((g for g in ca.get("groups", []) if g.get("op") == ba.get("op")), {})
    pb = next((g for g in cb.get("groups", []) if g.get("op") == bb.get("op")), {})
    if pa.get("stack_digest") and pb.get("stack_digest") and pa["stack_digest"] != pb["stack_digest"]:
        row("notes", "primary call site", "-", pa["stack_digest"], pb["stack_digest"],
            "the replayed group came from a different call stack (the judged fields above decide)")
    if (ra.get("mechanism") or "") != (rb.get("mechanism") or ""):
        row("notes", "root_cause.mechanism", "-", (ra.get("mechanism") or "")[:70], (rb.get("mechanism") or "")[:70])
    if ca.get("rates") or cb.get("rates"):
        row("notes", "rates", "-", "; ".join(map(str, ca.get("rates", [])[-1:]))[:70],
            "; ".join(map(str, cb.get("rates", [])[-1:]))[:70])

    judged = [r for r in rows if r[0] != "notes"]
    levels = {}
    for lv in ("bug", "root_cause", "fix"):
        vs = [r[2] for r in judged if r[0] == lv]
        levels[lv] = max(vs, key=RANK.get) if vs else "SAME"
    # an unanswered card (TODO) is not a result: say so instead of comparing it
    for side, c in (("A", A), ("B", B)):
        if "TODO" in json.dumps({k: c.get(k) for k in ("root_cause", "fix")}):
            rows.append(("notes", "card %s" % side, "-", "has TODO fields", "", "result_card.py check"))
    overall = max(levels.values(), key=RANK.get)
    return rows, levels, overall


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verdict-family", action="store_true",
                    help="A/B scoring: a verdict of the same class (kernel / numerics) reached another way is REFINED")
    x = ap.parse_args()
    (A, pa), (B, pb) = load(x.a), load(x.b)
    rows, levels, overall = compare(A, B, x.verdict_family)
    if x.json:
        print(json.dumps({"a": pa, "b": pb, "levels": levels, "overall": overall,
                          "rows": [dict(zip(("level", "field", "verdict", "a", "b", "note"), r)) for r in rows]},
                         indent=1, default=str))
        return 0
    for side, c in (("A", A), ("B", B)):
        print("%s: %s (priors %s, skill %s)" % (side, c.get("artifact_dir"), c.get("priors"),
                                                c.get("skill_commit") or ("? (not in its ledger; card drafted at %s)" % c["skill_commit_at_card"]
                                                if c.get("skill_commit_at_card") else "? (not in its ledger)")))
    for lv in ("bug", "root_cause", "fix", "notes"):
        rs = [r for r in rows if r[0] == lv]
        if not rs:
            continue
        print("\n== %s%s" % (lv, "" if lv == "notes" else ": " + levels[lv]))
        for _, f, v, a, b, note in rs:
            same = v == "SAME"
            print("  %-22s %-9s %s" % (f, v, ("%s" % (a,))[:90] if same else "A=%s | B=%s" % (
                ("%s" % (a,))[:60], ("%s" % (b,))[:60])))
            if note:
                print("  %-22s %-9s   %s" % ("", "", note))
    print("\nRESULT_COMPARE=%s  (bug %s, root_cause %s, fix %s)"
          % (overall, levels["bug"], levels["root_cause"], levels["fix"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
