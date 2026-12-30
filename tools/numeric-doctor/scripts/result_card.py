#!/usr/bin/env python3
"""debug-numeric step 9: the investigation's result as data -- <ARTIFACT_DIR>/result.json.

    python3 scripts/result_card.py draft <ARTIFACT_DIR>     # facts from disk, TODO for the rest
    python3 scripts/result_card.py check <ARTIFACT_DIR>     # no TODO left, every enum valid
    python3 scripts/result_card.py escalate <ARTIFACT_DIR>  # stopped early? re-run steps 7-8 at higher effort
    python3 scripts/compare_results.py <ART_A> <ART_B>      # same result? (two runs, two skill versions)

report.md is prose: two runs of the same example could not be told apart from it -- the root
cause and fix live in ROOT_CAUSE.md / fix/README.md as free text, and hosts, job ids, hit counts
and the call site G1 happened to capture differ on every run (2026-11-20: a 3-site and a 14-site
patch of the same kernel were visible only in quoted ledger lines).  The card holds what makes
two results the same or not, in fixed spellings:

  bug       the op, its problem shape, the kernel (hipBLASLt solution index + name, or the
            Inductor kernel), the verdict, how it was reproduced                    [from disk]
  root_cause status, component, location (kernel / instruction sites / env / source /
            config), the necessary conditions, one line of mechanism, the defence     [the agent]
  fix       status, kind, the primary change set, extra defence, validation numbers  [the agent]
  context   NaN kind and origin, priors, rates, groups, call sites -- reported by the compare,
            never judged (they differ run to run)                                     [from disk]

`draft` fills every fact it can find and writes "TODO" where judgement is needed; it keeps the
agent's answers of an existing result.json (re-run it after a late step: the facts refresh).
Spellings the compare relies on (step9-report.md *Result card*):
  sites     instruction addresses, hex: "0x1A2C" (case and leading zeros are normalised)
  env       "VAR=VALUE";  config "key=value" (numbers compare as numbers: 1e-06 == 1e-6)
  source    "file.py:function" -- no line numbers (they move between versions)
  changes   what the fix sets, in those same spellings: a site list for a binary patch
            ("lgkmcnt0@0x1A2C"; a hand edit of an instruction as the instruction it becomes:
            "lgkmcnt(1)@0x1A2C"), "VAR=VALUE", "key=value", or "file.py:function" for a source edit
"""
import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TODO = "TODO"
SCHEMA = 1
ENUMS = {
    ("root_cause", "status"): {"FOUND", "NO_ROOT_CAUSE", "SKIPPED"},
    ("root_cause", "component"): {"hipblaslt", "rocblas", "triton", "inductor", "aiter", "ck", "miopen",
                                  "transformer_engine",
                                  "rccl", "pytorch", "framework", "model_code", "model_config", "data",
                                  "hardware", "unknown"},
    ("fix", "status"): {"FIX", "WORKAROUND", "NO_FIX", "SKIPPED"},
    ("fix", "kind"): {"binary_patch", "library_env", "compiler_override", "source_patch", "config_change",
                      "input_validation", "none"},
}
AGENT_FIELDS = {
    "root_cause": {"status": TODO, "component": TODO, "mechanism": TODO, "defence": TODO,
                   "location": {"kernel": TODO, "sites": [], "env": [], "source": [], "config": []},
                   "conditions": [TODO]},
    "fix": {"status": TODO, "kind": TODO, "changes": [TODO], "extra": [], "alternatives": [],
            "untested": [], "validated": {"reproducer": TODO, "model": TODO}},
}


def read(p):
    try:
        return open(p, errors="replace").read()
    except OSError:
        return ""


def last(pattern, lines, group=1):
    for l in reversed(lines):
        m = re.search(pattern, l)
        if m:
            return m.group(group)
    return None


def submitted(A, key):
    """KEY's value in <ART>/capture.submit (capture_to_repro.sh writes it shell-escaped), or None."""
    m = re.search(r"^%s=(.*)$" % key, read(os.path.join(A, "capture.submit")) or "", re.M)
    try:
        v = shlex.split(m.group(1)) if m else []
    except ValueError:
        return None
    return v[0] if len(v) == 1 else None


def model_ab_stock(A):
    """step 8's model A/B stock arms, from model_ab.sh's own `AB r<n>_STOCK ...` lines in the job logs:
    the only model rate a run without a control arm has, and prose ledger lines spell it every which way
    (2026-11-27: "stock 30 hits" matched no n/m pattern, a reproducer line was taken instead)."""
    out = []
    for f in sorted(glob.glob(os.path.join(A, "jobs", "model_ab*.out"))):
        for l in open(f, errors="replace"):
            m = re.match(r"AB (r\d+)_STOCK .*?last_step=(\S+) signal=(\d+) spikes=(\d+) hits=(\d+)", l)
            if m:
                out.append("step8 model A/B stock %s (%s): %s hit(s) in %s steps (signal %s, spikes %s)"
                           % (m.group(1), os.path.basename(f), m.group(5), m.group(2), m.group(3), m.group(4)))
    return out


def facts(A):
    """Everything the card can say from the artifact dir alone."""
    led = read(os.path.join(A, "ledger.md")).splitlines()
    f = {"schema": SCHEMA, "artifact_dir": os.path.basename(A.rstrip("/"))}
    # a free-form ledger note "RUN_SCRIPT=x/run.sh; NAN_SIGNAL=..." must not leave the ';' (2026-11-26)
    f["run_script"] = last(r"\bRUN_SCRIPT=([^\s;,]+)", led)
    # the capture job's own value first (capture.submit, shell-escaped): an unquoted ledger line was read up to
    # the first space and gave "Gradient" for 'Gradient norm is not finite|...' (2026-12-05).  A ledger line is
    # a phrase too ("NAN_SIGNAL=Loss is not finite; PRIORS=none" drafted "Loss", 2026-11-28): it runs to the
    # next ';', ' (' or KEY=
    f["nan_signal"] = (submitted(A, "NAN_SIGNAL") or last(r"\bNAN_SIGNAL='([^']*)'", led) or last(
        r"\bNAN_SIGNAL=(?!')(.+?)(?=\s*;|\s+\(|\s+[A-Z][A-Z0-9_]{2,}=|\s*$)", led))
    pr = last(r"\bPRIORS=(use|none)\b", led)
    # no PRIORS= line (a toolbox run has no step 1): the variable that set it (2026-12-22: drafted "use" with
    # NUMERIC_DOCTOR_NO_PRIORS=1 exported)
    f["priors"] = pr or ("none" if any("prior: skipped" in l for l in led)
                         or os.environ.get("NUMERIC_DOCTOR_NO_PRIORS") == "1" else "use")
    # the skill version that RAN (ledger.py records SKILL_COMMIT= at `start step1`); the card's own
    # commit is only when it was drafted -- a re-drafted old run would claim today's skill
    f["skill_commit"] = last(r"\bSKILL_COMMIT=(\w+)", led)
    try:
        f["skill_commit_at_card"] = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                                                   capture_output=True, text=True).stdout.strip() or None
    except OSError:
        f["skill_commit_at_card"] = None

    # the job's own line (ledger tag capture_to_repro), not any note that quotes it: an agent's step-5 note
    # "(CAPTURE_TO_REPRO_RESULT=REPRODUCED)" emptied the bug fields (2026-12-01); older ledgers: any line
    c2r = (last(r"^\S+ \S+\s+capture_to_repro\s+(CAPTURE_TO_REPRO_RESULT=.*)", led)
           or last(r"(CAPTURE_TO_REPRO_RESULT=.*)", led) or "")
    repro = {"result": (re.search(r"CAPTURE_TO_REPRO_RESULT=(\S+)", c2r) or [None, None])[1],
             "group": None, "concurrency": None, "kernel_capsule": None}
    m = re.search(r"CAPTURE_TO_REPRO_RESULT=REPRODUCED (G\d+) concurrency=(\d+)", c2r)
    if m:
        repro["group"], repro["concurrency"] = m.group(1), int(m.group(2))
    # a COLLECTIVE group (synchronous collective: the member ranks' capsules replayed together)
    m = re.search(r"CAPTURE_TO_REPRO_RESULT=REPRODUCED (G\d+) collective ranks=(\d+)", c2r)
    if m:
        repro["group"], repro["collective_ranks"] = m.group(1), int(m.group(2))
        repro["collective_verdict"] = (re.search(r"\b(COLLECTIVE_FAULT|INPUT_NONFINITE|CORRECT)\b", c2r) or [None, None])[1]
        repro["collective_hint"] = (re.search(r"NARROW_INTERMEDIATE\? (\S+)", c2r) or [None, None])[1]
    m = re.search(r"KERNEL_CAPSULE=(\S+).*?\bkernel=(\S+)", c2r)
    if m:
        repro["kernel_capsule"] = {"result": m.group(1), "kernel": m.group(2)}
    proposed = (re.search(r"proposed=(\S+)", c2r) or [None, None])[1]
    native = last(r"(?:VERDICT|verdict) (NATIVE_\w+)", led)

    # groups: op + problem shape are the bug's identity; count and stack are this run's sampling
    groups = []
    gj = {}
    try:
        gj = json.load(open(os.path.join(A, "groups.json")))
    except (OSError, ValueError):
        pass
    pri = [l.split() for l in read(os.path.join(A, "groups_priority.txt")).splitlines() if l.strip()]
    ig = gj.get("groups") or []
    by_rep = {g.get("representative"): g for g in ig}
    for row in pri:
        g = by_rep.get(row[2]) if len(row) > 2 else None
        ident = (g or {}).get("identity", {})
        groups.append({"group": row[0], "count": int(row[1]) if row[1].isdigit() else None,
                       "op": ident.get("op") or (row[3] if len(row) > 3 else None),
                       # "unmapped" (not a GEMM) and "(any: --job)" (a grouping label) are no shape
                       "geometry": (ident.get("geometry_key")
                                    if not re.match(r"unmapped$|\(", ident.get("geometry_key") or "(") else None),
                       "stack_digest": ident.get("stack_digest")})

    kern = None
    for k in sorted(glob.glob(os.path.join(A, "replay", "*", "kernel.*.txt")) +
                    glob.glob(os.path.join(A, "verify-*", "*", "out", "kernel.*.txt"))):
        kf = dict(re.match(r"(\w+):\s*(.*)", l).groups() for l in read(k).splitlines() if re.match(r"\w+:", l))
        kf = {k: v for k, v in kf.items() if not re.match(r"\?(\s|$)|$", v.strip())}   # "kernel: ? (not identified ...)"
        if kf.get("solution_index") or kf.get("kernel"):
            si = re.match(r"\d+", kf.get("solution_index") or "")   # "<index> (the wrong group's: rows <n>)"
            kname = ((kf.get("kernel") or "").split() or [None])[0]
            # replay_verdict.py kernel: a Tensile name, an aiter .co path ("(aiter .co)"), or an
            # HSA-intercepted symbol -- the draft called every one of them hipblaslt (2026-11-20)
            src = re.match(r"n/a \((inductor|triton) kernel\)", kf.get("solution_index") or "")
            lib = (src.group(1) if src     # replay_verdict.py: an Inductor / Triton op names itself (2026-12-01)
                   else "aiter" if "aiter .co" in (kf.get("kernel") or "") or (kname or "").endswith(".co")
                   else "ck" if "HSA-intercepted" in (kf.get("kernel") or "") else "hipblaslt")
            if lib == "aiter" and kname and "/hsa/" in kname:
                kname = kname.split("/hsa/", 1)[1].lstrip("/")    # gfx950/mla/<name>.co
            kern = {"library": lib, "solution_index": si.group(0) if si else None,
                    "name": kname,
                    "arch": ((kf.get("arch") or "").split() or [None])[0],
                    "injected": (kf.get("injected") or "").split(" --")[0] or None}
            break
    # the compiled track's kernel capsule (C1): from the capture job's line, else the file the
    # nan_asserts hook saved (runs before 2026-11-20 replayed it by hand)
    ind = repro["kernel_capsule"] and repro["kernel_capsule"]["kernel"]
    if not ind:
        caps = sorted(glob.glob(os.path.join(A, "capsules_inductor", "inductor_*.pt")))
        ind = re.sub(r"^inductor_\d+_|\.pt$", "", os.path.basename(caps[0])) if caps else None
    if kern is None and ind:
        kern = {"library": "inductor", "solution_index": None, "name": ind, "arch": None, "injected": None}

    primary = next((g for g in groups if g["group"] == repro["group"]), None)
    pop = (primary and primary["op"]) or ""
    if kern is None and pop.startswith(("inductor.", "triton.")):
        # the capture's own kernel op (inductor.<kernel>.s<hash> / triton.<kernel>.<variant>): the
        # kernel is the bug's identity, as the C1 kernel capsule's is
        kern = {"library": pop.split(".")[0], "solution_index": None, "name": pop.split(".")[1],
                "arch": None, "injected": None}
    if repro["result"] == "REPRODUCED" and repro.get("collective_ranks"):
        by = "collective_capsules"      # every member rank's capsule of one collective call, replayed together
    elif repro["result"] == "REPRODUCED":
        by = "op_capsule"
    elif ind:
        by = "kernel_capsule"           # the op groups only carried the NaN: the kernel is the bug
    elif native:
        by = "native"                   # step 5N's standalone reproducer (was "not_reproduced", 2026-11-23)
    else:
        by = (repro["result"] or "unknown").lower()
    conv = convergence(led)
    if conv and by in ("unknown", "not_reproduced", "none") and (conv.get("replay") or [""])[0].startswith("WRONG"):
        by = "modcheck"                 # step4-lockstep.md's module reproducer, replayed WRONG without the model
    if by == "collective_capsules" and kern is None:
        kern = {"library": "framework", "solution_index": None, "name": primary and primary["op"],
                "arch": None, "injected": None}
    if kern is not None and not kern.get("arch"):
        # every kernel ran on the investigation's GPU: the preflight / gpu_check line's ARCH= (only the
        # ladder's kernel.*.txt set it -- an Inductor / Triton / kernel-capsule card left it null, 2026-11-23)
        kern["arch"] = last(r"\bARCH=(gfx\w+)", led)
    verdict = native or proposed or repro.get("collective_verdict")
    if not verdict and conv.get("modcheck", "").startswith(("WRONG", "NONFINITE")) and (conv.get("replay") or [""])[0].startswith("WRONG"):
        # the convergence path has no NaN verdict: a module the float64 recompute shows wrong in A and not in REF,
        # replayed wrong without the model, is a kernel bug (the run writes MODEL_BUG instead when the module's own
        # arithmetic is the fault -- step4-lockstep.md)
        verdict = "KERNEL_BUG"
    f["bug"] = {"verdict": verdict, "op": primary and primary["op"],
                "geometry": primary and primary["geometry"], "kernel": kern, "reproduced_by": by}
    if conv:
        f["convergence"] = conv
    f["context"] = {
        "nan_kind": last(r"\bNAN_KIND=([\w-]+)", led),
        "nan_origin": last(r"\bNAN_ORIGIN=(\w+)", led),
        "reproducer": repro,
        "groups": groups,
        # the model-level rates: step 4's control arm (`ctl=2/2`, `ctl 1/2`) and step 8's stock arm
        "rates": [re.sub(r"^\S+ \S+\s+", "", l)[:200] for l in led
                  if re.search(r"\b(ctl|stock)\b(\s*(rate|arm))?\s*[:=]?\s*\d+/\d+", l)
                  and re.search(r"\sstep[248]\S*\s", l)
                  # a fix's reproducer / package checks count capsule runs, not model runs (2026-11-23:
                  # validate.sh and a ledger correction filled this list; 2026-11-27: "repro (job ...)")
                  and not re.search(r"(?i)\brepro|validate|verif(y|ied)|FIX_VALIDATE|FIX_VALUES|fixval|values job|"
                                    r"correction|launches", l)][-4:] + model_ab_stock(A),
    }
    return f


def convergence(led):
    """A convergence investigation's results (step2-converge.md, step4-lockstep.md) from the ledger lines that
    quote them -- {} for a NaN investigation."""
    def g(rx):
        return last(rx, led)

    def first(rx):
        """The investigation's own wave: step 2's line, else the first one -- later waves validate fixes (a
        fix's SAME or NOISE_TOO_HIGH is not the bug's verdict; 2026-12-16 the draft took the last line)."""
        for pool in ([l for l in led if re.search(r"\sstep2\S*\s", l)], led):
            for l in pool:
                m = re.search(rx, l)
                # a wave that gave no verdict (NO_OUTPUTS, ERROR: the model did not run) is not the answer --
                # 2026-12-16 the first, failed wave was taken
                if m and not re.search(r"=(NO_OUTPUTS|ERROR|NO_OVERLAP|NEED_SEEDS|CMD_PINS_SWITCH)\b", m.group(0)):
                    return m.group(1)
        return None
    c = {"wave": first(r"\bCONVERGE_WAVE_RESULT=([A-Z_]+)"), "switch": first(r"\bCONVERGE_WAVE_RESULT=DIVERGE switch=([\w,]+)"),
         "metric": first(r"\bCONVERGE_RESULT=DIVERGE metric=(\w+)"),
         "locate": g(r"\bTELEMETRY_RESULT=((?:FIRST|CLASS|GLOBAL|NONFINITE)\b[^\n]*?phase=\w+(?: kind=\w+)?(?: group=\S+)?)"),
         "modcheck": g(r"\bMODCHECK_RESULT=((?:WRONG|NONFINITE) module=\S+ result=\S+)"),
         "replay": [m.group(1) for l in led for m in [re.search(r"\bMODCHECK_REPLAY_RESULT=(\w+(?: bad=\S+)? worst=\S+(?: result=\S+)?)", l)] if m]}
    if c["switch"] in ("-", "NONE_SINGLE"):
        c["switch"] = None
    return {k: v for k, v in c.items() if v} if any(c.values()) else {}


def merge(new, old):
    """Keep the agent's answers (anything not TODO) from an earlier card."""
    for k in ("root_cause", "fix"):
        new[k] = old.get(k, json.loads(json.dumps(AGENT_FIELDS[k])))
    if not new.get("skill_commit") and old.get("skill_commit"):
        new["skill_commit"] = old["skill_commit"]      # set by hand for a run whose ledger predates SKILL_COMMIT
    if old.get("bug", {}).get("verdict_confirmed"):
        new["bug"]["verdict"] = old["bug"]["verdict"]
        new["bug"]["verdict_confirmed"] = True
    # no capsule names a kernel on the convergence path (module reproducer): the bug's kernel is the one the
    # root cause located (2026-12-16: bug.kernel left empty -> DIFFERENT against the card)
    lk = (new.get("root_cause", {}).get("location") or {}).get("kernel")
    if not new["bug"].get("kernel") and lk and lk != TODO:
        new["bug"]["kernel"] = {"library": lk.split()[0] if " " in lk else None, "solution_index": None, "name": lk,
                                "arch": None, "injected": None}
    return new


def todos(card, path=""):
    out = []
    if isinstance(card, dict):
        for k, v in card.items():
            out += todos(v, "%s.%s" % (path, k) if path else k)
    elif isinstance(card, list):
        for i, v in enumerate(card):
            out += todos(v, "%s[%d]" % (path, i))
    elif card == TODO:
        out.append(path)
    return out


def problems(card):
    p = ["%s is TODO" % t for t in todos(card)]
    for (sec, key), allowed in ENUMS.items():
        v = card.get(sec, {}).get(key)
        if v != TODO and v not in allowed:
            p.append("%s.%s=%r: one of %s" % (sec, key, v, ", ".join(sorted(allowed))))
    if not card.get("bug", {}).get("verdict_confirmed"):
        p.append("bug.verdict_confirmed is not true (confirm bug.verdict=%r, or correct it)"
                 % card.get("bug", {}).get("verdict"))
    rc, fx = card.get("root_cause", {}), card.get("fix", {})
    # list fields must be lists of strings: a bare string passed the check and compare_results.py then
    # compared it character by character -- DIFFERENT on a matching root cause (2026-11-23, location.source)
    lists = [("root_cause.location." + k, rc.get("location", {}).get(k, [])) for k in ("sites", "env", "source", "config")]
    lists += [("root_cause.conditions", rc.get("conditions", []))]
    lists += [("fix." + k, fx.get(k, [])) for k in ("changes", "extra", "alternatives", "untested")]
    # the draft writes rates as ledger lines; a hand-edited [{"source":..,"value":..}] crashed the compare (2026-11-27)
    lists += [("context.rates", card.get("context", {}).get("rates", []))]
    bad = set()
    for name, v in lists:
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            p.append("%s=%r: a list of strings (e.g. [%r])" % (name, v, v if isinstance(v, str) else "..."))
            bad.add(name)
    for s in (rc.get("location", {}).get("source", []) if "root_cause.location.source" not in bad else []):
        if re.search(r":\d+$", s):
            p.append("root_cause.location.source %r: file.py:function, no line number" % s)
    for s in (rc.get("location", {}).get("sites", []) if "root_cause.location.sites" not in bad else []):
        if not re.match(r"(?i)^0x[0-9a-f]+$", s):
            p.append("root_cause.location.sites %r: a hex address (0x1A2C)" % s)
    if fx.get("status") in ("FIX", "WORKAROUND") and "fix.changes" not in bad \
            and not [c for c in fx.get("changes", []) if c != TODO]:
        p.append("fix.changes is empty for fix.status=%s" % fx.get("status"))
    return p


def blank(v):
    return v in (None, "", TODO, "-", "--") or (isinstance(v, str) and not v.strip())


def escalate(A, card):
    """Signs that root-causing / fixing stopped short -- checkable without knowing the answer.  A lower
    effort (or a short budget) fails this way rather than by shipping a wrong validated answer: the
    validation gates are scripts.  Claude alone on the hard kernel bugs (2026-12-06-3): kernel and
    conditions found, no mechanism / site, a TF32-off workaround shipped as the result.
    [(level, reason)]: ESCALATE = re-run steps 7-8 at a higher effort; CHECK = read before trusting."""
    out = []
    # only what steps 7-8 write: a bug.* gap (verdict_confirmed unset in a card transcribed from a prose
    # report) is not a sign root-causing stopped short (false alarm, 2026-12-07-9)
    left = [x for x in problems(card) if x.startswith(("root_cause", "fix"))]
    if left:
        out.append(("ESCALATE", "root cause / fix incomplete (%d open: %s)" % (len(left), left[0])))
    rc, fx = card.get("root_cause", {}), card.get("fix", {})
    loc = rc.get("location", {}) or {}
    st = rc.get("status")
    if st == "SKIPPED":
        out.append(("CHECK", "root-causing was turned off: nothing to escalate, by choice"))
        return out
    if st == "NO_ROOT_CAUSE":
        out.append(("ESCALATE", "root_cause.status=NO_ROOT_CAUSE"))
    elif st == "FOUND":
        if blank(rc.get("mechanism")):
            out.append(("ESCALATE", "root cause FOUND without a mechanism"))
        if not any(loc.get(k) for k in ("sites", "source", "env", "config")):
            out.append(("ESCALATE", "root cause located only at the kernel (no site, source, env or config)"))
        if card.get("context", {}).get("nan_origin") == "system" and rc.get("component") in (
                "hipblaslt", "rocblas", "aiter", "ck", "miopen", "rccl", "triton", "inductor") \
                and not (loc.get("sites") or loc.get("source")):
            out.append(("ESCALATE", "a %s fault with no instruction site and no source location" % rc.get("component")))
    fs = fx.get("status")
    if st == "FOUND" and fs == "NO_FIX":
        out.append(("ESCALATE", "fix.status=NO_FIX with a root cause found"))
    if fs in ("FIX", "WORKAROUND"):
        v = fx.get("validated", {}) or {}
        if blank(v.get("reproducer")) and blank(v.get("model")):
            out.append(("ESCALATE", "fix shipped with no validation numbers (reproducer or model)"))
        led = os.path.join(A, "ledger.md")
        res = re.findall(r"VALIDATE_RESULT=(\w+)", read(led))
        if not os.path.exists(led):
            out.append(("CHECK", "no ledger.md: the as-shipped validation could not be checked"))
        elif not res and not re.search(r"(?m)^\S+ \S+\s+(\S+\s+start\b|step\d+b?\[)", read(led)) \
                and not blank(v.get("reproducer")) and not blank(v.get("model")):
            # the toolbox route (no step visits, no per-group tags: the ladder writes both) validates with the run's own scripts and writes no such line
            # (2026-12-23: a false ESCALATE on 6 of 6 such runs); both counts are what it owes
            out.append(("CHECK", "no VALIDATE_RESULT line (the toolbox route): validated by the run's own scripts, "
                                 "reproducer %s; model %s" % (str(v.get("reproducer"))[:80], str(v.get("model"))[:80])))
        elif not res:
            out.append(("ESCALATE", "no VALIDATE_RESULT in the ledger: the shipped fix was never run as shipped"))
        elif res[-1] != "PASS":
            out.append(("ESCALATE", "last VALIDATE_RESULT=%s (not PASS)" % res[-1]))
    if fs == "WORKAROUND" and not fx.get("untested"):
        out.append(("CHECK", "workarounds only, no real fix written (fix.untested empty): fine for closed code; "
                              "open source should get one (step8-fix.md)"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("draft", "check", "escalate"))
    ap.add_argument("artifact_dir")
    a = ap.parse_args()
    A = os.path.abspath(a.artifact_dir)
    path = os.path.join(A, "result.json")
    if a.cmd == "draft":
        card = facts(A)
        old = {}
        if os.path.exists(path):
            try:
                old = json.load(open(path))
            except ValueError:
                sys.exit("result_card: %s is not JSON -- fix or remove it" % path)
        card = merge(card, old) if old else dict(card, **json.loads(json.dumps(AGENT_FIELDS)))
        card.setdefault("bug", {}).setdefault("verdict_confirmed", False)
        with open(path, "w") as f:
            json.dump(card, f, indent=1)
            f.write("\n")
        left = problems(card)
        print("RESULT_CARD %s (%d open)" % (path, len(left)))
        for x in left:
            print("  " + x)
        return 0
    try:
        card = json.load(open(path))
    except (OSError, ValueError) as e:
        sys.exit("result_card: %s: %s" % (path, e))
    if a.cmd == "escalate":
        found = escalate(A, card)
        for lvl, why in found:
            print("%s: %s" % (lvl, why))
        esc = any(lvl == "ESCALATE" for lvl, _ in found)
        print("ESCALATE=%s %s" % ("yes" if esc else "no", path))
        return 1 if esc else 0
    # a card finished by hand without a redraft: the convergence path's bug.kernel from the root cause (merge's rule;
    # 2026-12-17 a run shipped it empty and compared DIFFERENT on the bug)
    lk = (card.get("root_cause", {}).get("location") or {}).get("kernel")
    if card.get("bug") is not None and not card["bug"].get("kernel") and lk and lk != TODO:
        card = merge(card, card)
        with open(path, "w") as f:
            json.dump(card, f, indent=1)
            f.write("\n")
        print("  filled bug.kernel from root_cause.location.kernel: %s" % lk)
    # a source edit is spelled `file.py:function` -- no directory, no prose after it (2026-12-17: a path prefix
    # and "(patch: fix/...)" after the name scored DIFFERENT on a right fix): normalised in place, said
    fixed = []
    for sect, key in (("fix", "changes"), ("fix", "alternatives"), ("root_cause", "source")):
        tgt = card.get(sect) or {}
        if key == "source":
            tgt = tgt.get("location") or {}
        vals = tgt.get(key)
        if not isinstance(vals, list):
            continue
        out = []
        for v in vals:
            m = re.match(r"\s*(?:[\w.~/-]*/)?([\w.-]+\.py:[\w.]+)\b(.*)$", v) if isinstance(v, str) else None
            nv = m.group(1) if m else v
            if nv != v:
                fixed.append("%s -> %s" % (v, nv))
            out.append(nv)
        tgt[key] = out
    if fixed:
        with open(path, "w") as f:
            json.dump(card, f, indent=1)
            f.write("\n")
        for x in fixed:
            print("  spelling: " + x)
    left = problems(card)
    for x in left:
        print("  " + x)
    print("RESULT_CARD_CHECK=%s %s" % ("OK" if not left else "OPEN(%d)" % len(left), path))
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main())
