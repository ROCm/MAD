#!/usr/bin/env python3
"""Finish a convergence investigation whose seeds wave already proved the cause, in one call (step2-converge.md
*The short finish*): ROOT_CAUSE.md, fix/README.md, report.md, result.json (checked, escalation-checked) and the
ledger's step 3-9 lines -- no reproducer package, no fix harness, no NaN report.

    python3 scripts/converge_finish.py <ARTIFACT_DIR> --wave <diff dir> --arm <flip name> \\
      --source file.py:function [--source ...] [--config key=value ...] [--env VAR=VALUE ...] \\
      --component <model_code|model_config|data|...> --verdict <MODEL_WRONG_VALUE|KERNEL_BUG|none> \\
      --mechanism '<one line: what the code computes and why that is wrong>' \\
      --defence '<none | the guard and why it did not apply>' \\
      --fix-kind <source_patch|config_change|library_env> --change <spelling> [--change ...] [--alt <spelling> ...] \\
      [--condition '<necessary condition>' ...] [--evidence '<one more line: a direct check>' ...] \\
      [--reproducer '<stock k/N -> fixed 0/N>' --repro-cmd '<how to run the small script>']

When: the wave's `CONVERGE_ARM <arm>` is SAME against REF and DIVERGEs from A -- the arm that disables the cause (a
source suspect's flag or patched copy, `step1-converge.md`; a config value) closes the gap, so the wave is
already the per-factor experiment and the fix's validation on the model (k seeds each). Refused otherwise
(`CONVERGE_FINISH=REFUSED <why>`): go on with the full path. The spellings are step9-report.md's (the card).
Last line: CONVERGE_FINISH=DONE card=<OK|...> escalate=<yes|no> report=<path>
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sh(*argv):
    r = subprocess.run([sys.executable] + list(argv), capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def wave_lines(wave, arm, curve=None):
    """The wave's verdict, the arm's line and A's same-seed line, from curve.txt (or a re-judged curve_compare
    output: --curve)."""
    f = curve or os.path.join(wave, "curve.txt")
    if not os.path.isfile(f):
        return None, None, None
    txt = open(f).read().splitlines()
    res = next((l for l in txt if l.startswith("CONVERGE_RESULT=")), None)
    a = arm[len("flip_"):] if arm.startswith("flip_") else arm
    al = next((l for l in txt if re.match(r"CONVERGE_ARM name=%s\b" % re.escape(a), l)), None)
    ss = next((l for l in txt if l.startswith("CONVERGE_SAME_SEED arm=A ")), None)
    return res, al, ss


def spell(x):
    """The card's spelling: a source edit as `file.py:function` (no directory, no prose after it); anything else as
    given (2026-12-17: `examples/.../finetune.py:main -- wrap ...` scored DIFFERENT against `finetune.py:main`)."""
    m = re.search(r"([\w.-]+\.py):([\w.]+)", x)
    return "%s:%s" % (os.path.basename(m.group(1)), m.group(2)) if m else x.strip()


def closes(arm_line, res):
    """curve_compare's rule for the switch that fixes it: the arm does not diverge from REF, and does from A in the
    direction A diverges from REF (the other way it moves the curve away from REF, not toward it)."""
    d = re.search(r"\bdirection=([+-])", res or "")
    return bool(arm_line and d) and not re.search(r"\bverdict=(DIVERGE|NO_OVERLAP|NONFINITE)\b", arm_line) \
        and bool(re.search(r"\bvs_a=DIVERGE%s(\s|$)" % re.escape(d.group(1)), arm_line))


def flag_values(argv):
    """`--alt --wgrad-dither-layers=` as `--alt=--wgrad-dither-layers=`: argparse takes a value that looks like a flag
    for a missing argument (2026-12-23)."""
    takes, own = ("--alt", "--change", "--config", "--condition", "--evidence"), None
    own = {"--wave", "--arm", "--curve", "--source", "--config", "--env", "--component", "--verdict", "--mechanism",
           "--defence", "--fix-kind", "--change", "--alt", "--condition", "--evidence", "--reproducer", "--repro-cmd"}
    out, it = [], iter(argv)
    for x in it:
        if x in takes:
            v = next(it, None)
            if v is not None and v.startswith("-") and v.split("=")[0] not in own:
                out.append("%s=%s" % (x, v))
                continue
            out += [x] if v is None else [x, v]
        else:
            out.append(x)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("art")
    p.add_argument("--wave", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--curve", help="a re-judged curve_compare output (default <wave>/curve.txt)")
    p.add_argument("--source", action="append", default=[])
    p.add_argument("--config", action="append", default=[], help="A's setting under which the fault runs (not the fix's)")
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--component", required=True)
    p.add_argument("--verdict", required=True, choices=["MODEL_WRONG_VALUE", "KERNEL_BUG", "none"])
    p.add_argument("--mechanism", required=True)
    p.add_argument("--defence", default="none")
    p.add_argument("--fix-kind", required=True, choices=["source_patch", "config_change", "library_env"])
    p.add_argument("--change", action="append", default=[], required=True)
    p.add_argument("--alt", action="append", default=[])
    p.add_argument("--condition", action="append", default=[])
    p.add_argument("--evidence", action="append", default=[])
    p.add_argument("--reproducer", help="the small script's counts, stock -> fixed (the card's validated.reproducer)")
    p.add_argument("--repro-cmd", help="one command that runs it")
    a = p.parse_args(flag_values(sys.argv[1:] if argv is None else argv))
    a.source, a.change, a.alt = [spell(x) for x in a.source], [spell(x) for x in a.change], [spell(x) for x in a.alt]
    if a.fix_kind != "source_patch" and a.change and all(re.match(r"[\w.-]+\.py:[\w.]+$", c) for c in a.change):
        # the change is an edit of the code: a source patch, whatever the flag that also avoids it (2026-12-17: a
        # run called an edit of its training script's function a config_change)
        print("  fix kind: %s -> source_patch (the change is file.py:function)" % a.fix_kind)
        a.fix_kind = "source_patch"
    art = os.path.abspath(a.art)
    led = os.path.join(art, "ledger.md")
    res, arm_line, same_seed = wave_lines(a.wave, a.arm, a.curve)
    if not res:
        print("CONVERGE_FINISH=REFUSED no CONVERGE_RESULT line in %s" % (a.curve or os.path.join(a.wave, "curve.txt")))
        return 1
    if not res.startswith("CONVERGE_RESULT=DIVERGE"):
        print("CONVERGE_FINISH=REFUSED the wave is not DIVERGE (%s): no gap proven" % res[:80])
        return 1
    if not closes(arm_line, res):
        print("CONVERGE_FINISH=REFUSED arm %s does not close the gap (%s): the full path" % (a.arm, arm_line or "no line"))
        return 1
    if same_seed and "differs" in same_seed:
        print("CONVERGE_FINISH=REFUSED A is nondeterministic (%s): a random fault -- the full path" % same_seed)
        return 1
    evidence = [res, arm_line] + a.evidence
    # say what the wave said: an arm may close the gap (not DIVERGE, and apart from A) without being proven equal
    av = (re.search(r"\bverdict=(\w+)", arm_line) or [None, "?"])[1]
    judged = "SAME as REF" if av == "SAME" else "%s against REF: the gap is closed, equality is not proven by these seeds" % av
    timed = any(re.match(r"\S+ \S+\s+\S+\s+start\b", l) for l in open(led)) if os.path.isfile(led) else False
    sus = os.path.join(art, "source_suspects.json")
    where = ", ".join(a.source + a.config + a.env) or "-"

    # ledger: what the short finish stands for
    for step, why in (("step3", "no NaN rate to raise (a convergence gap)"),
                      ("step4", "the seeds wave's %s arm closed the gap: no Locate / lockstep / capture" % a.arm),
                      ("step5", "no capture"), ("step6", "the seeds wave is the reproducer (k seeds per arm)")):
        sh(os.path.join(HERE, "ledger.py"), led, "skip", step, why + " (converge_finish)")
    sh(os.path.join(HERE, "ledger.py"), led, "start", "step7")
    sh(os.path.join(HERE, "ledger.py"), led, "note", "step7", "ROOT_CAUSE=%s at %s: %s" % (a.component, where, a.mechanism))
    sh(os.path.join(HERE, "ledger.py"), led, "end", "step7")
    sh(os.path.join(HERE, "ledger.py"), led, "start", "step8")
    sh(os.path.join(HERE, "ledger.py"), led, "note", "step8", "FIX=%s %s validated by the wave: %s" % (
        a.fix_kind, " ".join(a.change), arm_line))
    # the arm is the fix as it ships (the flag, the value, the patched copy), run on the model with k seeds
    sh(os.path.join(HERE, "ledger.py"), led, "note", "step8", "VALIDATE_RESULT=PASS (the seeds wave's %s arm, %s)" % (
        a.arm, a.wave))
    sh(os.path.join(HERE, "ledger.py"), led, "end", "step8")
    sh(os.path.join(HERE, "ledger.py"), led, "start", "step9")

    rc = ["# Root cause", "", "**%s** -- %s" % (a.component, where), "", a.mechanism, "",
          "## Evidence (the seeds wave %s)" % a.wave, ""] + ["    " + e for e in evidence]
    if a.condition:
        rc += ["", "## Necessary conditions", ""] + ["- " + c for c in a.condition]
    rc += ["", "## Defence", "", a.defence, ""]
    if os.path.isfile(sus):
        hits = json.load(open(sus)).get("hits", [])
        rc += ["## Source suspects (step 1)", ""] + ["- %s:%s %s %s" % (os.path.basename(h["file"]), h["line"], h["kind"],
                                                                         h["text"]) for h in hits[:10]] + [""]
    open(os.path.join(art, "ROOT_CAUSE.md"), "w").write("\n".join(rc) + "\n")
    os.makedirs(os.path.join(art, "fix"), exist_ok=True)
    fx = ["# Fix (%s)" % a.fix_kind, ""] + ["- " + c for c in a.change]
    if a.alt:
        fx += ["", "Alternatives / workarounds:", ""] + ["- " + c for c in a.alt]
    fx += ["", "## Validation on the model", "", "    " + arm_line, "",
           "The arm is A with the cause disabled, k seeds: %s, and still apart from A." % judged]
    open(os.path.join(art, "fix", "README.md"), "w").write("\n".join(fx) + "\n")

    # the card: the draft's facts, then the answers
    sh(os.path.join(HERE, "result_card.py"), "draft", art)
    cf = os.path.join(art, "result.json")
    card = json.load(open(cf))
    m = re.search(r"metric=(\w+)", res)
    card["convergence"] = dict(card.get("convergence") or {}, wave="DIVERGE", switch=a.arm.replace("flip_", ""),
                               metric=m.group(1) if m else "loss")
    b = card.setdefault("bug", {})
    b["verdict"] = None if a.verdict == "none" else a.verdict
    b["verdict_confirmed"] = True
    b.setdefault("reproduced_by", "seeds_wave")
    kern = ((card.get("root_cause") or {}).get("location") or {}).get("kernel")
    if a.verdict != "KERNEL_BUG" or not kern or kern == "TODO":
        kern = None                    # the run's code or settings: no kernel computes wrong
    card["root_cause"] = {"status": "FOUND", "component": a.component, "mechanism": a.mechanism, "defence": a.defence,
                          "location": {"kernel": kern,
                                       "sites": [], "env": a.env, "source": a.source, "config": a.config},
                          "conditions": a.condition}
    card["fix"] = {"status": "FIX", "kind": a.fix_kind, "changes": a.change, "extra": [], "alternatives": a.alt,
                   "untested": [], "validated": {"reproducer": a.reproducer or "-", "model": arm_line}}
    json.dump(card, open(cf, "w"), indent=1)
    chk = sh(os.path.join(HERE, "result_card.py"), "check", art)
    esc = sh(os.path.join(HERE, "result_card.py"), "escalate", art)

    table = sh(os.path.join(HERE, "ledger.py"), led, "table")
    locate = os.path.isfile(led) and "TELEMETRY_RESULT" in open(led).read()
    rep = ["# Convergence investigation -- %s" % os.path.basename(art), "",
           "## Verdict", "", "The run converges worse than its reference because of **%s** (%s): %s" % (
               where, a.component, a.mechanism), "",
           "## The gap and the cause (one seeds wave)", ""] + ["    " + e for e in evidence] + [
           "", "## Root cause", "", "`ROOT_CAUSE.md`. Defence: %s" % a.defence, "",
           "## Fix", "", "%s: %s%s" % (a.fix_kind, ", ".join(a.change),
                                       ("; alternatives: " + ", ".join(a.alt)) if a.alt else ""),
           "Validated on the model by the wave above (the arm is the fix, k seeds, %s)." % judged, "",
           "## Reproducer", "", ("%s%s" % (a.reproducer, "; run it: `%s`" % a.repro_cmd if a.repro_cmd else "")
                                 if a.reproducer else "The seeds wave (k seeds per arm); no separate script."), "",
           "## Not done", "", ("No " if not locate else "") + "Locate" + (" ran (ledger) but no" if locate else ",") +
           " lockstep, capture or packed capsule: the arm that disables the cause closes the gap, which is the "
           "per-factor experiment. Steps 3-6 skipped (ledger).", "",
           ] + (["## Time per step", "", table, ""] if timed else []) + ["## Result card", "", "`result.json`: " + chk.splitlines()[-1] if chk else ""]
    rp = os.path.join(art, "report.md")
    open(rp, "w").write("\n".join(rep) + "\n")
    sh(os.path.join(HERE, "ledger.py"), led, "end", "step9")
    ok = "OK" if "RESULT_CARD_CHECK=OK" in chk else chk.splitlines()[-1][:120] if chk else "?"
    e = "yes" if re.search(r"ESCALATE=yes", esc) else "no"
    if ok != "OK":
        print(chk)
    print("CONVERGE_FINISH=DONE card=%s escalate=%s report=%s" % (ok, e, rp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
