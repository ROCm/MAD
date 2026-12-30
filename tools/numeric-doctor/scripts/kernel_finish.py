#!/usr/bin/env python3
"""Finish a convergence investigation whose module probe found a kernel computing wrong (reference/kernel-lane.md),
in one call: ROOT_CAUSE.md, fix/README.md, report.md, result.json (checked, escalation-checked) and the ledger's
step 6-9 lines, from the probe dir, the deep job's json, the fix job's json and the seeds wave.

    python3 scripts/kernel_finish.py <ARTIFACT_DIR> --probe <diff/<probe job>> --fix <fix.json> --wave <diff/<wave job>> \\
      --mechanism '<one line: what the kernel does wrong and when>' [--defence '<none | the guard and why it missed>'] \\
      [--deepen <deepen.json>] [--ship <candidate>] [--kernel '<hipblaslt solution N | <pkg> <function>>'] \\
      [--component hipblaslt|triton|inductor|aiter|ck|...] [--source file.py:function ...] [--condition '<..>' ...] \\
      [--change <spelling> ...] [--kind <cand>=<fix kind> ...] [--untested <spelling> ...] [--evidence '<..>' ...]

What it needs (else `KERNEL_FINISH=REFUSED <why>`, and the run goes on with the full path, kernel-lane.md):
  * the probe WRONG: `MODULE_PROBE_RESULT=WRONG` (or `OP_PROBE_RESULT=WRONG`) in <probe>/probe.txt (opprobe.txt);
  * the reproducer reproducing: the fix job's stock call WRONG on at least one capsule;
  * a candidate CLEAN on every reproducing capsule (powered: >= 3 expected hits at the stock rate) AND closing the gap
    on the model: the seeds wave `CONVERGE_RESULT=DIVERGE` and the candidate's arm (`ENV_ARMS` name = the candidate's)
    SAME against REF and still DIVERGE from A -- the shipped one is --ship, else the first such of patch, pin, the rest;
  * a kernel: --kernel, else the deep job's WRONG default solution (`hipblaslt solution <idx>`) or the op's solution.
The kernel is spelled as step9-report.md requires (`hipblaslt solution <idx>`, `<pkg> <function>`; other spellings
are normalised). Fix kind by candidate: patch -> binary_patch (FIX, its sites `<mutator>@0x..`), pin ->
library_env (WORKAROUND, `tunableop:<op>=<solution>` per op signature whose pin is not its default), any other ->
library_env (WORKAROUND, its VAR=VALUE; --kind <cand>=config_change for a setting of the run, --change to respell).
Last line: KERNEL_FINISH=DONE card=<OK|...> escalate=<yes|no> report=<path>
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from converge_finish import closes, spell, wave_lines   # noqa: E402
import kernel_lane as kl                                # noqa: E402

ORDER = ("patch", "pin")


def sh(*argv):
    r = subprocess.run([sys.executable] + list(argv), capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def kernel_spelling(s):
    """step9-report.md's spelling of root_cause.location.kernel: `hipblaslt solution <idx>` for a hipBLASLt solution
    however it was written (`Gemm_Hipblaslt_<idx>`, `solution <idx>`, `sol=<idx>`), `<pkg> <name>` for a named kernel
    -- no parenthetical, no template arguments, no namespace, no .so path."""
    s = re.sub(r"\([^()]*\)", " ", str(s or "")).strip()
    m = re.search(r"(?i)gemm_hipblaslt_(\d+)", s) or \
        (re.search(r"(?i)\b(?:solution|sol)[\s:_#=]*(\d+)\b", s) if re.search(r"(?i)hipblaslt|^\s*sol", s) else None)
    if m:
        return "hipblaslt solution %s" % m.group(1)
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"<[^<>]*>", "", s)
    words = [w.split("/")[-1] for w in s.split()]
    words = [re.sub(r"\.so(\.\d+)*$", "", w) for w in words if w]
    if len(words) >= 2:
        words = [words[0], words[-1].split("::")[-1]]
    elif words:
        words = [words[0].split("::")[-1]]
    return " ".join(words)


def load(p):
    return json.load(open(p)) if p and os.path.isfile(p) else None


def cand_changes(name, env, deepen, a):
    """(kind, status, changes, sites) of a candidate as it ships."""
    kinds = dict(k.split("=", 1) for k in a.kind if "=" in k)
    if "HIPBLASLT_TENSILE_LIBPATH=" in env or "TENSILE_LIBPATH=" in env:
        p = next((x for x in (deepen or {}).get("patch") or [] if x.get("overlay") and x["overlay"] in env), None)
        if p:
            rows = {r["name"]: r for r in p.get("rows", [])}
            ch, sites = [], []
            for n in p.get("minimal") or []:
                mut = n.split("@")[0]
                mut = mut[:-len("_each")] if mut.endswith("_each") else mut
                addrs = [n.split("@")[1]] if "@" in n else rows.get(n, {}).get("addrs") or []
                for ad in addrs:
                    ch.append("%s@%s" % (mut, ad))
                    sites.append(ad)
                if "@" in n:
                    break          # the overlay holds the first per-site row (kernel_lane.py)
            return kinds.get(name, "binary_patch"), "FIX", ch, sites
    if "PYTORCH_TUNABLEOP_FILENAME=" in env:
        ch = []
        for r in (deepen or {}).get("pins") or []:
            num = lambda v: (re.findall(r"\d+", str(v)) or [str(v)])[-1]      # noqa: E731 -- Gemm_Hipblaslt_<n>
            if num(r.get("default")) != num(r.get("sol")):
                c = "tunableop:%s=%s" % (r["key"].split(",")[0], r["sol"])
                if c not in ch:
                    ch.append(c)
        ch += ["PYTORCH_TUNABLEOP_ENABLED=1", "PYTORCH_TUNABLEOP_TUNING=0"]
        return kinds.get(name, "library_env"), "WORKAROUND", ch, []
    return kinds.get(name, "library_env"), "WORKAROUND", [w for w in env.split() if "=" in w], []


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("art")
    p.add_argument("--probe", required=True)
    p.add_argument("--fix", required=True, help="the fix job's fix.json")
    p.add_argument("--wave", help="the seeds wave with every candidate an arm (its curve.txt)")
    p.add_argument("--curve", help="a re-judged curve_compare output (default <wave>/curve.txt)")
    p.add_argument("--deepen", help="the deep job's deepen.json (default: the fix job's, else <probe>/kernel_lane/)")
    p.add_argument("--ship", help="the candidate to ship (default: the first of patch, pin, the rest that passes)")
    p.add_argument("--kernel")
    p.add_argument("--component")
    p.add_argument("--mechanism", required=True)
    p.add_argument("--defence", default="none")
    p.add_argument("--source", action="append", default=[])
    p.add_argument("--condition", action="append", default=[])
    p.add_argument("--change", action="append", default=[], help="the shipped fix's spellings (default: derived)")
    p.add_argument("--kind", action="append", default=[], help="<cand>=<fix kind> (default library_env)")
    p.add_argument("--untested", action="append", default=[])
    p.add_argument("--evidence", action="append", default=[])
    a = p.parse_args(argv)
    art = os.path.abspath(a.art)
    led = os.path.join(art, "ledger.md")

    def refuse(why):
        print("KERNEL_FINISH=REFUSED %s" % why)
        return 1

    probe = kl.read_probe(os.path.abspath(a.probe))
    wrong_mod = (probe["result"] or "").startswith("MODULE_PROBE_RESULT=WRONG")
    wrong_op = (probe["op_result"] or "").startswith("OP_PROBE_RESULT=WRONG")
    if not (wrong_mod or wrong_op):
        return refuse("the probe is not WRONG (%s; %s): no kernel computes wrong -- not the kernel lane" % (
            probe["result"] or "no probe.txt", probe["op_result"] or "no op check"))
    # the probe's WRONG line: the module probe's, else the op check's (its module probe may be CLEAN)
    probe_line = probe["result"] if wrong_mod else probe["op_result"]
    fx = load(a.fix)
    if not fx:
        return refuse("no fix job result %s (kernel_fix.sh writes fix.json)" % a.fix)
    dp = load(a.deepen) or load(fx.get("deepen")) or load(os.path.join(probe["dir"], "kernel_lane", "deepen.json"))
    rows = fx.get("rows") or []
    repro = fx.get("reproduces") or []
    if not repro:
        return refuse("the reproducer did not reproduce in the fix job (stock CLEAN on every capsule: %s) -- a "
                      "candidate's CLEAN proves nothing; raise ITERS" % ", ".join(
                          "%s %s/%s" % (r["module"], r.get("bad"), r.get("n")) for r in rows if r.get("cand") == "stock"))
    stock = {r["module"]: r for r in rows if r.get("cand") == "stock"}
    cands = fx.get("candidates") or {}
    # CLEAN on every reproducing capsule -- one whose stock rate is too low for the iterations (UNDERPOWERED) does not
    # veto, but at least one powered CLEAN is needed
    rep_ok = {c: all(r.get("verdict") in ("CLEAN", "UNDERPOWERED") for r in rows
                     if r.get("cand") == c and r.get("module") in repro)
              and any(r.get("cand") == c and r.get("module") in repro and r.get("verdict") == "CLEAN" for r in rows)
              for c in cands}
    if not a.wave:
        return refuse("no seeds wave (--wave): the fix is not validated on the model")
    res, _, same_seed = wave_lines(a.wave, "A", a.curve)
    if not res:
        return refuse("no CONVERGE_RESULT line in %s" % (a.curve or os.path.join(a.wave, "curve.txt")))
    if not res.startswith("CONVERGE_RESULT=DIVERGE"):
        return refuse("the wave is not DIVERGE (%s): no gap proven on the model" % res[:80])
    arm = {c: wave_lines(a.wave, "flip_" + c, a.curve)[1] for c in cands}
    mod_ok = {c: closes(arm[c], res) for c in cands}
    order = [c for c in ORDER if c in cands] + [c for c in cands if c not in ORDER]
    status = {c: "reproducer %s, model %s" % ("CLEAN" if rep_ok[c] else "not CLEAN", "closes" if mod_ok[c] else
                                               ("no arm" if not arm[c] else "does not close")) for c in order}
    if a.ship:
        if a.ship not in cands:
            return refuse("--ship %s is not a candidate of the fix job (%s)" % (a.ship, ", ".join(cands) or "none"))
        if not (rep_ok[a.ship] and mod_ok[a.ship]):
            return refuse("candidate %s: %s" % (a.ship, status[a.ship]))
        ship = a.ship
    else:
        ship = next((c for c in order if rep_ok[c] and mod_ok[c]), None)
        if not ship:
            return refuse("no candidate CLEAN on both the reproducer and the model: %s" % "; ".join(
                "%s: %s" % (c, status[c]) for c in order))

    # the kernel
    kern_name, kern_idx = None, None
    wk = (dp or {}).get("wrong_kernels") or []
    patched = next((x for x in (dp or {}).get("patch") or [] if x.get("overlay")), None)
    if patched:
        kern_idx, kern_name = patched.get("sol"), patched.get("kernel")
    elif wk:
        kern_idx, kern_name = wk[0]["sol"], wk[0].get("kernel")
    elif (dp or {}).get("op", {}).get("sol") is not None:
        kern_idx, kern_name = dp["op"]["sol"], dp["op"].get("kernel")
    if a.kernel:
        kspell = kernel_spelling(a.kernel)
        m = re.match(r"hipblaslt solution (\d+)$", kspell)
        if m and str(m.group(1)) != str(kern_idx):
            kern_idx, kern_name = m.group(1), None
    elif kern_idx is not None:
        kspell = "hipblaslt solution %s" % kern_idx
    else:
        return refuse("no kernel named: the deep job found no WRONG default solution -- pass --kernel "
                      "'<pkg> <function>' (kernel-lane.md *Finish*)")
    component = a.component or ("hipblaslt" if kspell.startswith("hipblaslt ") else None)
    if not component:
        return refuse("--component is needed for kernel %r" % kspell)

    kind, fstatus, changes, sites = cand_changes(ship, cands[ship], dp, a)
    if a.change:
        changes = [spell(c) for c in a.change]
    if not changes:
        return refuse("candidate %s ships no change (env %r): pass --change" % (ship, cands[ship]))
    alts = []
    for c in order:
        if c != ship and rep_ok[c] and mod_ok[c]:
            alts += [x for x in cand_changes(c, cands[c], dp, a)[2] if x not in alts and x not in changes]
    # a patch CLEAN on its own kernel's results but not on the whole module fixes that kernel only (the family's other
    # WRONG kernels remain): shipped as not validated here, beside the workaround
    untested = list(a.untested)
    for c in order:
        own = [r for r in rows if r.get("cand") == c + ".own"]
        if c != ship and own and all(r.get("verdict") == "CLEAN" for r in own) and not rep_ok[c]:
            untested += [x for x in cand_changes(c, cands[c], dp, a)[2] if x not in untested]
    # the causal sites: the minimal CLEAN patch of the deep job (an experiment on the kernel itself)
    if not sites and patched:
        sites = cand_changes("patch", "HIPBLASLT_TENSILE_LIBPATH=" + patched["overlay"], dp, a)[3]
    w = probe["wrong"].get(probe["first"]) or {}
    conds = list(a.condition)
    if "contention" in (w.get("gated") or ""):
        conds.append("concurrent GPU work beside the kernel (WRONG only contended: %s)" % ",".join(w.get("modes") or []))
    if "dynamic" in (w.get("gated") or ""):
        conds.append("the dynamic-shape compile the run uses (the static compile is CLEAN)")
    op = (dp or {}).get("op") or {}
    if wrong_op and op.get("near"):
        # the op check's bound flag: the wrong region starts within a row past 2^k bytes of the output
        conds.append("an output larger than %s bytes (the op check's wrong region starts at byte %s)" % (
            op["near"], op.get("first_bad_bytes") or "?"))
    sw = next((s for s in (dp or {}).get("sweeps") or [] if s.get("result")), None)
    fam = re.search(r"\bfamilies=(\S+)", (sw or {}).get("result") or "")
    if fam:
        conds.append("solution family: %s" % fam.group(1))
    rep_line = "; ".join("%s stock %s/%s -> %s %s/%s (contend=%s, %d iters%s)" % (
        m, stock[m].get("bad"), stock[m].get("n"), ship, r.get("bad"), r.get("n"), fx.get("contend"), fx.get("iters") or 0,
        ", underpowered: %s expected" % r.get("expected") if r.get("verdict") == "UNDERPOWERED" else "")
        for m in repro for r in rows if r.get("cand") == ship and r.get("module") == m)
    pkg = fx.get("package") or {}

    where = kspell + ((" sites " + ",".join(sites)) if sites else "")
    # ledger (steps 6-8 are per-group steps: the one reproducer is G1)
    L = lambda *x: sh(os.path.join(HERE, "ledger.py"), led, *x)            # noqa: E731
    L("start", "step6[G1]")
    if pkg.get("tarball") and pkg.get("tarball") != "-":
        L("note", "step6[G1]", "TARBALL %s %s size=%s module=%s contend=%s replay=%s validate=%s (kernel_fix.sh)" % (
            pkg.get("sha256", "-"), pkg["tarball"], pkg.get("size", "-"), pkg.get("module"), fx.get("contend"),
            pkg.get("result"), pkg.get("validate")))
    else:
        L("note", "step6[G1]", "the reproducer is the probe's capsule %s (no package: %s)" % (
            kl.capsule_of(probe, repro[0]), pkg.get("line") or "PKG=0"))
    L("end", "step6[G1]")
    L("start", "step7[G1]")
    for s in (dp or {}).get("sweeps") or []:
        L("note", "step7[G1]", "KERNEL_DEEPEN_SOLSWEEP module=%s %s" % (s["module"], (s.get("result") or "no result")[:400]))
    for x in (dp or {}).get("patch") or []:
        L("note", "step7[G1]", "KERNEL_DEEPEN_PATCH_MIN sol=%s minimal=%s sites=%s" % (
            x.get("sol"), ",".join(x.get("minimal") or []) or "none", ",".join(x.get("sites") or []) or "-"))
    L("note", "step7[G1]", "ROOT_CAUSE=%s at %s: %s" % (component, where, a.mechanism))
    L("end", "step7[G1]")
    L("start", "step8[G1]")
    L("note", "step8[G1]", "KERNEL_FIX %s" % "; ".join("%s:%s" % (c, status[c]) for c in order))
    L("note", "step8[G1]", "FIX=%s %s (%s)" % (kind, " ".join(changes), ship))
    L("note", "step8[G1]", "VALIDATE_RESULT=PASS reproducer: %s; model: %s" % (rep_line, arm[ship]))
    L("end", "step8[G1]")
    L("start", "step9")

    ev = [probe_line, res, arm[ship]] + [
        "KERNEL_FIX cand=%s module=%s bad=%s/%s verdict=%s" % (r.get("cand"), r.get("module"), r.get("bad"), r.get("n"),
                                                               r.get("verdict")) for r in rows] + a.evidence
    rc = ["# Root cause", "", "**%s** -- %s" % (component, where), "", a.mechanism, "", "## Evidence", ""] + \
         ["    " + e for e in ev if e]
    if sw:
        rc += ["", "## Which solutions compute wrong (one solution sweep)", ""] + \
              ["    " + (s.get("result") or "")[:600] for s in dp["sweeps"]]
    for x in (dp or {}).get("patch") or []:
        rc += ["", "## The patch sweep on solution %s" % x.get("sol"), ""] + [
            "    %s %s %s/%s sites=%s" % (r["name"], kl.outcome(r), r.get("hits"), r.get("runs"), r.get("sites"))
            for r in x.get("rows", [])] + ["", "Minimal CLEAN: %s (%s)" % (
                ",".join(x.get("minimal") or []) or "none", x.get("readback") or "-")]
    if conds:
        rc += ["", "## Necessary conditions", ""] + ["- " + c for c in conds]
    rc += ["", "## Defence", "", a.defence, ""]
    open(os.path.join(art, "ROOT_CAUSE.md"), "w").write("\n".join(rc) + "\n")
    os.makedirs(os.path.join(art, "fix"), exist_ok=True)
    tab = ["| candidate | kind | change | reproducer | model | |", "|---|---|---|---|---|---|"]
    for c in order:
        k, _, ch, _ = cand_changes(c, cands[c], dp, a)
        rr = ", ".join("%s %s/%s %s" % (r["module"], r.get("bad"), r.get("n"), r.get("verdict")) for r in rows
                       if r.get("cand") == c)
        rr += "".join("; its own kernel's results (%s): %s/%s %s, stock %s/%s" % (
            r.get("results"), r.get("bad"), r.get("n"), r.get("verdict"),
            next((x.get("bad") for x in rows if x.get("cand") == "stock.own" and x.get("module") == r.get("module")), "?"),
            r.get("n")) for r in rows if r.get("cand") == c + ".own")
        tab.append("| %s | %s | %s | %s | %s | %s |" % (c, k, " ".join(changes if c == ship else ch), rr,
                                                        "closes" if mod_ok[c] else (arm[c] or "no arm")[:60],
                                                        "**shipped**" if c == ship else ""))
    fxr = ["# Fix (%s, %s)" % (kind, fstatus), "", "Shipped: `%s` = `%s`" % (ship, cands[ship]), ""] + \
          ["- " + c for c in changes] + ["", "## Every candidate (one fix job, one seeds wave)", ""] + tab + \
          ["", "Stock: " + ", ".join("%s %s/%s" % (m, s.get("bad"), s.get("n")) for m, s in stock.items()), ""]
    if pkg.get("tarball") and pkg.get("tarball") != "-":
        fxr += ["## Reproducer", "", "`%s` (sha256 %s): `bash run.sh` -> %s; validate.sh (%s) -> %s" % (
            pkg["tarball"], pkg.get("sha256", "-"), pkg.get("result"), pkg.get("switch") or "-", pkg.get("validate")), ""]
    if kind == "binary_patch" and patched:
        fxr += ["The patched kernel: overlay %s (HIPBLASLT_TENSILE_LIBPATH / TENSILE_LIBPATH), %s." % (
            patched["overlay"], patched.get("readback") or ""), ""]
    if "PYTORCH_TUNABLEOP_FILENAME=" in cands[ship]:
        fxr += ["Ship every `kernel_pins*.csv` (torch reads `<name><device>.csv`); only these GEMM shapes are pinned, "
                "and the file's Validator lines tie it to this torch / hipBLASLt / GPU.", ""]
    if untested:
        fxr += ["Not validated here -- please try: " + ", ".join(untested) + (
            " (the patch clears its own kernel's results; the other WRONG kernels of the family need the same change)"
            if untested != a.untested else ""), ""]
    open(os.path.join(art, "fix", "README.md"), "w").write("\n".join(fxr) + "\n")

    # the card
    sh(os.path.join(HERE, "result_card.py"), "draft", art)
    cf = os.path.join(art, "result.json")
    card = json.load(open(cf))
    m = re.search(r"metric=(\w+)", res)
    conv = dict(card.get("convergence") or {})
    conv.setdefault("wave", "DIVERGE")
    conv.setdefault("metric", m.group(1) if m else "loss")
    conv["probe"] = probe_line
    card["convergence"] = conv
    b = card.setdefault("bug", {})
    b["verdict"], b["verdict_confirmed"] = "KERNEL_BUG", True
    b["reproduced_by"] = "modcheck"
    km = re.match(r"hipblaslt solution (\d+)$", kspell)
    arch = ((b.get("kernel") or {}) if isinstance(b.get("kernel"), dict) else {}).get("arch")
    for sw_ in (dp or {}).get("sweeps") or []:
        f = os.path.join(sw_.get("out") or "", "solsweep.json")
        if not arch and os.path.isfile(f):
            arch = (json.load(open(f)).get("meta") or {}).get("arch")
    arch = arch or ((dp or {}).get("op") or {}).get("arch")
    if wrong_op and not wrong_mod and op.get("op"):
        # the op case: the op the check found wrong and its GEMM key (shapes, layout) -- the card's op / geometry
        b["op"] = b.get("op") or op["op"]
        b["geometry"] = b.get("geometry") or op.get("key") or op.get("shapes")
    b["kernel"] = {"library": component, "solution_index": km.group(1) if km else None,
                   "name": kern_name if km else kspell, "arch": arch, "injected": None}
    card["root_cause"] = {"status": "FOUND", "component": component, "mechanism": a.mechanism, "defence": a.defence,
                          "location": {"kernel": kspell, "sites": sites, "env": [], "source": [spell(s) for s in a.source],
                                       "config": []},
                          "conditions": conds}
    card["fix"] = {"status": fstatus, "kind": kind, "changes": changes, "extra": [], "alternatives": alts,
                   "untested": untested, "validated": {"reproducer": rep_line, "model": arm[ship]}}
    json.dump(card, open(cf, "w"), indent=1)
    chk = sh(os.path.join(HERE, "result_card.py"), "check", art)
    esc = sh(os.path.join(HERE, "result_card.py"), "escalate", art)

    table = L("table")
    rep = ["# Convergence investigation -- %s" % os.path.basename(art), "", "## Verdict", "",
           "The run converges worse than its reference because **%s** computes wrong (%s): %s" % (
               kspell, component, a.mechanism), "",
           "## Reproducer", "", ("`%s` (sha256 %s), `bash run.sh`: %s; validate.sh: %s" % (
               pkg["tarball"], pkg.get("sha256", "-"), pkg.get("result"), pkg.get("validate"))
               if pkg.get("tarball") and pkg.get("tarball") != "-" else "the probe's capsule " +
               kl.capsule_of(probe, repro[0])), "",
           "## Root cause", "", "`ROOT_CAUSE.md`: %s. Defence: %s" % (where, a.defence), "",
           "## Fix", "", "%s (%s): %s%s" % (fstatus, kind, ", ".join(changes),
                                            ("; alternatives: " + ", ".join(alts)) if alts else ""),
           "Validated on the reproducer (%s) and on the model (%s). Every candidate: `fix/README.md`." % (
               rep_line, arm[ship]), "",
           "## Time per step", "", table, "", "## Result card", "",
           "`result.json`: " + (chk.splitlines()[-1] if chk else "")]
    rp = os.path.join(art, "report.md")
    open(rp, "w").write("\n".join(rep) + "\n")
    L("end", "step9")
    ok = "OK" if "RESULT_CARD_CHECK=OK" in chk else (chk.splitlines()[-1][:120] if chk else "?")
    e = "yes" if re.search(r"ESCALATE=yes", esc) else "no"
    if ok != "OK":
        print(chk)
    if e == "yes":
        print("\n".join(l for l in esc.splitlines() if l.startswith(("ESCALATE:", "CHECK:"))))
    print("KERNEL_FINISH=DONE card=%s escalate=%s report=%s" % (ok, e, rp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
