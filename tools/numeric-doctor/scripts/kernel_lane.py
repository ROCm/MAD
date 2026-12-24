#!/usr/bin/env python3
"""The kernel lane's GPU driver (reference/kernel-lane.md): steps 6-8 of a convergence case whose module probe found
a module computing wrong, as two jobs. Run by scripts/jobs/kernel_deepen.sh and scripts/jobs/kernel_fix.sh inside
the model's image, one process for the whole node (one child per GPU); not meant to be called by hand.

    python3 kernel_lane.py deepen --probe <diff/<job>> --out <dir> [--gpus 0,1,..] [--cands '<name>=<VAR=V ..>;..']
                                  [--iters 300] [--max-per-key 40] [--budget-min 30] [--patch-iters 300]
                                  [--patch-top 1] [--no-patch] [--localise-max 16] [--module M] [--contend C]
    python3 kernel_lane.py fix --probe <diff/<job>> --out <dir> [--deepen <deepen.json>] [--cands '..'] [--iters 600]
                               [--gpus 1,2,..] [--contend C] [--dynamic]

deepen (by what the probe found):
  GEMM keys in the WRONG capsules (TunableOp's untuned record of one call each) ->
    1. ONE solution sweep over every key: the capsules are covered greedily (the probe's module first); a capsule
       whose keys another already holds is not swept again; several capsules with new keys sweep at once on split
       GPUs (--keys = only their new keys). The pin files are merged into <out>/kernel_pins<d>.csv.
    2. the patch sweep on the WRONG family's default kernel (the key whose default solution failed most): the wait /
       barrier mutators incl. growth and back_jump, every mutator in its own native_sweep process on its own GPU
       (modcheck_replay trial, the probe's contention / --dynamic, --results = what that key computes); then the
       weakest CLEAN mutator localised per site (<mutator>_each).
    3. a persistent overlay (fix_overlay.py) for the minimal CLEAN patch.
  no GEMM key (a compiled / Triton module) -> scripts/kernel_diff.py when it exists (KDIFF_ARGS overrides its args).
  an op outside every module (the op check WRONG) -> its op capsule (<probe>/A/opcheck_<op>_<i>.pt, nd_opcheck.py) is
    one more WRONG capsule (replayed alone; scripts/op_replay.py judges it): a stock replay of --op-iters first (WRONG
    in each, bit-identical: deterministic -> the sweep runs --op-iters iterations), the same sweep over its key, the patch
    sweep unless its default is WRONG in every iteration, bit-identical, with the op check's bound flag (near=2^k) --
    a wait / barrier mutation addresses a race, not a bound (--patch-deterministic: run it anyway); no op capsule
    (the call was over the size cap) -> the op re-run on random data of its shapes names its solution (`opid`).
  Writes <out>/deepen.json; last lines
    KERNEL_DEEPEN_CANDS='<name>=<VAR=V ..>;..'          (paste as CANDS= for kernel_fix.sh and ENV_ARMS= for the wave)
    KERNEL_DEEPEN_RESULT=<GEMM|COMPILED|NO_TARGET|ERROR> ... json=<out>/deepen.json

fix: every candidate (CANDS, plus deepen.json's pin / patch) and the stock call, on every WRONG capsule, one
modcheck_replay process each (the probe's contention, --dynamic when gated so), parallel over --gpus:
    KERNEL_FIX cand=<c> module=<m> bad=<k>/<N> verdict=<CLEAN|WRONG|UNDERPOWERED|NOT_APPLICABLE|ERROR> expected=<e>
    (and <patch>.own / stock.own with --results = what the patched kernel computes: a patch fixes ONE kernel)
    KERNEL_FIX_BEST cand=<c> ...      and <out>/fix.json
"""
import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_EXPECTED = 3.0
# the patch sweep's mutators (step7-recipe-sweep.md *Tiers*): every weaker / stronger pair at once (the GPUs are
# there; a pair's reading is the same), growth (barrier) mutators included, and the unguarded back edges
PAIRS = [("lgkmcnt0", "lgkmcnt0+sbarrier"), ("vmcnt0", "vmcnt0+sbarrier"),
         ("sbarrier_only_ds_read_write", "sbarrier_ds_read_write"),
         ("sbarrier_only_ds_write_read", "sbarrier_ds_write_read")]
SINGLES = ["sbarrier_backjump"]
EACH = {"lgkmcnt0": "lgkmcnt0_each", "vmcnt0": "vmcnt0_each", "sbarrier_backjump": "sbarrier_backjump_each"}


def log(*x):
    print(*x, flush=True)


# ---- the probe ---------------------------------------------------------------------------------------------------

ROW = re.compile(r"^MODULE_PROBE module=(\S+) variant=(\S+) contend=(\S+) MODCHECK_REPLAY_RESULT=(\w+)(?: bad=(\d+)/(\d+))?")


def op_capsules(d):
    """The op check's capsules in a probe dir (rank 0): [<stem>, ..] (opcheck_<op>_<i>)."""
    return sorted(os.path.basename(f)[:-3] for f in glob.glob(os.path.join(d, "A", "opcheck_*.pt"))
                  if not re.search(r"\.r\d+\.pt$", f))


def is_op(mod):
    return (mod or "").startswith("opcheck_")


def read_probe(d):
    """{'rows': [(module, variant, contend, verdict, bad, n)], 'result': line, 'op_result': line, 'wrong': {module:
    {'gated', 'modes', 'fixed_by', 'bad', 'n'}}, 'first': module} from <probe>/probe.txt (+ opprobe.txt). With the
    op check WRONG, each op capsule is a WRONG capsule too (gated=no: the op check judged the run's own call)."""
    out = {"rows": [], "result": None, "op_result": None, "wrong": {}, "first": None, "dir": d}
    f = os.path.join(d, "probe.txt")
    txt = open(f).read().splitlines() if os.path.isfile(f) else []
    for ln in txt:
        m = ROW.match(ln)
        if m:
            out["rows"].append((m.group(1), m.group(2), m.group(3), m.group(4),
                                int(m.group(5) or 0), int(m.group(6) or 0)))
        elif ln.startswith("MODULE_PROBE_RESULT="):
            out["result"] = ln.strip()
    f = os.path.join(d, "opprobe.txt")
    for ln in (open(f).read().splitlines() if os.path.isfile(f) else []):
        if ln.startswith("OP_PROBE_RESULT="):
            out["op_result"] = ln.strip()
    for mod in sorted({r[0] for r in out["rows"]}):
        base = [r for r in out["rows"] if r[0] == mod and r[1] in ("stock", "dynamic")]
        st = {(r[1], r[2]): r[3] for r in base}
        if "WRONG" not in st.values():
            continue
        if st.get(("stock", "none")) == "WRONG":
            gated = "no"
        elif any(st.get(("stock", c)) == "WRONG" for c in ("side-stream", "process")):
            gated = "contention"
        elif st.get(("dynamic", "none")) == "WRONG":
            gated = "dynamic"
        else:
            gated = "dynamic+contention"
        modes = [c for (v, c), x in st.items() if x == "WRONG"]
        fixed = sorted({r[1] for r in out["rows"] if r[0] == mod and r[1] not in ("stock", "dynamic")
                        and r[2] in modes and r[3] == "CLEAN"})
        worst = max(base, key=lambda r: (r[3] == "WRONG", r[4] / float(r[5] or 1)))
        out["wrong"][mod] = {"gated": gated, "modes": modes, "fixed_by": fixed, "bad": worst[4], "n": worst[5]}
    if (out["op_result"] or "").startswith("OP_PROBE_RESULT=WRONG"):
        for c in op_capsules(d):
            out["wrong"][c] = {"gated": "no", "modes": ["none"], "fixed_by": [], "bad": 1, "n": 1, "op": True}
    m = re.search(r"MODULE_PROBE_RESULT=WRONG module=(\S+)", out["result"] or "")
    out["first"] = m.group(1) if m else (sorted(out["wrong"], key=lambda k: -out["wrong"][k]["bad"])[:1] or [None])[0]
    return out


def replay_mode(probe, module=None):
    """(contend, dynamic) the probe's WRONG rows need: the contention mode it failed in (side-stream before process),
    and --dynamic when only the dynamic compile failed."""
    w = probe["wrong"].get(module or probe["first"]) or {}
    modes = w.get("modes") or []
    contend = next((c for c in ("side-stream", "process") if c in modes), "none") if w.get("gated") != "no" else "none"
    if w.get("gated") == "no" and "none" not in modes:
        contend = modes[0] if modes else "none"
    return contend, "dynamic" in (w.get("gated") or "")


def capsule_of(probe, mod):
    if is_op(mod):
        return os.path.join(probe["dir"], "A", "%s.pt" % mod)
    return os.path.join(probe["dir"], "A", "modcheck_%s.pt" % mod)


def parse_cands(s):
    """'<name>=<VAR=V ...>;...' (ENV_ARMS' syntax) -> [(name, env string)]."""
    out = []
    for x in (s or "").split(";"):
        x = x.strip()
        if x and "=" in x:
            out.append((x.split("=", 1)[0].strip(), x.split("=", 1)[1].strip()))
    return out


# ---- processes ---------------------------------------------------------------------------------------------------

def gpu_list(spec):
    if spec and spec != "all":
        return [int(g) for g in spec.split(",") if g.strip() != ""]
    try:
        import torch
        n = torch.cuda.device_count()
    except Exception:                                                  # noqa: BLE001
        n = 0
    if not n:
        n = len([d for d in glob.glob("/dev/dri/renderD*")]) or 1
    return list(range(n))


def pool(tasks, gpus, fn):
    """Run fn(task, gpu) for every task, one at a time per GPU, all GPUs at once; -> results in task order."""
    res, nxt, lock = [None] * len(tasks), [0], threading.Lock()

    def body(g):
        while True:
            with lock:
                if nxt[0] >= len(tasks):
                    return
                i = nxt[0]
                nxt[0] += 1
            try:
                res[i] = fn(tasks[i], g)
            except Exception as e:                                     # noqa: BLE001 -- one task, not the job
                res[i] = {"error": "%s: %s" % (type(e).__name__, e)}
    th = [threading.Thread(target=body, args=(g,)) for g in gpus]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res


def sh(cmd, gpu, logf, timeout, env_extra=""):
    """bash -c '<env_extra> <cmd>' on one GPU, output to logf; -> (rc, text, seconds)."""
    env = dict(os.environ)
    if gpu is not None:
        env["HIP_VISIBLE_DEVICES"] = str(gpu)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("ROCR_VISIBLE_DEVICES", None)
    full = (env_extra + " " if env_extra else "") + cmd
    t0 = time.time()
    with open(logf, "w") as fh:
        fh.write("# %s\n" % full)
        fh.flush()
        try:
            rc = subprocess.run(["bash", "-c", full], env=env, stdout=fh, stderr=subprocess.STDOUT,
                                timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "TIMEOUT"
    return rc, open(logf, errors="replace").read(), time.time() - t0


def env_prefix(env):
    """A candidate's environment as a command prefix: 'VAR=V ...' -> 'env VAR=V ...'; 'source:<file>' -> sourced."""
    env = (env or "").strip()
    if not env:
        return ""
    if env.startswith("source:"):
        return "source %s;" % shlex.quote(env[len("source:"):])
    return "env " + env


# ---- deepen ------------------------------------------------------------------------------------------------------

def record_keys(cap, out, gpu):
    """The GEMM keys one call of the capsule dispatches, as TunableOp names them (its untuned record)."""
    d = os.path.join(out, "keys_" + os.path.splitext(os.path.basename(cap))[0])
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "untuned*.csv")):
        os.remove(f)
    prof = os.path.join(d, "prof64.log")
    if os.path.isfile(prof):
        os.remove(prof)
    env = ("PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_RECORD_UNTUNED=1 "
           "PYTORCH_TUNABLEOP_UNTUNED_FILENAME=%s PYTORCH_TUNABLEOP_FILENAME=%s HIPBLASLT_LOG_MASK=64 "
           "HIPBLASLT_LOG_FILE=%s" % (os.path.join(d, "untuned.csv"), os.path.join(d, "none.csv"), prof))
    rc, txt, secs = sh("python3 %s --worker once %s %s" % (os.path.join(HERE, "gemm_solution_sweep.py"), shlex.quote(cap),
                                                          os.path.join(d, "info.json")),
                       gpu, os.path.join(d, "record.log"), 1800, "env " + env)
    keys = []
    for uf in sorted(glob.glob(os.path.join(d, "untuned*.csv"))):
        for ln in open(uf).read().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 2 and p[0] and p[0] != "Validator" and not p[0].startswith("#"):
                k = "%s,%s" % (p[0], p[1])
                if k not in keys:
                    keys.append(k)
    # the solution the default heuristic dispatches per key (the log is complete once the process has exited)
    dflt = {}
    try:
        import gemm_solution_sweep as gs
        rows = gs.parse_prof(open(prof).read()) if os.path.isfile(prof) else []
        for k in keys:
            ss = gs.solutions_for(rows, k.split(",", 1)[1])
            dflt[k] = ss.pop() if len(ss) == 1 else (sorted(ss) or [None])[-1]
    except Exception:                                                  # noqa: BLE001 -- the keys stand without it
        pass
    return {"keys": keys, "defaults": dflt, "rc": rc, "seconds": round(secs), "error": None if rc == 0 else
            " | ".join(txt.strip().splitlines()[-3:])[:300]}


def solsweep_lines(txt):
    pick = lambda p: next((l.strip() for l in reversed(txt.splitlines()) if l.startswith(p)), None)  # noqa: E731
    return {"result": pick("SOLSWEEP_RESULT="), "pin_check": pick("SOLSWEEP_PIN_CHECK="),
            "workaround": pick("SOLSWEEP_WORKAROUND "), "time": pick("SOLSWEEP_TIME ")}


def merge_pins(sweeps, out, ordinals=8):
    """One TunableOp results file pinning every swept key: the union of the sweeps' pin files."""
    vals, rows = None, []
    for s in sweeps:
        f = os.path.join(s["out"], "solsweep_pins.csv")
        if not os.path.isfile(f):
            continue
        for ln in open(f).read().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if p[0] == "Validator":
                if vals is None:
                    vals = []
                if ln not in vals:
                    vals.append(ln)
            elif len(p) >= 3 and p[0] and not any(r.split(",")[:2] == p[:2] for r in rows):
                rows.append(ln)
    if not rows:
        return None, []
    txt = "\n".join((vals or []) + rows) + "\n"
    base = os.path.join(out, "kernel_pins.csv")
    for f in [base] + [os.path.join(out, "kernel_pins%d.csv" % o) for o in range(ordinals)]:
        with open(f, "w") as fh:
            fh.write(txt)
    return base, rows


def wrong_kernels(sweeps):
    """The keys whose DEFAULT solution failed, worst first: {key, op, sol, kernel, bad, n, results, capsule}."""
    out = []
    for s in sweeps:
        f = os.path.join(s["out"], "solsweep.json")
        if not os.path.isfile(f):
            continue
        j = json.load(open(f))
        kr = j.get("key_results") or {}
        for r in j.get("rows", []):
            if r.get("default") and r.get("verdict") == "WRONG":
                out.append({"key": r["key"], "op": r["key"].split(",")[0], "sol": r["sol"], "kernel": r.get("kernel"),
                            "bad": r.get("bad", 0), "n": r.get("n", 0), "nondet": r.get("nondet", 0),
                            "results": kr.get(r["key"]) or [],
                            "capsule": s["capsule"], "module": s["module"]})
    out.sort(key=lambda w: -(w["bad"] / float(w["n"] or 1)))
    return out


def defaults_of(sweeps):
    d = {}
    for s in sweeps:
        f = os.path.join(s["out"], "solsweep.json")
        if os.path.isfile(f):
            d.update((json.load(open(f)).get("meta") or {}).get("default") or {})
    return d


def kernel_tag(w):
    return "sol%s" % w["sol"]


def list_mutations(kernel, trial, work, gpu=None):
    """native_sweep --list: {mutation name: site count} (a mutator that proposes nothing is absent)."""
    os.makedirs(work, exist_ok=True)
    rc, txt, _ = sh("python3 %s --cmd %s --patch-kernel %s --list --mutate-no-identity --workdir %s"
                    % (os.path.join(HERE, "native_sweep.py"), shlex.quote(trial), shlex.quote(kernel),
                       shlex.quote(os.path.join(work, "list"))), gpu, os.path.join(work, "list.log"), 1800)
    names = {}
    for ln in txt.splitlines():
        m = re.match(r"^  (\S+)\s+(FAIL|\d+)\s", ln)
        if m and m.group(2) != "FAIL" and int(m.group(2)) > 0:
            names[m.group(1)] = int(m.group(2))
    return names, txt


def run_native(kernel, trial, only, work, gpu, asm_dir, timeout=None):
    """One native_sweep process (its own stock baseline first), the mutations `only`, on one GPU -> its report rows."""
    os.makedirs(work, exist_ok=True)
    rep = os.path.join(work, "report.json")
    cmd = ("python3 %s --cmd %s --patch-kernel %s %s --mutate-no-identity --report %s --asm-dir %s --workdir %s%s"
           % (os.path.join(HERE, "native_sweep.py"), shlex.quote(trial), shlex.quote(kernel),
              " ".join("--mutate-only %s" % shlex.quote(o) for o in only), rep, asm_dir,
              os.path.join(work, "w"), " --timeout %d" % timeout if timeout else ""))
    rc, txt, secs = sh(cmd, gpu, os.path.join(work, "sweep.log"), 4 * 3600)
    j = json.load(open(rep)) if os.path.isfile(rep) else {}
    base = j.get("baseline") or {}
    rows = j.get("rows") or []
    for r in rows:
        r["baseline"] = "%s/%s" % (base.get("hits"), base.get("runs"))
        r["gpu"] = gpu
    if not rows:
        last = next((l for l in reversed(txt.splitlines()) if l.startswith("NATIVE_SWEEP_RESULT=")), None)
        rows = [{"name": o, "outcome": "NO_BASELINE" if last and "NO_BASELINE" in last else "ERROR",
                 "hits": None, "runs": None, "baseline": "%s/%s" % (base.get("hits"), base.get("runs")),
                 "error": last or " | ".join(txt.strip().splitlines()[-2:])[:200], "addrs": [], "sites": 0}
                for o in only]
    return rows


def mutation_spec(kernel, name, work):
    """(selector, payload, addrs) of one mutation of this kernel (the registry's, as the sweep applied it)."""
    import kernel_mutations as km
    import kernel_patch as kp
    os.makedirs(os.path.join(work, "spec"), exist_ok=True)
    t = kp.PatchTarget(kernel, None, None, os.path.join(work, "spec"))
    for m in km.kernel_mutations(km.MutationSpec.from_target(t), only=[name]):
        if m.name == name:
            sites = t.select(m.selector, m.opts)
            return m.selector, m.payload, ["0x%X" % s.addr for s in sites]
    return None, None, []


def build_overlay(kernel, name, out):
    """fix_overlay.py for one CLEAN mutation -> (libpath, readback line)."""
    sel, pay, addrs = mutation_spec(kernel, name, out)
    if not sel:
        return None, "no such mutation %s" % name
    d = os.path.join(out, "overlay_" + re.sub(r"[^\w.-]+", "_", name))
    args = ["python3", os.path.join(HERE, "fix_overlay.py"), "--out", d, "--kernel", kernel, "--selector", sel,
            "--payload", pay]
    if sel == "addrs":
        for a in addrs:
            args += ["--addr", a]
    p = subprocess.run(args, capture_output=True, text=True)
    txt = p.stdout + p.stderr
    open(os.path.join(out, "overlay_%s.log" % re.sub(r"[^\w.-]+", "_", name)), "w").write(txt)
    lib = next((l.split("=", 1)[1].split()[0] for l in txt.splitlines() if l.startswith("LIBPATH=")), None)
    rb = next((l for l in txt.splitlines() if l.startswith("READBACK=")), "READBACK=? (rc=%s)" % p.returncode)
    return (lib if p.returncode == 0 else None), rb


def outcome(r):
    o = r.get("outcome")
    return "WRONG" if o == "NAN" else o


def deepen(a):
    t0 = time.time()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    probe = read_probe(os.path.abspath(a.probe))
    res = {"probe": probe["dir"], "probe_result": probe["result"], "op_result": probe["op_result"],
           "wrong_modules": probe["wrong"], "first": a.module or probe["first"], "sweeps": [], "candidates": {},
           "patch": None, "kdiff": None, "timing": {}}
    jf = os.path.join(out, "deepen.json")

    def save():
        res["timing"]["total"] = round(time.time() - t0)
        json.dump(res, open(jf, "w"), indent=1)

    # the capsule that fails most often first: it sweeps the keys it shares with the others (more power per iteration)
    mods = sorted(probe["wrong"], key=lambda m: (-probe["wrong"][m]["bad"] / float(probe["wrong"][m]["n"] or 1),
                                                 m != res["first"]))
    if a.module:
        mods = [a.module] + [m for m in mods if m != a.module]
    mods = [m for m in mods if os.path.isfile(capsule_of(probe, m))]
    gpus = gpu_list(a.gpus)
    opcaps = [m for m in mods if is_op(m)]
    if (probe["op_result"] or "").startswith("OP_PROBE_RESULT=WRONG"):
        res["op"] = op_from_probe(probe)
        if not opcaps:
            # no op capsule (over the size cap, or an older probe): the solution its shapes dispatch on random data
            log("KERNEL_DEEPEN_OP no op capsule in %s/A (opcheck_*.pt): the op re-run on random data of its shapes"
                % probe["dir"])
            res["op"] = op_identify(probe, out, gpus[0])
        save()
    if not mods:
        save()
        if res.get("op"):
            o = res["op"]
            log("KERNEL_DEEPEN_RESULT=OP op=%s shapes=%s sol=%s near=%s kernel=%s json=%s  (no module capsule: the "
                "op case -- kernel-lane.md *The op case*)" % (o.get("op"), o.get("shapes"), o.get("sol") or "?",
                                                               o.get("near") or "-", (o.get("kernel") or "?")[:160], jf))
            return 0
        log("KERNEL_DEEPEN_RESULT=NO_TARGET  (no WRONG module capsule and no WRONG op in %s: %s)" % (
            probe["dir"], probe["result"] or "no probe.txt"))
        return 1
    contend, dynamic = replay_mode(probe, res["first"])
    contend = a.contend or contend
    dynamic = a.dynamic or dynamic
    res.update(contend=contend, dynamic=dynamic, gated=probe["wrong"][mods[0]]["gated"], modules=mods)
    log("KERNEL_DEEPEN probe=%s modules=%s gated=%s contend=%s dynamic=%s gpus=%s" % (
        os.path.basename(probe["dir"]), ",".join(mods), res["gated"], contend, int(dynamic), ",".join(map(str, gpus))))

    # wrong only as training compiles it (dynamic shapes): a compiled kernel, whatever GEMMs the module also runs
    if "dynamic" in (res["gated"] or ""):
        return deepen_compiled(a, res, probe, mods, contend, dynamic, save)

    # 1. which GEMM keys each WRONG capsule dispatches
    t = time.time()
    recs = pool(mods, gpus, lambda m, g: record_keys(capsule_of(probe, m), out, g))
    res["keys"] = {m: r.get("keys", []) for m, r in zip(mods, recs)}
    res["timing"]["keys"] = round(time.time() - t)
    res["defaults"] = {m: r.get("defaults") or {} for m, r in zip(mods, recs)}
    for m, r in zip(mods, recs):
        log("KERNEL_DEEPEN_KEYS module=%s keys=%d%s%s" % (
            m, len(r.get("keys", [])), "".join(" %s:sol=%s" % (k, (r.get("defaults") or {}).get(k)) for k in
                                               r.get("keys", [])) if is_op(m) else "",
            " error=%s" % r["error"] if r.get("error") else ""))
        if is_op(m) and res.get("op") is not None and r.get("keys"):
            k0 = r["keys"][0]
            res["op"].update(capsule=capsule_of(probe, m), key=k0, sol=(r.get("defaults") or {}).get(k0))
            log("KERNEL_DEEPEN_OP capsule=%s op=%s shapes=%s key=%s sol=%s near=%s first_bad_bytes=%s" % (
                os.path.basename(capsule_of(probe, m)), res["op"].get("op"), res["op"].get("shapes"), k0,
                res["op"].get("sol"), res["op"].get("near") or "-", res["op"].get("first_bad_bytes") or "-"))
    rargs = "--dynamic" if dynamic else ""
    allkeys = [k for m in mods for k in res["keys"][m]]
    # an op capsule WRONG in every one of a few replays, bit-identical, is deterministic: the sweep needs no more
    # iterations than that to tell WRONG from CLEAN (a huge output's replay costs a large fraction of a second per iteration)
    iters = {}
    for m in [m for m in mods if is_op(m) and res["keys"].get(m)]:
        r = op_rate(capsule_of(probe, m), out, gpus[0], a.op_iters)
        res.setdefault("op_rate", {})[m] = r
        det = r.get("n") and r["bad"] == r["n"] and r.get("identical") == r["n"]
        iters[m] = a.op_iters if det and not a.patch_deterministic else a.iters
        log("KERNEL_DEEPEN_OP_RATE capsule=%s bad=%s/%s identical=%s/%s deterministic=%s -> sweep iters=%d%s" % (
            m, r.get("bad"), r.get("n"), r.get("identical"), r.get("n"), "yes" if det else "no", iters[m],
            " (%s)" % r["line"][:160] if r.get("line") else ""))
    if not allkeys:
        return deepen_compiled(a, res, probe, mods, contend, dynamic, save)

    # 2. one sweep over every key: a greedy cover of the capsules
    covered, plan = set(), []
    for m in mods:
        new = [k for k in res["keys"][m] if k not in covered]
        if new:
            plan.append((m, new))
            covered.update(new)
    for m in mods:
        if m not in [p[0] for p in plan]:
            log("KERNEL_DEEPEN_COVER module=%s keys=%d all swept with %s" % (m, len(res["keys"][m]), plan[0][0]))
    share = [gpus[i::len(plan)] for i in range(len(plan))] if len(plan) <= len(gpus) else [gpus] * len(plan)
    t = time.time()
    procs = []
    for (m, keys), gs in zip(plan, share):
        so = os.path.join(out, "solsweep_" + m)
        lf = os.path.join(out, "solsweep_%s.log" % m)
        if not a.fresh and os.path.isfile(os.path.join(so, "solsweep.json")) and os.path.isfile(lf) \
                and solsweep_lines(open(lf, errors="replace").read())["result"]:
            log("KERNEL_DEEPEN_SWEEP module=%s keys=%d reused %s (--fresh: sweep again)" % (m, len(keys), lf))
            procs.append((m, keys, so, lf, None))
            continue
        krx = "^(%s)$" % "|".join(re.escape(k) for k in keys)
        args = ["python3", os.path.join(HERE, "gemm_solution_sweep.py"), capsule_of(probe, m), "--contend",
                contend, "--iters", str(iters.get(m, a.iters)), "--max-per-key", str(a.max_per_key), "--budget-min",
                str(a.budget_min), "--gpus", ",".join(map(str, gs)), "--out", so]
        if len(plan) > 1 or len(keys) < len(res["keys"][m]):
            args += ["--keys", krx]
        if rargs:
            args += ["--replay-args", rargs]
        procs.append((m, keys, so, lf, subprocess.Popen(args, stdout=open(lf, "w"), stderr=subprocess.STDOUT)))
        log("KERNEL_DEEPEN_SWEEP module=%s keys=%d gpus=%s log=%s" % (m, len(keys), ",".join(map(str, gs)), lf))
    for m, keys, so, lf, p in procs:
        if p is not None:
            p.wait()
        ln = solsweep_lines(open(lf, errors="replace").read())
        res["sweeps"].append(dict(module=m, capsule=capsule_of(probe, m), keys=keys, out=so, log=lf,
                                  rc=p.returncode if p is not None else "reused", **ln))
    res["timing"]["solsweep"] = round(time.time() - t)
    pin, pinrows = merge_pins(res["sweeps"], out)
    res["pin_file"] = pin
    dflt = defaults_of(res["sweeps"])
    num = lambda v: (re.findall(r"\d+", str(v)) or [str(v)])[-1]              # noqa: E731 -- Gemm_Hipblaslt_<n>
    changed = [r for r in pinrows if num(dflt.get(",".join(r.split(",")[:2]))) != num(r.split(",")[2].strip())]
    res["pins"] = [{"key": ",".join(r.split(",")[:2]), "sol": r.split(",")[2].strip(),
                    "default": dflt.get(",".join(r.split(",")[:2]))} for r in pinrows]
    # a sweep with a key no candidate computes right ships no pin file: the others' pins are still a candidate (the
    # fix job judges it on every capsule)
    clean_pin = any((s.get("pin_check") or "").startswith("SOLSWEEP_PIN_CHECK=CLEAN") for s in res["sweeps"])
    if pin and changed and clean_pin:
        res["candidates"]["pin"] = "PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=%s" % pin
    save()

    # 3. the patch sweep on the WRONG family's default kernel(s)
    wk = wrong_kernels(res["sweeps"])
    res["wrong_kernels"] = wk
    if (res.get("op") or {}).get("key"):
        o = res["op"]
        o["kernel"] = next((w["kernel"] for w in wk if w["key"] == o["key"]), None) or o.get("kernel")
        if o.get("sol") is None:
            o["sol"] = next((w["sol"] for w in wk if w["key"] == o["key"]), None)
    res["patch"] = []
    for w in ([] if a.no_patch else wk[:a.patch_top]):
        if is_op(w.get("module")) and not a.patch_deterministic and w["n"] and w["bad"] == w["n"] \
                and not w.get("nondet") and (res.get("op") or {}).get("near"):
            log("KERNEL_DEEPEN_PATCH_SKIP sol=%s bad=%s/%s nondet=0 near=%s: WRONG in every iteration, bit-identical, "
                "at a bound -- a wait / barrier mutation addresses a race (PATCH_DETERMINISTIC=1: run it anyway)"
                % (w["sol"], w["bad"], w["n"], res["op"]["near"]))
            res["patch"].append({"key": w["key"], "sol": w["sol"], "kernel": w["kernel"], "rows": [], "minimal": [],
                                 "skipped": "deterministic bound"})
            continue
        t = time.time()
        try:
            pr = patch_sweep(a, w, out, gpus, contend, dynamic)
        except Exception as e:                                         # noqa: BLE001 -- keep the sweep's result
            pr = {"key": w["key"], "sol": w["sol"], "kernel": w["kernel"], "rows": [], "minimal": [],
                  "error": "%s: %s" % (type(e).__name__, e)}
        pr["seconds"] = round(time.time() - t)
        res["patch"].append(pr)
        if pr.get("overlay"):
            res["candidates"]["patch" if len(res["patch"]) == 1 else "patch_%s" % kernel_tag(w)] = \
                "HIPBLASLT_TENSILE_LIBPATH=%s TENSILE_LIBPATH=%s" % (pr["overlay"], pr["overlay"])
        save()
    res["timing"]["patch"] = sum(p.get("seconds", 0) for p in res["patch"])
    for n, e in parse_cands(a.cands):
        res["candidates"].setdefault(n, e)
    save()
    summary(res)
    if not res.get("wrong_kernels"):
        # every GEMM of the module is right: the wrong kernel is another one (a compiled / Triton kernel beside the
        # module's Linears, 2026-12-17) -- the kernel diff next
        log("KERNEL_DEEPEN no WRONG GEMM solution: the kernel diff on the module's other kernels")
        return deepen_compiled(a, res, probe, mods, contend, dynamic, save)
    return 0


def op_rate(cap, out, gpu, iters):
    """The op capsule's stock replay, a few iterations: {bad, n, identical, line}."""
    d = os.path.join(out, "rate_" + os.path.splitext(os.path.basename(cap))[0])
    os.makedirs(d, exist_ok=True)
    rc, txt, secs = sh("python3 %s %s --iters %d" % (os.path.join(HERE, "modcheck_replay.py"), shlex.quote(cap), iters),
                       gpu, os.path.join(d, "replay.log"), 1800)
    mm = list(RES.finditer(txt))
    ident = re.search(r"^MODCHECK_REPLAY result=out .*?identical=(\d+)/(\d+)", txt, re.M)
    if not mm:
        return {"bad": None, "n": None, "identical": None, "seconds": round(secs), "rc": rc,
                "line": " | ".join(txt.strip().splitlines()[-2:])[:300]}
    return {"verdict": mm[-1].group(1), "bad": int(mm[-1].group(2)), "n": int(mm[-1].group(3)),
            "identical": int(ident.group(1)) if ident else None, "seconds": round(secs), "line": mm[-1].group(0)}


def patch_sweep(a, w, out, gpus, contend, dynamic):
    d = os.path.join(out, "patch_" + kernel_tag(w))
    asm = os.path.join(d, "asm")
    os.makedirs(asm, exist_ok=True)
    trial = "python3 %s %s --contend %s --iters %d%s%s" % (
        os.path.join(HERE, "modcheck_replay.py"), shlex.quote(w["capsule"]), contend, a.patch_iters,
        " --results %s" % ",".join(w["results"]) if w["results"] else "", " --dynamic" if dynamic else "")
    pr = {"key": w["key"], "sol": w["sol"], "kernel": w["kernel"], "trial": trial, "rows": [], "minimal": [],
          "dir": d}
    if not w.get("kernel"):
        pr["error"] = "no kernel name for solution %s (catalog)" % w["sol"]
        return pr
    avail, txt = list_mutations(w["kernel"], trial, d, gpus[0])
    pr["listed"] = avail
    want = [m for pair in PAIRS for m in pair] + SINGLES
    run = [m for m in want if m in avail]
    log("KERNEL_DEEPEN_PATCH_PLAN key=%s sol=%s mutators=%s (absent: %s)" % (
        w["key"].split(",")[0], w["sol"], ",".join(run) or "-", ",".join(m for m in want if m not in avail) or "-"))
    rows = pool(run, gpus, lambda m, g: run_native(w["kernel"], trial, [m], os.path.join(d, m.replace("+", "_")), g, asm))
    pr["rows"] = [r for rs in rows for r in (rs if isinstance(rs, list) else [dict(rs, name="?", outcome="ERROR")])]
    by = {r["name"]: r for r in pr["rows"]}
    # localise the weakest CLEAN mutator that has a per-site form (lgkmcnt0 before vmcnt0 before the back edges)
    # (a CLEAN barrier variant alone has no per-site form: its whole row is the minimal one)
    loc = next((m for m in ("lgkmcnt0", "vmcnt0", "sbarrier_backjump") if outcome(by.get(m, {})) == "CLEAN"), None)
    if loc:
        sites = [n for n in avail if n.startswith(EACH[loc] + "@")][:a.localise_max]   # the listing names them
        if sites:
            groups = [sites[i::len(gpus)] for i in range(min(len(gpus), len(sites)))]
            log("KERNEL_DEEPEN_LOCALISE mutator=%s sites=%d gpus=%d" % (EACH[loc], len(sites), len(groups)))
            rr = pool(groups, gpus, lambda s, g: run_native(w["kernel"], trial, s, os.path.join(
                d, "each_%d" % g), g, asm))
            pr["rows"] += [r for rs in rr for r in (rs if isinstance(rs, list) else [])]
    by = {r["name"]: r for r in pr["rows"]}
    each_clean = [r for r in pr["rows"] if "@" in r["name"] and outcome(r) == "CLEAN"]
    whole_clean = [r for r in pr["rows"] if "@" not in r["name"] and outcome(r) == "CLEAN"]
    if each_clean:
        pr["minimal"] = [r["name"] for r in each_clean]
    elif whole_clean:
        # the weakest whole row that cleared it: fewest sites, a weaker member of a pair first
        weak = [p[0] for p in PAIRS] + SINGLES
        pr["minimal"] = [min(whole_clean, key=lambda r: (r["name"] not in weak, r.get("sites") or 0))["name"]]
    if pr["minimal"]:
        name = pr["minimal"][0]
        if len(pr["minimal"]) > 1:
            # several sites each clear it alone: the overlay patches the first (each one is a fix)
            pr["note"] = "%d sites each clear it alone; overlay = %s" % (len(pr["minimal"]), name)
        try:
            lib, rb = build_overlay(w["kernel"], name, d)
        except Exception as e:                                         # noqa: BLE001 -- the rows stand without it
            lib, rb = None, "READBACK=ERROR %s: %s" % (type(e).__name__, e)
        pr["overlay"], pr["readback"], pr["overlay_of"] = lib, rb, name
        pr["sites"] = by.get(name, {}).get("addrs") or []
    return pr


OPLINE = re.compile(r"^OP_PROBE op=(\S+) .*?shapes=(\[.*?\]\]) dtype=(\w+)")


def op_from_probe(probe):
    """The op line of the op check: {op, shapes, dtype, near, first_bad_bytes, line}."""
    rl = probe["op_result"] or ""
    op = (re.search(r"\bop=(\S+)", rl) or [None, None])[1]
    shapes = (re.search(r"\bshapes=(\[.*?\]\])", rl) or [None, None])[1]
    dtype = None
    f = os.path.join(probe["dir"], "opprobe.txt")
    for ln in (open(f).read().splitlines() if os.path.isfile(f) else []):
        m = OPLINE.match(ln)
        if m and m.group(1) == op and (shapes is None or m.group(2) == shapes) and ln.rstrip().endswith("WRONG"):
            shapes, dtype = m.group(2), m.group(3)
            break
    return {"op": op, "shapes": shapes, "dtype": dtype or "bfloat16", "line": rl,
            "near": (re.search(r"\bnear=(\S+)", rl) or [None, None])[1],
            "first_bad_bytes": (re.search(r"\bfirst_bad_bytes=(\d+)", rl) or [None, None])[1]}


def op_identify(probe, out, gpu):
    """The op case (no capsule): the op the op check found WRONG, re-run once on random data of its shapes under the
    hipBLASLt profile log -> the solution it dispatches and its kernel name (and the bound the check flagged)."""
    rl = probe["op_result"]
    op = (re.search(r"\bop=(\S+)", rl) or [None, None])[1]
    shapes, dtype = (re.search(r"\bshapes=(\[.*?\]\])", rl) or [None, None])[1], None
    f = os.path.join(probe["dir"], "opprobe.txt")
    for ln in (open(f).read().splitlines() if os.path.isfile(f) else []):
        m = OPLINE.match(ln)
        if m and m.group(1) == op and (shapes is None or m.group(2) == shapes) and ln.rstrip().endswith("WRONG"):
            shapes, dtype = m.group(2), m.group(3)
            break
    r = {"op": op, "shapes": shapes, "dtype": dtype or "bfloat16", "line": rl,
         "near": (re.search(r"\bnear=(\S+)", rl) or [None, None])[1],
         "first_bad_bytes": (re.search(r"\bfirst_bad_bytes=(\d+)", rl) or [None, None])[1]}
    if not (op and shapes):
        r["error"] = "no op / shapes in %s" % rl
        return r
    d = os.path.join(out, "op")
    os.makedirs(d, exist_ok=True)
    rc, txt, secs = sh("python3 %s opid --op %s --shapes %s --dtype %s --out %s" % (
        os.path.abspath(__file__), shlex.quote(op), shlex.quote(shapes), r["dtype"], os.path.join(d, "opid.json")),
        gpu, os.path.join(d, "opid.log"), 1800,
        "env HIPBLASLT_LOG_MASK=64 HIPBLASLT_LOG_FILE=%s" % os.path.join(d, "prof64.log"))
    j = json.load(open(os.path.join(d, "opid.json"))) if os.path.isfile(os.path.join(d, "opid.json")) else {}
    if j and j.get("sol") is None and os.path.isfile(os.path.join(d, "prof64.log")):
        # hipBLASLt writes its log at exit: read here, after the worker ended
        import gemm_solution_sweep as gs
        rows = gs.parse_prof(open(os.path.join(d, "prof64.log")).read())
        sols = sorted({x.get("solution_index") for x in rows if x.get("solution_index") is not None})
        if sols:
            j["sols"], j["sol"] = sols, sols[-1]
            try:
                j["kernel"] = gs.load_catalog(j.get("arch") or "").get(j["sol"])
            except Exception:                                          # noqa: BLE001
                pass
    r.update({k: j.get(k) for k in ("sol", "sols", "kernel", "arch")})
    r["seconds"] = round(secs)
    if not j:
        r["error"] = " | ".join(txt.strip().splitlines()[-3:])[:300]
    log("KERNEL_DEEPEN_OP op=%s shapes=%s dtype=%s sol=%s near=%s first_bad_bytes=%s kernel=%s%s" % (
        op, shapes, r["dtype"], r.get("sol"), r["near"] or "-", r["first_bad_bytes"] or "-", r.get("kernel") or "?",
        " error=" + r["error"] if r.get("error") else ""))
    return r


def opid(a):
    """Worker: run the op once on random data of the recorded shapes (under the hipBLASLt profile log set by the
    caller), then read the dispatched solution and its kernel name."""
    import torch
    sys.path.insert(0, HERE)
    import gemm_solution_sweep as gs
    shapes = json.loads(a.shapes)
    dt = getattr(torch, a.dtype)
    ts = [torch.randn(*s, device="cuda", dtype=dt) for s in shapes]
    name = next((p for p in a.op.split(".") if p in ("mm", "addmm", "bmm", "baddbmm")), a.op.split(".")[-1])
    fn = getattr(torch.ops.aten, name)
    fn(*ts)
    torch.cuda.synchronize()
    del ts
    prof = os.environ.get("HIPBLASLT_LOG_FILE")
    rows = gs.parse_prof(open(prof).read()) if prof and os.path.isfile(prof) else []
    sols = sorted({r.get("solution_index") for r in rows if r.get("solution_index") is not None})
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    names = gs.load_catalog(arch) if sols else {}
    sol = sols[-1] if sols else None
    json.dump({"sols": sols, "sol": sol, "kernel": names.get(sol), "arch": arch}, open(a.out, "w"))
    print("OPID sol=%s kernel=%s" % (sol, names.get(sol)))
    return 0


def deepen_compiled(a, res, probe, mods, contend, dynamic, save):
    """No GEMM key: a compiled / Triton module -> the kernel diff (scripts/kernel_diff.py), when it exists."""
    kd = os.path.join(HERE, "kernel_diff.py")
    res["kind"] = "COMPILED"
    for n, e in parse_cands(a.cands):
        res["candidates"].setdefault(n, e)
    if not os.path.isfile(kd):
        save()
        log("KERNEL_DEEPEN_RESULT=COMPILED kdiff=absent  (no GEMM key in %s: a compiled / Triton module; "
            "scripts/kernel_diff.py is not in this tree -- kernel-lane.md *Exceptions*: step7-case-compiled.md) json=%s"
            % (",".join(mods), os.path.join(os.path.abspath(a.out), "deepen.json")))
        return 0
    cap = capsule_of(probe, mods[0])
    kout = os.path.join(os.path.abspath(a.out), "kdiff")
    # kernel_diff.py: <capsule> --a '<bad env>' --b '<good env>' [--dynamic] [--out dir] -- one diff per fixing
    # candidate (stock vs that candidate); it records one call, so no contention option
    cands = parse_cands(a.cands) or [("none", "")]
    lines, runs = [], []
    for n, env in cands:
        args = os.environ.get("KDIFF_ARGS") or "%s --a '' --b %s --out %s%s" % (
            shlex.quote(cap), shlex.quote(env), os.path.join(kout, n), " --dynamic" if dynamic else "")
        rc, txt, secs = sh("python3 %s %s" % (kd, args), None, os.path.join(os.path.abspath(a.out), "kdiff_%s.log" % n), 3600)
        got = [l for l in txt.splitlines() if l.startswith("KERNEL_DIFF")]
        runs.append({"cand": n, "rc": rc, "seconds": round(secs), "args": args, "lines": got[-40:]})
        lines += ["[%s] %s" % (n, l) for l in got]
        if os.environ.get("KDIFF_ARGS"):
            break
    res["kdiff"] = runs
    save()
    for l in [l for l in lines if "KERNEL_DIFF_RESULT=" in l or "KERNEL_DIFF_CAT" in l][-12:]:
        log(l)
    last = next((l for l in reversed(lines) if "KERNEL_DIFF_RESULT=" in l), "no KERNEL_DIFF_RESULT line")
    log("KERNEL_DEEPEN_CANDS='%s'" % ";".join("%s=%s" % kv for kv in res["candidates"].items()))
    log("KERNEL_DEEPEN_RESULT=COMPILED kdiff=%s json=%s" % (last, os.path.join(os.path.abspath(a.out), "deepen.json")))
    return 0


def summary(res):
    for s in res["sweeps"]:
        r = s.get("result") or "SOLSWEEP_RESULT=ERROR (rc=%s, %s)" % (s.get("rc"), s.get("log"))
        log("KERNEL_DEEPEN_SOLSWEEP module=%s keys=%d %s" % (s["module"], len(s["keys"]), r[:600]))
        if s.get("pin_check"):
            log("KERNEL_DEEPEN_PINCHECK module=%s %s" % (s["module"], s["pin_check"][:200]))
    for w in res.get("wrong_kernels", [])[:4]:
        log("KERNEL_DEEPEN_WRONG_DEFAULT key=%s sol=%s bad=%s/%s results=%s kernel=%s" % (
            w["key"], w["sol"], w["bad"], w["n"], ",".join(w["results"]) or "-", (w["kernel"] or "?")[:120]))
    for p in res.get("patch") or []:
        if p.get("skipped"):
            continue
        for r in p["rows"]:
            log("KERNEL_DEEPEN_PATCH sol=%s mut=%s outcome=%s bad=%s/%s base=%s sites=%s changed=%s served=%s%s" % (
                p["sol"], r["name"], outcome(r), r.get("hits"), r.get("runs"), r.get("baseline"), r.get("sites"),
                r.get("changed_insns"), r.get("served"), (" err=" + str(r["error"])[:80]) if r.get("error") else ""))
        log("KERNEL_DEEPEN_PATCH_MIN sol=%s minimal=%s sites=%s overlay=%s %s" % (
            p["sol"], ",".join(p.get("minimal") or []) or "none", ",".join(p.get("sites") or []) or "-",
            p.get("overlay") or "-", p.get("readback") or p.get("error") or ""))
    log("KERNEL_DEEPEN_CANDS='%s'" % ";".join("%s=%s" % kv for kv in res["candidates"].items()))
    wk = res.get("wrong_kernels") or []
    pmin = [m for p in res.get("patch") or [] for m in p.get("minimal") or []]
    o = res.get("op") or {}
    if o.get("capsule"):
        log("KERNEL_DEEPEN_OP_RESULT op=%s key=%s sol=%s near=%s kernel=%s capsule=%s" % (
            o.get("op"), o.get("key"), o.get("sol"), o.get("near") or "-", (o.get("kernel") or next(
                (w["kernel"] for w in wk if w["key"] == o.get("key")), None) or "?")[:160], o["capsule"]))
    log("KERNEL_DEEPEN_RESULT=GEMM wrong_defaults=%s patch_clean=%s pin_file=%s time=%ss json=%s" % (
        ",".join("%s:%s" % (w["op"], w["sol"]) for w in wk) or "none", ",".join(pmin) or "none",
        res.get("pin_file") or "-", res["timing"].get("total"), os.path.join(os.path.dirname(res["sweeps"][0]["out"]),
                                                                            "deepen.json")))


# ---- fix ---------------------------------------------------------------------------------------------------------

RES = re.compile(r"^MODCHECK_REPLAY_RESULT=(\w+) bad=(\d+)/(\d+)(.*)$", re.M)


def fix(a):
    t0 = time.time()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    probe = read_probe(os.path.abspath(a.probe))
    dj = json.load(open(a.deepen)) if a.deepen and os.path.isfile(a.deepen) else {}
    mods = [m for m in (dj.get("modules") or sorted(probe["wrong"], key=lambda m: m != probe["first"]))
            if os.path.isfile(capsule_of(probe, m))]
    if not mods:
        log("KERNEL_FIX_RESULT=NO_REPRO  (no WRONG module capsule in %s)" % probe["dir"])
        return 1
    contend, dynamic = replay_mode(probe, mods[0])
    contend = a.contend or dj.get("contend") or contend
    dynamic = a.dynamic or dj.get("dynamic") or dynamic
    cands = [("stock", "")] + list((dj.get("candidates") or {}).items())
    for n, e in parse_cands(a.cands):
        cands = [c for c in cands if c[0] != n] + [(n, e)]
    gpus = gpu_list(a.gpus)
    tasks = [(c, m, None) for m in mods for c in cands]
    # a patch fixes ONE kernel; the module runs others (another key's default can be WRONG too): the patch is also
    # judged on the results its kernel computes (`<cand>.own`, beside a stock row on the same results)
    pmod = {os.path.abspath(capsule_of(probe, m)): m for m in mods}
    for pr in dj.get("patch") or []:
        name = next((n for n, e in cands if pr.get("overlay") and pr["overlay"] in e), None)
        mm = re.search(r"modcheck_replay\.py (\S+) .*--results (\S+)", pr.get("trial") or "")
        if name and mm and pmod.get(os.path.abspath(mm.group(1).strip("'"))):
            m = pmod[os.path.abspath(mm.group(1).strip("'"))]
            tasks += [(("stock.own", ""), m, mm.group(2)), ((name + ".own", dict(cands)[name]), m, mm.group(2))]
    log("KERNEL_FIX modules=%s candidates=%s contend=%s dynamic=%d iters=%d gpus=%s" % (
        ",".join(mods), ",".join(c[0] for c in cands), contend, int(dynamic), a.iters, ",".join(map(str, gpus))))
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)

    def one(t, g):
        (name, env), m, results = t
        cmd = "python3 %s %s --contend %s --iters %d%s%s" % (os.path.join(HERE, "modcheck_replay.py"),
                                                             shlex.quote(capsule_of(probe, m)), contend, a.iters,
                                                             " --dynamic" if dynamic else "",
                                                             " --results " + results if results else "")
        rc, txt, secs = sh(cmd, g, os.path.join(out, "runs", "%s_%s.log" % (m, name)), a.timeout, env_prefix(env))
        mm = list(RES.finditer(txt))
        r = {"cand": name, "env": env, "module": m, "gpu": g, "seconds": round(secs), "rc": rc, "results": results}
        if mm:
            r.update(verdict=mm[-1].group(1), bad=int(mm[-1].group(2)), n=int(mm[-1].group(3)),
                     line=mm[-1].group(0)[:300])
            if "switch=not-applicable" in mm[-1].group(4):
                r["verdict"] = "NOT_APPLICABLE"
        else:
            r.update(verdict="ERROR", bad=None, n=None, line=" | ".join(txt.strip().splitlines()[-2:])[:300])
        return r
    rows = pool(tasks, gpus, one)
    stock = {r["module"]: r for r in rows if r.get("cand") == "stock"}
    stock_own = {r["module"]: r for r in rows if r.get("cand") == "stock.own"}
    for r in rows:
        s = (stock_own if (r.get("cand") or "").endswith(".own") else stock).get(r.get("module")) or {}
        rate = (s.get("bad") or 0) / float(s.get("n") or 1)
        r["expected"] = round(rate * (r.get("n") or 0), 1)
        if not (r.get("cand") or "").startswith("stock") and r.get("verdict") == "CLEAN" and r["expected"] < MIN_EXPECTED:
            r["verdict"] = "UNDERPOWERED" if s.get("verdict") == "WRONG" else "CLEAN"
    for r in rows:
        log("KERNEL_FIX cand=%s module=%s bad=%s/%s verdict=%s expected=%s time=%ss%s" % (
            r.get("cand"), r.get("module"), r.get("bad"), r.get("n"), r.get("verdict"), r.get("expected"),
            r.get("seconds"), " results=%s" % r["results"] if r.get("results") else ""))
    repro = [m for m in mods if stock.get(m, {}).get("verdict") == "WRONG"]
    clean = []
    for name, _ in cands[1:]:
        mine = [r for r in rows if r.get("cand") == name and r.get("module") in repro]
        # a capsule whose stock rate is too low for N iterations cannot veto (UNDERPOWERED), but one powered CLEAN
        # is needed
        if repro and mine and all(r["verdict"] in ("CLEAN", "UNDERPOWERED") for r in mine) \
                and any(r["verdict"] == "CLEAN" for r in mine):
            clean.append(name)
    order = ["patch", "pin"]
    best = sorted(clean, key=lambda n: (order.index(n) if n in order else 2 + [c[0] for c in cands].index(n)))
    res = {"probe": probe["dir"], "deepen": a.deepen, "modules": mods, "contend": contend, "dynamic": dynamic,
           "iters": a.iters, "candidates": dict(cands[1:]), "rows": rows, "reproduces": repro, "clean": best,
           "best": best[0] if best else None, "seconds": round(time.time() - t0)}
    json.dump(res, open(os.path.join(out, "fix.json"), "w"), indent=1)
    if not repro:
        log("KERNEL_FIX_BEST cand=- (stock CLEAN on every capsule: the reproducer did not fire -- raise --iters)")
    elif best:
        log("KERNEL_FIX_BEST cand=%s clean=%s stock=%s" % (best[0], ",".join(best), " ".join(
            "%s:%s/%s" % (m, stock[m]["bad"], stock[m]["n"]) for m in repro)))
    else:
        log("KERNEL_FIX_BEST cand=- (no candidate CLEAN on every reproducing capsule)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deepen")
    f = sub.add_parser("fix")
    o = sub.add_parser("opid")
    o.add_argument("--op", required=True)
    o.add_argument("--shapes", required=True)
    o.add_argument("--dtype", default="bfloat16")
    o.add_argument("--out", required=True)
    for x in (d, f):
        x.add_argument("--probe", required=True)
        x.add_argument("--out", required=True)
        x.add_argument("--gpus", default="all")
        x.add_argument("--cands", default="")
        x.add_argument("--contend", choices=("none", "side-stream", "process"))
        x.add_argument("--dynamic", action="store_true")
    d.add_argument("--module")
    d.add_argument("--iters", type=int, default=300)
    d.add_argument("--max-per-key", type=int, default=40)
    d.add_argument("--budget-min", type=float, default=30.0)
    d.add_argument("--patch-iters", type=int, default=300)
    d.add_argument("--patch-top", type=int, default=1)
    d.add_argument("--no-patch", action="store_true")
    d.add_argument("--op-iters", type=int, default=20,
                   help="an op capsule: the stock replay's iterations; deterministic there -> the sweep's iterations")
    d.add_argument("--patch-deterministic", action="store_true",
                   help="an op capsule's deterministic WRONG default at a bound: run the patch sweep anyway")
    d.add_argument("--localise-max", type=int, default=16)
    d.add_argument("--fresh", action="store_true", help="sweep again even where a finished sweep is on disk")
    f.add_argument("--deepen")
    f.add_argument("--iters", type=int, default=600)
    f.add_argument("--timeout", type=float, default=1800)
    a = p.parse_args(argv)
    sys.path.insert(0, HERE)
    return {"deepen": deepen, "fix": fix, "opid": opid}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
