#!/usr/bin/env python3
"""Steps 0-6 of the NaN ladder in one command, for the common case (reference/repro-command.md): a NaN / Inf that a
single-process, single-GPU run script prints. Environment, image, wired copy, capture spec, the capture-to-reproducer
job, the check on two other nodes, the ledger -- then ONE digest with what step 7 needs.

    python3 scripts/nd_repro.py start <ARTIFACT_DIR> --run-script <run.sh> --source <model.py> --signal '<NAN_SIGNAL>' \\
        --site <nd profile> --procs-per-gpu 1 --data public|private \\
        [--cmd 'python3 $ND_REPO/<path>/model.py --steps 100 --seed {seed}' [--trial-env 'K=V F=$ND_ART/x{gpu}.csv']] \\
        [--image <ref>] [--env 'K=V ...'] [--docker-as-user 0|1] [--spec <capture.spec>] [--wait SEC]
    python3 scripts/nd_repro.py wait   <ARTIFACT_DIR> [--max SEC]        # repeat while it exits 3
    python3 scripts/nd_repro.py finish <ARTIFACT_DIR> [--verdict V] [--note '<one paragraph for the README>'] [--max SEC]

start   ROUTE=COMMAND, or ROUTE=LADDER <why> with nothing started (exit 2): the case is not this command's. The route is
        read from the run script, the source, the signal and the spec -- route() -- never from a guess: several ranks,
        several processes on a GPU, a magnitude or wrong-value signal, torch.compile in the user's own script, a vLLM /
        SGLang engine without a validated spec all go to the ladder.
        --cmd: the one model command as the run script gives it to the container (needed without a capture.spec beside
        the run script); {seed} and {gpu} differ per trial. The image, its ENV and the run script's literal `-e K=V` are
        read from the Dockerfile and the run script (printed: check them); --image / --env override.
wait    moves on as each job ends: build -> capture-to-reproducer -> two other nodes. A launch that a node's prolog kills
        within seconds is resubmitted without that node. The digest comes with the reproducer; the node check goes on
        behind it. Last line: ND_REPRO=RUNNING <phase> (exit 3) | READY <verdict> | LADDER <result: which file next>.
finish  after you read the digest: confirms the verdict in the package README, adds the note and the node check, packs
        again, ledgers the hand-over. Last line: ND_REPRO=DONE tarball=<..> sha256=<..> nodes=<k>/2.

State: <ARTIFACT_DIR>/repro_state.json; every file is where the ladder puts it, so the ladder can take over at any point.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ND = os.path.join(HERE, "nd")
NGPU = 8
NO_PRIORS = os.environ.get("NUMERIC_DOCTOR_NO_PRIORS") == "1"
NOT_ENV = {"TORCHINDUCTOR_CACHE_DIR", "USER", "LOGNAME", "HOME", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "PATH"}
RANKS = re.compile(r"\btorchrun\b|torch\.distributed\.(?:run|launch)|init_process_group|nproc[-_]per[-_]node|\bmpirun\b|"
                   r"--nnodes|--tp[ =][\"']?(?:[2-9]|\d\d)|tensor_parallel_size\W{1,4}(?:[2-9]|\d\d)\b|\bTP=\$\{\w+:-[2-9]")
SHARE = re.compile(r"\bmp\.(?:spawn|Process|Pool)\b|multiprocessing\.(?:spawn|Process|Pool)|"
                   r"\b\w*(?:PROCS|TRIALS|WORKERS|PER_GPU|COPIES)\w*=\$\{\w+:-(?:[2-9]|\d\d+)\}")
ENGINE = re.compile(r"\bvllm\b|\bsglang\b", re.I)
SPIKES = ["%s: %s" % (k, v) for k in ("grad_norm", "grad norm", "gnorm", "loss") for v in ("150.0", "1000", " 25000.0", "1e+08")]


# ---- decision 1: is this the command's case? ------------------------------------------------------------------------


def spec_lines(text):
    return [ln.split("|", 3) for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def route(run, src, signal, procs, spec=None, framework="RUN", preflight=""):
    """(True, "") or (False, why the ladder). run / src: the texts of the run script and the model source; spec: the
    text of the capture.spec beside the run script, or None."""
    both = run + "\n" + src
    if framework != "RUN":
        return False, "the framework gate says %s (step0-gates.md)" % framework
    m = RANKS.search(both)
    if m:
        return False, "several ranks (%s): step4-distributed.md, step1-serve.md for a TP engine" % m.group(0).strip()
    if not re.search(r"nan|\binf|finite", signal, re.I):
        return False, "the signal is not a NaN / Inf line (a wrong value): step4-explode.md"
    try:
        hit = next((s for s in SPIKES if re.search(signal, s)), None)
    except re.error as e:
        return False, "the signal is not a regex (%s)" % e
    if hit:
        return False, "the signal also fires on a finite magnitude (%r): step4-explode.md" % hit
    m = SHARE.search(both)
    if procs > 1 or m:
        return False, "several processes share a GPU (%s): step1-contention.md" % (m.group(0) if m else "--procs-per-gpu %d" % procs)
    if spec is not None:
        gpus = [ln[0] for ln in spec_lines(spec)]
        if any(not g.isdigit() for g in gpus) or len(set(gpus)) != len(gpus):
            return False, "the capture.spec runs several GPUs or several trials per GPU"
        if not re.search(r"^#.*\bValidated\b", spec, re.M):
            return False, "the capture.spec beside the run script has no `Validated` header: step4-run.md"
    if re.search(r"\btorch\.compile\s*\(|\bmodel\.compile\s*\(", both) and not ENGINE.search(both):
        return False, "torch.compile in the user's own script: step4-compiled.md"
    if ENGINE.search(src) and spec is None:
        return False, "a vLLM / SGLang engine without a capture.spec: step1-serve.md, step4-compiled.md"
    if "NOT RAISED ANYWHERE" in preflight:
        return False, "the preflight finds the signal raised nowhere in the source (capture_preflight.py): check <NAN_SIGNAL>"
    return True, ""


# ---- the setup, read from what the user has -------------------------------------------------------------------------


def header(spec):
    """The knobs of a validated spec's header (its profile and submit lines)."""
    t = " ".join(ln.lstrip("# ").rstrip("\\ ") for ln in spec.splitlines() if ln.startswith("#"))
    out = {}
    for k in ("CAPTURE_ENV", "WAIT_ARMS", "EXTRA_ENV", "LOCATE", "CONTROLS", "DOCKER_AS_USER"):
        m = re.search(r"\b%s=(?:'([^']*)'|\"([^\"]*)\"|(\S+))" % k, t)
        if m:
            v = next(g for g in m.groups() if g is not None)
            if "<" not in v:
                out[k] = v
    return out


def dockerfile(d):
    """(needs a build, its base with a digest or None, {ENV}) of the Dockerfile in d; (False, None, {}) without one."""
    p = os.path.join(d, "Dockerfile")
    if not os.path.isfile(p):
        return False, None, {}
    txt = re.sub(r"\\\n\s*", " ", re.sub(r"(?m)^\s*#.*\n", "", open(p, errors="replace").read()))
    args = dict(re.findall(r"(?m)^ARG\s+(\w+)=(\S+)", txt))
    base = (re.findall(r"(?m)^FROM\s+(\S+)", txt) or [None])[-1]
    if base:
        base = re.sub(r"\$\{?(\w+)\}?", lambda m: args.get(m.group(1), ""), base)
    env = {}
    for ln in re.findall(r"(?m)^ENV\s+(.*)$", txt):
        env.update({k: v.strip("\"'") for k, v in re.findall(r"(\w+)=(\"[^\"]*\"|'[^']*'|\S+)", ln)})
    build = bool(re.search(r"(?m)^(RUN|ADD)\b", txt))
    # a COPY into the image's own tree changes the image; one into the workdir only brings the script nd mounts anyway
    build = build or any(dst.startswith("/") and not dst.startswith("/opt/") for dst in re.findall(r"(?m)^COPY\s+.*\s(\S+)\s*$", txt))
    return build, base, {k: v for k, v in env.items() if k not in NOT_ENV and "$" not in v}


def image_of(run, base):
    """The image reference of the run script: the digest it pins (docker.io/...@sha256:...), else the Dockerfile's base."""
    refs = re.findall(r"(?<![\w./:-])(?:\w+:-)?([\w.][\w./:-]*@sha256:[0-9a-f]{64})", run)
    if refs:
        return refs[-1] if "/" in refs[-1] else base
    m = re.search(r"\bIMAGE=\$\{IMAGE:-([^}\s]+)\}", run)
    return base or (m.group(1) if m else None)


def run_env(run):
    """The literal `-e K=V` (also through a `for kv in K=V ...` list) the run script gives its container."""
    got = re.findall(r"(?:^|\s)(?:-e|--env)[ =][\"']?(\w+)=([^\s\"'$;]+)", run)
    for ln in re.findall(r"\bfor \w+ in ((?:[^;\n]|\\\n)*\w+=(?:[^;\n]|\\\n)*);\s*do\s[^\n]*(?:env|\+=)", run, re.I):      # for kv in A=1 B=2; do envs+=(-e "$kv")
        got += re.findall(r"(?<!\S)(\w+)=([^\s\"'$;]+)(?=\s|$)", ln)
    return {k: v for k, v in got if k not in NOT_ENV}


def make_spec(cmd, trial_env, rel_source, base):
    """8 trials, one per GPU: 6 with the capture on the wired copy, 2 controls on the original."""
    orig, copy = "$ND_REPO/" + rel_source, "$ND_ART/model/" + os.path.basename(rel_source)
    if orig not in cmd:
        raise ValueError("--cmd must run %s (paths as $ND_REPO/..., single-quoted)" % orig)
    out = ["# written by nd_repro.py from: %s" % base]
    for i in range(NGPU):
        sub = lambda s: s.replace("{seed}", str(i)).replace("{gpu}", str(i))      # noqa: E731
        c = sub(cmd)
        out.append("%d|%s|%s|%s" % (i, "cap" if i < NGPU - 2 else "ctl", sub(trial_env), c.replace(orig, copy) if i < NGPU - 2 else c))
    return "\n".join(out) + "\n"


# ---- jobs ------------------------------------------------------------------------------------------------------------


class Run:
    def __init__(self, art):
        self.art = os.path.abspath(art)
        self.sf = os.path.join(self.art, "repro_state.json")
        self.s = json.load(open(self.sf)) if os.path.isfile(self.sf) else {}
        self.env = dict(os.environ, ND_ENV=os.path.join(self.art, "env.sh"))

    def save(self):
        with open(self.sf, "w") as f:
            json.dump(self.s, f, indent=1)

    def lg(self, *a):
        subprocess.run([sys.executable, os.path.join(HERE, "ledger.py"), os.path.join(self.art, "ledger.md"), *a],
                       capture_output=True)

    def sh(self, *a, env=None, timeout=280):
        r = subprocess.run(list(a), capture_output=True, text=True, env=dict(self.env, **(env or {})), timeout=timeout,
                           cwd=REPO)
        return r.returncode, r.stdout + r.stderr

    def submit(self, phase):
        """Submit the phase's job (again, without the nodes that failed to launch it)."""
        s, n = self.s, self.s["tries"].get(phase, 0)
        name = {"build": "build", "capture": "c2r", "nodes": "nodes"}[phase] + (str(n + 1) if n else "")
        bad = list(s["exclude"])
        env = {}
        if phase == "build":
            a, env = ["--gpus", "1", "--time", "01:00:00", "--step", "step1", "--", "build_image.sh"], {"BUILD_DIR": s["build"]}
        elif phase == "capture":
            a, env = ["--gpus", "8", "--exclusive", "--step", "step4", "--", "capture_to_repro.sh"], dict(
                s["knobs"], SPEC=os.path.join(self.art, "capture.spec"), NAN_SIGNAL=s["signal"])
        else:
            a, env = ["--gpus", "8", "--nodes", "2", "--exclusive", "--step", "step6[%s]" % s["group"], "--", "verify_nodes.sh"], {
                "PACKAGE": os.path.join(self.art, "repro-" + s["group"])}
            bad += [s["host"]] if s.get("host") else []
        rc, out = self.sh(ND, "submit", "--name", name, *(["--exclude", ",".join(bad)] if bad else []), *a, env=env)
        s["tries"][phase], s["jobs"][phase] = n + 1, name
        if "ND_JOB=" not in out:
            raise SystemExit("ND_REPRO=LADDER the %s job was not submitted: %s" % (phase, out.strip()[-600:]))
        self.save()

    def poll(self, phase, wait):
        """RUNNING, or the ended job's (state, result line, log). A launch killed within seconds is resubmitted."""
        name = self.s["jobs"][phase]
        rc, out = self.sh(ND, "wait", name, "--max", str(max(1, int(wait))), timeout=wait + 60)
        m = re.search(r"ND_JOB=(\S+) STATE=(\w+).*?LOG=(\S+)", out)
        if rc == 3 or not m or m.group(2) in ("SUBMIT_PENDING", "PENDING", "RUNNING"):
            return "RUNNING"
        job, state, log = m.groups()
        txt = open(log, errors="replace").read() if os.path.isfile(log) else ""
        res = re.findall(r"(?m)^(?:BUILD_RESULT|CAPTURE_TO_REPRO_RESULT|NODES_REPRODUCED)=.*$", txt)
        if not res and not txt.strip():      # the script never ran: its first line is a header
            nodes = self.launch_failure(job.split(":")[-1])
            if nodes and self.s["tries"][phase] < 5:
                self.s["exclude"] = sorted(set(self.s["exclude"]) | set(nodes))
                self.lg("note", {"build": "step1", "capture": "step4"}.get(phase, "step6[%s]" % self.s.get("group", "G1")),
                        "job %s never started on %s (launch failure): resubmitted without it" % (job, ",".join(nodes)))
                self.submit(phase)
                return "RUNNING"
        return state, (res[-1] if res else ""), log

    def launch_failure(self, jid):
        """The nodes of a Slurm job that ended within 15 s of its start without the script running, else []."""
        if not jid.isdigit() or not shutil.which("sacct"):
            return []
        r = subprocess.run(["sacct", "-j", jid, "-X", "-n", "-P", "-o", "State,ElapsedRaw,NodeList"], capture_output=True, text=True)
        f = (r.stdout.strip().splitlines() or [""])[-1].split("|")
        if len(f) < 3 or not re.match(r"CANCELLED|FAILED|NODE_FAIL|BOOT_FAIL", f[0]) or int(f[1] or 0) > 15:
            return []
        h = subprocess.run(["scontrol", "show", "hostnames", f[2]], capture_output=True, text=True)
        return h.stdout.split()


def capture_host(log):
    """The node of a capture-to-reproducer job, from its log's first line (the ledger's result line may be cut short of it)."""
    m = re.search(r"(?m)^\[[^\]]*\] host=(\S+)", log)
    return m.group(1) if m else None


# ---- the digest -------------------------------------------------------------------------------------------------------


def cut(ln, n=300):
    return ln if len(ln) <= n else ln[:n] + " ..."


def capsule(txt):
    """capsule_info.py's lines that say what the op was handed; runtime warnings and bookkeeping out."""
    out, key, frames = [], "", 0
    for ln in txt.splitlines():
        if not ln.strip() or ln.startswith("==") or re.match(r"[WEI]\d{4} |\[\w+\] import", ln):
            continue
        k = ln.split(" ", 1)[0] if not ln.startswith(" ") else key
        frames = frames + 1 if k == "frames" else 0
        key = k
        if k in ("settle", "sites", "data") or frames > 4:
            continue
        out.append(cut(ln))
    return out


def walk(txt):
    """summary.txt: the last rows of the chain walk, the terminal reference, the banners, totals and the proposal."""
    L, out = [ln for ln in txt.splitlines() if not re.match(r"[WEI]\d{4} ", ln)], []
    rows = [ln for ln in L if re.match(r"\s+\d+\s+\S+\s+(yes|NO|-|\?)", ln)]
    if rows:
        out += ["  #      op  finite  vs-record  fp64-ref  note"] + [cut(re.sub(r"\s{2,}", "  ", r), 200) for r in rows[-7:]]
    rx = r"terminal fp64 ref|SIGNATURE|first op to go wrong|=== totals|=== proposed verdict|captured build|operands:|MUTATED|first op to CHANGE"
    out += [cut(ln.strip(), 420) for ln in L if re.search(rx, ln) and ln not in rows]
    env = [re.sub(r"^\s*\d+\s+env:\s*", "", ln).strip() for ln in L if re.match(r"\s*\d+\s+env:", ln)]
    diff = [e for e in env if not e.startswith("matches capture")]
    out.append("env: " + (cut(" ; ".join(diff), 400) if diff else "matches capture"))
    return out


def first(pats, root):
    for p in pats:
        f = sorted(glob.glob(os.path.join(root, p), recursive=True), key=os.path.getmtime)
        if f:
            return f[-1]
    return None


def reading(result, proposed, op, kernel, uninit=False):
    """(kind, origin, the files step 7 reads) from the ladder's facts -- step7-rootcause.md *Entry* item 3 confirms them."""
    det = "deterministic" if re.search(r"concurrency=1\b", result) else "non-deterministic"
    model = proposed.startswith("FP32_OVERFLOW")
    files = (["step5-replay-guardrail.md"] if proposed == "KERNEL_BUG_UNVERIFIED" and det == "deterministic" else []) + ["step7-rootcause.md"]
    if model:
        files += ["step7-case-model.md"]
    elif det == "non-deterministic":
        files += ["step7-case-nondet.md", "step7-recipe-sweep.md"]
    if det == "deterministic":
        files += ["step7-case-deterministic.md"]
    if not model:
        if kernel.isdigit():
            files += ["step7-case-gemm.md"]
        elif re.match(r"(inductor|triton)\.", op) or kernel.startswith("triton_"):
            files += ["step7-case-compiled.md"]
        if uninit:
            files += ["step7-case-uninit.md (an operand is uninitialised: only if the op reads it)"]
    return det, "model" if model else "system", files


def digest(r):
    art, s = r.art, r.s
    g = s["group"]
    rd = lambda p: open(p, errors="replace").read() if p and os.path.isfile(p) else ""      # noqa: E731
    short = lambda t: t.replace(art + "/", "").replace(REPO + "/", "")      # noqa: E731
    out = ["== REPRODUCER (paths relative to %s)" % art, cut(short(s["result"]), 700)]
    ws = rd(first(["wave_summary.*.txt"], art))
    arms = re.findall(r"(?m)^\s+(\w+)\s+rate (\d+/\d+)", ws)
    step = re.search(r"(?m)^== NaN step: (.*)$", ws)
    out += ["== MODEL  " + "  ".join("%s %s" % a for a in arms) + ("  NaN at step " + step.group(1) if step else "")
            + "   (cap = capture on, ctl = the original script: its rate, provisional under 8 trials)"]
    ci = capsule(rd(os.path.join(art, "capsule_info.%s.txt" % g)))
    out += ["== WHAT THE OP WAS HANDED (capsule_info.%s.txt)" % g] + [short(x) for x in ci[:34]]
    at = first(["verify-%s-chain/**/summary.txt" % g, "verify-%s/**/summary.txt" % g, "verify-%s*/**/summary.txt" % g], art)
    if at:
        out += ["== REPLAY WITHOUT THE MODEL (%s)" % short(at)] + [short(x) for x in walk(rd(at))]
        lg = first(["g0_k0.*.log"], os.path.dirname(at))
        ct = re.search(r"(?m)^contention:.*(?:\n .*)?", rd(lg)) if lg else None
        if ct:
            out.append(cut(re.sub(r"\s+", " ", ct.group(0)), 300))
    kf = first(["verify-%s*/**/kernel.*.txt" % g, "**/kernel.*.txt"], art)
    kt = rd(kf)
    kv = dict(re.findall(r"(?m)^([\w ]+?):\s+(.*)$", kt))
    if kv:
        out.append("== KERNEL (%s)" % short(kf))
        out += [cut("%s: %s" % (k, kv[k]), 230) for k in ("solution_index", "kernel", "arch", "injected", "bench", "waitcnt scan") if kv.get(k)]
    pri = [cut(x, 160) for x in rd(os.path.join(art, "groups_priority.txt")).splitlines() if x.strip()]
    if len(pri) > 1:
        out += ["== OTHER GROUPS (not replayed)"] + pri[1:5]
    chk = re.search(r"<!-- CHECK.*?-->\s*([^\n]+)", rd(os.path.join(art, "repro-" + g, "README.md")), re.S)
    if chk and not chk.group(1).startswith("#"):
        out += ["== README SENTENCE TO CONFIRM", cut(chk.group(1).strip(), 500)]
    op = (re.search(r"(?m)^op\s+(\S+)", rd(os.path.join(art, "capsule_info.%s.txt" % g))) or [None, ""])[1]
    kern = (re.search(r"\bkernel=(\S+)", s["result"]) or [None, ""])[1]
    kind, orig, files = reading(s["result"], s["proposed"], op, kern, any(x.startswith("uninit") for x in ci))
    s.update(kind=kind, origin=orig)
    out += ["== NEXT", "NAN_KIND=%s NAN_ORIGIN=%s (proposed). The check on two other nodes is running behind this." % (kind, orig),
            "1. Does the walk support %s? The table in repro-command.md. Then `nd_repro.py finish %s [--note '..']`." % (s["proposed"], short(art)),
            "2. Step 7: read " + ", ".join(files) + " (skills/debug-numeric/reference/)."]
    return "\n".join(x.rstrip() for x in out)


# ---- commands --------------------------------------------------------------------------------------------------------


def start(a):
    art = os.path.abspath(a.artifact_dir)
    if os.path.isfile(os.path.join(art, "repro_state.json")):
        raise SystemExit("%s already has a repro_state.json: `wait` it, or take a fresh artifact dir" % art)
    run_f, src_f = os.path.abspath(a.run_script), os.path.abspath(a.source)
    for f in (run_f, src_f):
        if not os.path.isfile(f):
            raise SystemExit("no such file: %s" % f)
    if not src_f.startswith(REPO + os.sep):
        raise SystemExit("ROUTE=LADDER the model source is outside %s, which is all nd mounts: env.md" % REPO)
    run, src, d = open(run_f, errors="replace").read(), open(src_f, errors="replace").read(), os.path.dirname(run_f)
    sp = a.spec or (os.path.join(d, "capture.spec") if os.path.isfile(os.path.join(d, "capture.spec")) else None)
    spec = open(sp).read() if sp else None
    fw = subprocess.run([sys.executable, os.path.join(HERE, "framework_check.py"), run_f], capture_output=True, text=True).stdout
    pf = subprocess.run([sys.executable, os.path.join(HERE, "capture_preflight.py"), run_f, "--source", src_f, "--signal", a.signal],
                        capture_output=True, text=True).stdout
    fv = (re.findall(r"VERDICT=(\w+)", fw) or ["RUN"])[-1]
    ok, why = route(run, src, a.signal, a.procs_per_gpu, spec, fv, pf)
    if ok and spec is None and not a.cmd:
        raise SystemExit("--cmd '<the model command, paths as $ND_REPO/...>' is needed: no capture.spec beside %s" % a.run_script)
    if not ok:
        print("ROUTE=LADDER %s\nNothing was started: SKILL.md *The ladder*, from step 0." % why)
        return 2
    h = header(spec) if spec else {}
    build, base, denv = dockerfile(d)
    env = dict(denv, **run_env(run))
    env.update(kv.split("=", 1) for kv in (h.get("EXTRA_ENV", "") + " " + (a.env or "")).split() if "=" in kv)
    if a.image:
        image, build = a.image, False
    elif build:
        image = (re.search(r"\bIMAGE=\$\{IMAGE:-([^}\s]+)\}", run) or [None, "nd-%s:local" % re.sub(r"[^a-z0-9]+", "-", os.path.basename(d).lower())])[1]
    else:
        image = image_of(run, base)
    if not image:
        raise SystemExit("no image found in the run script or a Dockerfile: give --image")
    user = a.docker_as_user if a.docker_as_user is not None else h.get("DOCKER_AS_USER")
    for x in ("capsules", "asm", "model", "capsules_graph", "capsules_inductor"):
        os.makedirs(os.path.join(art, x), exist_ok=True)
        os.chmod(os.path.join(art, x), 0o777)  # nosec B103 # a container uid writes here; every job script does the same
    os.chmod(art, 0o777)  # nosec B103 # as above
    r = Run(art)
    rel = os.path.relpath(src_f, REPO)
    text = spec or make_spec(a.cmd, a.trial_env, rel, os.path.relpath(run_f, REPO))
    with open(os.path.join(art, "capture.spec"), "w") as f:
        f.write(text)
    if "$ND_ART/model/" in text:
        shutil.copy(src_f, os.path.join(art, "model"))
        rc, out = r.sh(sys.executable, os.path.join(HERE, "wire_capture.py"), "apply", os.path.join(art, "model", os.path.basename(src_f)),
                       "--backup-dir", art)
        if rc != 0:
            print("ROUTE=LADDER the capture could not be wired into %s: step4-capture.md\n%s" % (rel, out.strip()[-700:]))
            return 2
    knobs = {k: h[k] for k in ("CAPTURE_ENV", "WAIT_ARMS", "LOCATE", "CONTROLS") if k in h}
    knobs.setdefault("CAPTURE_ENV", "NAN_CAPTURE_DATA=1")
    if a.data == "private":
        knobs["CAPTURE_ENV"] = " ".join(x for x in knobs["CAPTURE_ENV"].split() if not x.startswith("NAN_CAPTURE_DATA="))
    if "CONTROLS" not in knobs:
        knobs["WAIT_CONTROLS"] = "1"
    prof = ["IMAGE=" + image] + (["DOCKER_AS_USER=" + user] if user else []) + \
        (["EXTRA_ENV=" + " ".join("%s=%s" % kv for kv in env.items())] if env else [])
    rc, out = r.sh(ND, "profile", a.site, "--art", art, *prof)
    if rc != 0 or not os.path.isfile(os.path.join(art, "env.sh")):
        raise SystemExit("nd profile %s failed: %s" % (a.site, out.strip()[-600:]))
    r.s = {"signal": a.signal, "knobs": knobs, "exclude": [x for x in (a.exclude or "").split(",") if x], "tries": {}, "jobs": {},
           "build": d if build else None, "phase": "build" if build else "capture"}
    r.lg("start", "step1")
    r.lg("note", "step1", "nd_repro: RUN_SCRIPT=%s NAN_SIGNAL='%s' PRIORS=%s; world size 1, one process per GPU; data %s" % (
        os.path.relpath(run_f, REPO), a.signal, "none" if NO_PRIORS else "use", a.data))
    old = [] if NO_PRIORS else [f for f in glob.glob(os.path.join(REPO, "artifacts", "*", "ledger.md"))
                                if os.path.dirname(f) != art and os.path.relpath(run_f, REPO) in open(f, errors="replace").read()]
    if old:
        print("PRIOR investigations of this script (step1-priors.md, before step 7): " + " ".join(os.path.relpath(f, REPO) for f in old[-3:]))
    r.lg("note", "step1", "%s; nd profile %s %s%s" % (fw.strip().splitlines()[-1][:120] if fw.strip() else "FRAMEWORK=?", a.site,
                                                       " ".join(prof)[:300], " (built from its Dockerfile)" if build else ""))
    if not build:
        r.lg("end", "step1")
    r.lg("skip", "step2", "folded into step 4: the control arm measures the rate")
    r.lg("skip", "step3", "folded")
    print("ROUTE=COMMAND  image=%s%s  env=%s%s\nspec=%s  knobs=%s" % (
        image, " (building)" if build else "", " ".join("%s=%s" % kv for kv in env.items()) or "-", "  DOCKER_AS_USER=" + user if user else "",
        "the validated " + os.path.relpath(sp, REPO) if sp else "capture.spec (6 capture + 2 control)", knobs))
    if r.s["phase"] == "capture":
        r.lg("start", "step4")
    r.submit(r.s["phase"])
    return wait(argparse.Namespace(artifact_dir=art, max=a.wait))


def wait(a):
    r, end = Run(a.artifact_dir), time.time() + a.max
    if not r.s:
        raise SystemExit("no repro_state.json in %s: start first" % a.artifact_dir)
    while r.s["phase"] in ("build", "capture"):
        ph = r.s["phase"]
        left = end - time.time()
        got = r.poll(ph, max(1, min(left, 235)))
        if got == "RUNNING":
            if time.time() >= end - 2:
                print("ND_REPRO=RUNNING %s job %s (try %d%s): `nd_repro.py wait %s` again" % (
                    ph, r.s["jobs"][ph], r.s["tries"][ph], ", without " + ",".join(r.s["exclude"]) if r.s["exclude"] else "", a.artifact_dir))
                return 3
            continue
        state, res, log = got
        if ph == "build":
            if "BUILD_RESULT=OK" not in res:
                print("ND_REPRO=LADDER the image build failed (%s %s): env-runtime.md *Images*, log %s" % (state, res[:300], log))
                return 2
            r.lg("end", "step1")
            r.lg("start", "step4")
            r.s["phase"] = "capture"
            r.submit("capture")
            continue
        r.s["result"] = res.partition("=")[2]
        m = re.match(r"CAPTURE_TO_REPRO_RESULT=REPRODUCED (G\d+) ", res)
        if not m or "COLLECTIVE" in res or "proposed=PROPAGATED" in res:
            r.s["phase"] = "ladder"
            r.save()
            nxt = "step5-pressure.md" if re.search(r"NOT_SET_UP|NOT_REPRODUCED", res) else "step5-empty.md" if re.search(
                r"NO_CAPSULE|NO_REPLAYABLE|KERNEL_CAPSULE", res) else "step5n-native.md" if "PROPAGATED" in res else \
                "step5-collective.md" if "COLLECTIVE" in res else "step5-run.md for a failed job"
            print("%s\nND_REPRO=LADDER %s: read rules.md and step5-read.md, then %s; steps 1-4 are done, everything is in %s (log %s)" % (
                cut(res, 700), state, nxt, r.art, log))
            return 2
        r.s.update(group=m.group(1), phase="nodes", proposed=(re.search(r"\bproposed=(\S+)", res) or [None, "?"])[1],
                   host=capture_host(open(log, errors="replace").read()))
        if not r.s["host"]:
            print("(no host in %s: check that the two nodes of the node check are not the capture's)" % log)
        r.lg("start", "step6[%s]" % r.s["group"])
        r.submit("nodes")
        txt = digest(r)
        r.lg("note", "step5", "%s proposed for %s (NAN_KIND=%s NAN_ORIGIN=%s): the digest of nd_repro.py" % (
            r.s["proposed"], r.s["group"], r.s["kind"], r.s["origin"]))
        r.save()
        with open(os.path.join(r.art, "digest.txt"), "w") as f:
            f.write(txt + "\n")
        print(txt)
        print("ND_REPRO=READY %s" % r.s["proposed"])
        return 0
    print("ND_REPRO=%s (digest.txt has the reproducer's facts)" % r.s["phase"].upper())
    return 0


def finish(a):
    r, end = Run(a.artifact_dir), time.time() + a.max
    if r.s.get("phase") not in ("nodes", "done"):
        raise SystemExit("ND_REPRO=%s: no reproducer to finish yet" % r.s.get("phase", "not started"))
    g, art = r.s["group"], r.art
    while True:
        got = r.poll("nodes", max(1, min(end - time.time(), 235)))
        if got != "RUNNING":
            break
        if time.time() >= end - 2:
            print("ND_REPRO=RUNNING nodes job %s: go on with step 7, `finish` again before step 8" % r.s["jobs"]["nodes"])
            return 3
    nodes = got[1] or "NODES_REPRODUCED=? (%s, log %s)" % (got[0], got[2])
    k = (re.match(r"NODES_REPRODUCED=(\d)/2", nodes) or [None, "?"])[1]
    p = os.path.join(art, "repro-" + g, "README.md")
    t = open(p).read()
    if a.verdict and a.verdict != r.s["proposed"]:
        if not a.note:
            raise SystemExit("another verdict than the proposed %s: say why in --note" % r.s["proposed"])
        # the proposed sentence argues for the proposed verdict: out with it
        t = re.sub(r"<!-- CHECK.*?-->\n.*?(?=\n## )", lambda m: "**%s** (the job proposed %s).\n" % (a.verdict, r.s["proposed"]), t, count=1, flags=re.S)
        r.lg("note", "step6[%s]" % g, "verdict %s, not the proposed %s: read from the walk" % (a.verdict, r.s["proposed"]))
        r.s["proposed"] = a.verdict
    elif r.s["proposed"] == "FP32_OVERFLOW?":      # the job writes no sentence for it (step6-finish.md item 1)
        why = re.search(r"(?m)^terminal fp64 ref on replay operands: (.*)$", open(os.path.join(art, "digest.txt")).read())
        t = re.sub(r"<!-- CHECK.*?-->\n", lambda m: "**Not a kernel bug: a model / numerics reproducer.** From these operands the true result is "
                   "not finite either%s.\n" % (" (fp64 reference: %s)" % re.sub(r"\s+", " ", why.group(1)) if why else ""), t, count=1, flags=re.S)
    t = re.sub(r"[ \t]*<!-- CHECK.*?-->[ \t]*", "", t, flags=re.S)
    if a.note:
        t = t.rstrip("\n") + "\n\n## Notes\n\n" + a.note.strip() + "\n"
    with open(p, "w") as f:
        f.write(t)
    led = os.path.join(art, "ledger.md")
    rc, out = r.sh(sys.executable, os.path.join(HERE, "make_repro_readme.py"), "--repro", os.path.join(art, "repro-" + g), "--repack",
                   "--ledger", led, "--step", "step6[%s]" % g, timeout=900)
    tar = os.path.join(art, "repro-%s.tar.gz" % g)
    sha = (re.findall(r"\b[0-9a-f]{64}\b", out) or ["?"])[-1]
    if rc != 0:
        raise SystemExit("ND_REPRO=LADDER repacking failed: %s" % out.strip()[-600:])
    if r.s["phase"] != "done":
        r.lg("note", "step6[%s]" % g, "HANDOVER announced: %s -> step 7 (NAN_KIND=%s NAN_ORIGIN=%s verdict %s)" % (
            tar, r.s.get("kind"), r.s.get("origin"), r.s["proposed"]))
        r.lg("end", "step6[%s]" % g)
    r.s["phase"] = "done"
    r.save()
    print(cut(nodes, 300))
    if k != "2":
        print("Not on both other nodes: the node is a variable of the bug (step6-finish.md item 4) -- say so in the report, and it is not "
              "`deterministic` without it.")
    print("ND_REPRO=DONE tarball=%s size=%.1fMB sha256=%s nodes=%s/2 run it: tar xf, `bash run.sh`" % (tar, os.path.getsize(tar) / 1e6, sha, k))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], usage=__doc__.split("\n\n")[1])
    sub = ap.add_subparsers(dest="cmd_", required=True)
    p = sub.add_parser("start")
    p.add_argument("artifact_dir")
    p.add_argument("--run-script", required=True)
    p.add_argument("--source", required=True, help="the model's python file")
    p.add_argument("--signal", required=True, help="<NAN_SIGNAL>, a regex")
    p.add_argument("--site", required=True)
    p.add_argument("--procs-per-gpu", type=int, required=True, help="processes the run script puts on one GPU, all containers counted")
    p.add_argument("--data", choices=("public", "private"), required=True,
                   help="public: capsules may hold the operands' values (synthetic or public data); private: statistics only")
    p.add_argument("--cmd")
    p.add_argument("--trial-env", default="")
    p.add_argument("--image")
    p.add_argument("--env")
    p.add_argument("--docker-as-user", choices=("0", "1"))
    p.add_argument("--spec")
    p.add_argument("--exclude", help="nodes known to be bad, comma-separated")
    p.add_argument("--wait", type=int, default=200)
    p = sub.add_parser("wait")
    p.add_argument("artifact_dir")
    p.add_argument("--max", type=int, default=240)
    p = sub.add_parser("finish")
    p.add_argument("artifact_dir")
    p.add_argument("--verdict", choices=("KERNEL_BUG", "KERNEL_BUG_UNVERIFIED", "FP32_OVERFLOW?"),
                   help="only when the walk says something else than the proposal (with --note why); PROPAGATED: step5n-native.md, not this")
    p.add_argument("--note")
    p.add_argument("--max", type=int, default=240)
    a = ap.parse_args(argv)
    return {"start": start, "wait": wait, "finish": finish}[a.cmd_](a)


if __name__ == "__main__":
    sys.exit(main())
