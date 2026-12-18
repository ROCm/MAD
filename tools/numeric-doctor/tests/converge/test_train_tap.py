"""The diff tap's training side (scripts/diff_tap/nd_train_tap.py) in a real torch: the switches take effect, the
telemetry is written from step 0, and telemetry_compare.py names a planted backward fault on a tiny model.

    nd run -- 'python3 $ND_REPO/tests/converge/test_train_tap.py'     (any image with torch; GPU if present)

Each case runs a child process (`--child <case>`) with the tap on PYTHONPATH, as diff_wave.sh runs an arm.
Last line: TRAIN_TAP_TEST=PASS|FAIL <n checks> <n failed>.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "..", "scripts")


def child(case):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if case == "switches":
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(4, device=dev))])
        with torch.autocast(dev, dtype=torch.bfloat16):
            ac = torch.is_autocast_enabled(dev) if dev == "cuda" else torch.is_autocast_enabled("cpu")
        print("FACTS " + json.dumps({"foreach": opt.defaults.get("foreach"), "fused": opt.defaults.get("fused"),
                                     "autocast": ac,
                                     "deterministic": torch.are_deterministic_algorithms_enabled()}))
        return
    torch.manual_seed(0)
    model = torch.nn.Sequential()
    model.add_module("embed", torch.nn.Linear(16, 32))
    model.add_module("layers", torch.nn.ModuleList())
    import tiny_faults
    for i in range(3):
        cls = tiny_faults.BiasedLinear if (i == 1 and os.environ.get("ND_TEST_FAULT") == "mod") else torch.nn.Linear
        model.layers.append(torch.nn.ModuleDict({"fc": cls(32, 32)}))
    model.add_module("head", torch.nn.Linear(32, 1))
    model = model.to(dev)
    step = [0]
    if os.environ.get("ND_TEST_FAULT") in ("bwd", "bwd0"):  # a biased wgrad in layer 1 (bwd0: at step 0 only)
        once = os.environ["ND_TEST_FAULT"] == "bwd0"
        model.layers[1]["fc"].weight.register_hook(lambda g: g + g.abs().mean() if not once or step[0] == 0 else g)
    if os.environ.get("ND_TEST_FAULT") == "optim":
        tiny_faults.install_foreach_adam_fault()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(1)
    for _ in range(5):
        x = torch.randn(64, 16, generator=gen).to(dev)
        h = model.embed(x)
        for blk in model.layers:
            h = torch.relu(blk["fc"](h))
        loss = model.head(h).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
        step[0] += 1
    print("CHILD_DONE")


def spawn(case, out, **env):
    e = dict(os.environ, PYTHONPATH=os.path.join(SCRIPTS, "diff_tap") + ":" + SCRIPTS + ":" + HERE, ND_DIFF_OUT=out,
             **env)
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", case], env=e, capture_output=True,
                       text=True, timeout=600)
    return r.stdout + r.stderr


def main():
    fails, n = [], [0]

    def check(name, cond, detail=""):
        n[0] += 1
        print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)[-800:]) if detail else ""))
        if not cond:
            fails.append(name)

    tmp = tempfile.mkdtemp(prefix="train-tap-")
    out = spawn("switches", os.path.join(tmp, "sw"), ND_DIFF_OPTIM="forloop", ND_DIFF_AUTOCAST="0",
                ND_DIFF_DETERMINISTIC="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    facts = json.loads(([ln[6:] for ln in out.splitlines() if ln.startswith("FACTS ")] or ["{}"])[0])
    check("optimizer switch: foreach and fused off", facts.get("foreach") is False and facts.get("fused") is False,
          out)
    check("autocast switch: autocast regions disabled", facts.get("autocast") is False, out)
    check("deterministic switch on", facts.get("deterministic") is True, out)
    out = spawn("switches", os.path.join(tmp, "sw0"))
    facts = json.loads(([ln[6:] for ln in out.splitlines() if ln.startswith("FACTS ")] or ["{}"])[0])
    check("no switch: autocast stays on", facts.get("autocast") is True, out)

    runs = {}
    for tag, env in (("A", {"ND_TEST_FAULT": "bwd"}), ("A2", {"ND_TEST_FAULT": "bwd"}), ("REF", {}), ("C", {})):
        d = os.path.join(tmp, tag)
        o = spawn("train", d, ND_DIFF_TELEMETRY="1", **env)
        runs[tag] = os.path.join(d, "telemetry.jsonl")
        check("%s: trains with telemetry on" % tag, "CHILD_DONE" in o and os.path.isfile(runs[tag]), o)
    recs = [json.loads(ln) for ln in open(runs["REF"])]
    kinds = [(r["step"], r["kind"]) for r in recs if r["kind"] != "hparam"]
    check("telemetry: an hparam record (the optimizer's settings) per step", sum(r["kind"] == "hparam" for r in recs) == 5)
    check("telemetry: act, grad, param for each of 5 steps, step 0's activations included",
          kinds == [(t, k) for t in range(5) for k in ("act", "grad", "param")], kinds[:6])
    tr = [r for r in recs if r["kind"] != "hparam"]
    check("telemetry: named parameters and modules", "layers.1.fc.weight" in tr[1]["v"] and
          "layers.1.fc" in tr[0]["v"] and len(tr[1]["v"]["layers.1.fc.weight"]) == 6, list(tr[0]["v"])[:6])

    def compare(*args):
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "telemetry_compare.py")] + list(args),
                           capture_output=True, text=True)
        return ([ln for ln in r.stdout.splitlines() if ln.startswith("TELEMETRY_RESULT=")] or [r.stdout + r.stderr])[-1]
    line = compare("--a", runs["REF"], "--a2", runs["C"], "--ref", runs["C"])
    check("two clean runs -> NONE_ABOVE", line.startswith("TELEMETRY_RESULT=NONE_ABOVE"), line)
    line = compare("--a", runs["A"], "--a2", runs["A2"], "--ref", runs["REF"])
    check("planted wgrad bias in layer 1 -> FIRST step 0 bwd, layer 1",
          line.startswith("TELEMETRY_RESULT=FIRST step=0 phase=bwd") and " layers=1 " in line, line)

    # ---- lockstep: the reference saves the state of steps 1-3, the others load it -------------------------
    ls = os.path.join(tmp, "lockstep")
    lk = dict(ND_DIFF_TELEMETRY="1", ND_DIFF_LOCKSTEP_DIR=ls, ND_DIFF_LOCKSTEP_FROM="1", ND_DIFF_LOCKSTEP_STEPS="3",
              ND_DIFF_MODCHECK=r"^layers\.1\.fc$")
    o = spawn("train", os.path.join(tmp, "LREF"), ND_DIFF_LOCKSTEP="save", **lk)
    check("lockstep: the reference saves steps 1-3", all(os.path.isfile(os.path.join(ls, "state_%d.pt" % t))
                                                         for t in (1, 2, 3)), o)
    o = spawn("train", os.path.join(tmp, "L0"), ND_DIFF_LOCKSTEP="load", ND_TEST_FAULT="bwd0", **lk)
    check("lockstep: a loader runs", "lockstep: loaded the state of step 3" in o and "CHILD_DONE" in o, o)

    def ev(path, step, kind):
        return next(json.loads(ln)["v"] for ln in open(path) if json.loads(ln)["step"] == step
                    and json.loads(ln)["kind"] == kind)
    sys.path.insert(0, SCRIPTS)
    import telemetry_compare as tc
    r1, l1 = ev(os.path.join(tmp, "LREF", "telemetry.jsonl"), 1, "grad"), ev(os.path.join(tmp, "L0", "telemetry.jsonl"),
                                                                            1, "grad")
    free = ev(os.path.join(tmp, "C", "telemetry.jsonl"), 1, "grad")
    off = max(tc.rel(l1[n], r1[n]) for n in r1)
    check("lockstep: a fault at step 0 only is gone at step 1 (the same state) -> step-1 gradients equal REF's",
          off < 1e-6, off)

    o = spawn("train", os.path.join(tmp, "LMOD"), ND_DIFF_LOCKSTEP="load", ND_TEST_FAULT="mod", **lk)
    mc = [json.loads(ln) for ln in open(os.path.join(tmp, "LMOD", "modcheck.jsonl"))]
    mr = [json.loads(ln) for ln in open(os.path.join(tmp, "LREF", "modcheck.jsonl"))]
    a_out = [r for r in mc if r.get("result") == "out" and not r.get("summary")]
    r_out = [r for r in mr if r.get("result") == "out" and not r.get("summary")]
    check("module check: one record per window step, out / grad_in0 / grad.weight / grad.bias",
          len(a_out) == 3 and {r["result"] for r in mc if not r.get("summary")} >= {"out", "grad_in0", "grad.weight"},
          mc[:4])
    check("module check: the biased module's output is far off float64 in A, not in REF",
          min(r["rel"] for r in a_out) > 100 * max(r["rel"] for r in r_out), (a_out, r_out))
    sa = next(r for r in mc if r.get("summary") and r["result"] == "out")
    sr = next(r for r in mr if r.get("summary") and r["result"] == "out")
    check("module check: A's error repeats (consistency ~1), REF's rounding does not",
          sa["consistency"] > 0.9 and abs(sr["consistency"] or 0) < 0.5, (sa, sr))
    rp = subprocess.run([sys.executable, os.path.join(SCRIPTS, "modcheck_replay.py"),
                         os.path.join(tmp, "LMOD", "modcheck_layers.1.fc.pt"), "--iters", "5"],
                        env=dict(os.environ, PYTHONPATH=HERE), capture_output=True, text=True)
    check("replay of the reproducer without the model: WRONG in every iteration, out",
          "MODCHECK_REPLAY_RESULT=WRONG bad=5/5 " in rp.stdout and " result=out " in rp.stdout,
          rp.stdout + rp.stderr)
    rp = subprocess.run([sys.executable, os.path.join(SCRIPTS, "modcheck_replay.py"),
                         os.path.join(tmp, "LREF", "modcheck_layers.1.fc.pt"), "--iters", "5"],
                        env=dict(os.environ, PYTHONPATH=HERE), capture_output=True, text=True)
    check("replay of the reference's capsule: CLEAN", "MODCHECK_REPLAY_RESULT=CLEAN" in rp.stdout, rp.stdout + rp.stderr)

    # ---- the optimizer check: a wrong foreach update against the float64 for-loop reference ---------------
    lo = dict(lk, ND_DIFF_OPTCHECK="1", ND_DIFF_LOCKSTEP_DIR=os.path.join(tmp, "lockstep_opt"))
    spawn("train", os.path.join(tmp, "OREF"), ND_DIFF_LOCKSTEP="save", **lo)
    spawn("train", os.path.join(tmp, "OA"), ND_DIFF_LOCKSTEP="load", ND_TEST_FAULT="optim", **lo)
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "modcheck_compare.py"), "--a",
                        os.path.join(tmp, "OA", "modcheck.jsonl"), "--ref", os.path.join(tmp, "OREF", "modcheck.jsonl")],
                       capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or [r.stderr])[-1]
    check("optimizer check: the 1.3x foreach update -> WRONG optim:<param> update",
          last.startswith("MODCHECK_RESULT=WRONG module=optim:") and " result=update " in last, r.stdout[-600:])
    orecs = [json.loads(x) for x in open(os.path.join(tmp, "OREF", "modcheck.jsonl"))]
    worst = max((x["rel"] for x in orecs if x.get("result") == "update" and not x.get("summary")), default=None)
    check("optimizer check: the correct optimizer agrees with its float64 for-loop (rel < 1e-3)",
          worst is not None and worst < 1e-3, worst)

    print("TRAIN_TAP_TEST=%s %d %d" % ("FAIL" if fails else "PASS", n[0], len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        sys.exit(main())
