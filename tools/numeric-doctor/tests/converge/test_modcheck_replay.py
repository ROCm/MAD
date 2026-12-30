"""scripts/modcheck_replay.py and the diff tap's step tap without a GPU (CPU torch: an image, or any venv):

    python3 tests/converge/test_modcheck_replay.py        (torch needed; no GPU)
    nd run -- 'python3 $ND_REPO/tests/converge/test_modcheck_replay.py'

- the replay judges every iteration: an intermittent fault (1 call in 5 wrong) is WRONG bad=k/N, k > 0, while the
  median rel is clean; a clean module is CLEAN bad=0/N; a deterministic fault is WRONG in every iteration;
- the judge's rule on scalars (a small hit 4x the call's rounding, a NaN, a floor);
- switches: ND_DIFF_AUTOCAST=0 is applied (the call in fp32: rel ~1e-7), ND_DIFF_OPTIM is reported NOT_APPLICABLE;
- --results: only the named results count for the verdict; an unknown name is ERROR;
- --contend on a CPU device: no contention possible -> the CLEAN turns ERROR (never a solo replay read as clean);
- the curve tap (sitecustomize.py step tap): every step's loss / gnorm record in order, the values the script saw,
  and no host read per step (the Tensor.item / tolist calls during training: one per ND_DIFF_FLUSH steps).
Last line: MODCHECK_REPLAY_TEST=PASS|FAIL <n checks> <n failed>.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "scripts"))


def tap_child(out_file):
    """A training loop under the tap: counts host reads (item / tolist) while it trains."""
    import torch
    torch.manual_seed(0)
    m = torch.nn.Linear(8, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    calls = [0]
    oi, ot = torch.Tensor.item, torch.Tensor.tolist

    def item(self):
        calls[0] += 1
        return oi(self)

    def tolist(self):
        calls[0] += 1
        return ot(self)
    torch.Tensor.item, torch.Tensor.tolist = item, tolist
    losses, gns = [], []
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        x = torch.randn(16, 8, generator=g)
        loss = (m(x) - 1).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        gns.append(torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5))
        opt.step()
        losses.append(loss.detach())
    n = calls[0]
    torch.Tensor.item, torch.Tensor.tolist = oi, ot
    json.dump({"reads": n, "loss": torch.stack(losses).tolist(), "gnorm": torch.stack(gns).tolist()},
              open(out_file, "w"))


def make_capsule(torch, path, cls, autocast=(False, None)):
    import tiny_faults  # noqa: F401  (the class must import in the replay: PYTHONPATH=HERE)
    torch.manual_seed(0)
    m = cls(64, 32)
    x = torch.randn(16, 64)
    g = torch.randn(16, 32)
    m64 = cls(64, 32).double()
    m64.load_state_dict(m.state_dict())
    x64 = x.double().requires_grad_(True)
    y64 = m64(x64)
    y64.backward(g.double())
    ref = {"out": y64.detach(), "grad_in0": x64.grad, "grad.weight": m64.weight.grad, "grad.bias": m64.bias.grad}
    torch.save({"module_name": "fc", "module": m, "module_class": "tiny_faults." + cls.__name__, "module_file": None,
                "inputs": [x], "grad_out": g, "autocast": (autocast[0], autocast[1] or torch.bfloat16),
                "te_recipe": None, "device": "cpu", "ref64": ref, "actual": {}, "calls": 1}, path)


def replay(path, *args, **env):
    e = dict(os.environ, PYTHONPATH=HERE)
    e.update(env)
    r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "modcheck_replay.py"), path, "--device", "cpu"]
                       + list(args), env=e, capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    last = ([ln for ln in r.stdout.splitlines() if ln.startswith("MODCHECK_REPLAY_RESULT=")] or [out[-400:]])[-1]
    return last, out


def main():
    import torch
    sys.path.insert(0, HERE)
    sys.path.insert(0, SCRIPTS)
    import tiny_faults
    import modcheck_replay as M
    fails, n = [], [0]

    def check(name, cond, detail=""):
        n[0] += 1
        print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)[-600:]) if detail and not cond else ""))
        if not cond:
            fails.append(name)

    # ---- the judge, on scalars -----------------------------------------------------------------------------
    clean = [0.0019] * 99
    check("judge: a race's small hit (0.0076 where the rounding is 0.0019) is bad, below the 0.02 floor",
          sum(M.judge(clean + [0.0076], 0.02, 3.0)) == 1)
    check("judge: rounding jitter (+-10%) is not bad", sum(M.judge([0.0019, 0.0021, 0.0018, 0.002], 0.02, 3.0)) == 0)
    check("judge: a NaN is bad", sum(M.judge([0.002, float("nan")], 0.02, 3.0)) == 1)
    check("judge: a deterministic fault above the floor is bad in every iteration",
          sum(M.judge([0.05] * 4, 0.02, 3.0)) == 4)
    check("judge: tiny fp32 rels 3x apart are not bad (below floor / 10)", sum(M.judge([1e-7, 4e-7], 0.005, 3.0)) == 0)
    ap, na = M.switches({"ND_DIFF_AUTOCAST": "0", "ND_DIFF_OPTIM": "forloop", "TORCH_BLAS_PREFER_HIPBLASLT": "0"})
    check("switches: autocast applied, the optimizer switch not applicable",
          ap == {"ND_DIFF_AUTOCAST": "0"} and na == ["ND_DIFF_OPTIM=forloop"], (ap, na))

    # ---- replays on the CPU --------------------------------------------------------------------------------
    tmp = tempfile.mkdtemp(prefix="modcheck-replay-")
    flaky, good, biased, ac = (os.path.join(tmp, f + ".pt") for f in ("flaky", "good", "biased", "ac"))
    make_capsule(torch, flaky, tiny_faults.FlakyLinear)
    make_capsule(torch, good, torch.nn.Linear)
    make_capsule(torch, biased, tiny_faults.BiasedLinear)
    make_capsule(torch, ac, torch.nn.Linear, autocast=(True, torch.bfloat16))
    last, out = replay(flaky, "--iters", "20")
    med = [ln for ln in out.splitlines() if ln.startswith("MODCHECK_REPLAY result=out ")]
    check("intermittent fault (1 call in 5): WRONG bad=4/20", last.startswith("MODCHECK_REPLAY_RESULT=WRONG bad=4/20 "),
          out)
    check("intermittent fault: the median rel is clean (what a median verdict saw)",
          med and float(med[0].split(" rel=")[1].split()[0]) < 1e-5, med)
    check("intermittent fault: the bad iterations are listed", out.count("MODCHECK_REPLAY_ITER ") == 4, out)
    last, out = replay(good, "--iters", "5")
    check("clean module: CLEAN bad=0/5, identical 5/5",
          last.startswith("MODCHECK_REPLAY_RESULT=CLEAN bad=0/5 ") and "identical=5/5" in out, out)
    last, out = replay(biased, "--iters", "5")
    check("deterministic fault: WRONG bad=5/5", last.startswith("MODCHECK_REPLAY_RESULT=WRONG bad=5/5 "), out)
    last, out = replay(biased, "--iters", "5", "--results", "grad.weight,grad_in0")
    check("--results: the verdict counts only the named results (the bias is in out alone: CLEAN)",
          last.startswith("MODCHECK_REPLAY_RESULT=CLEAN bad=0/5 ") and "judged on grad.weight,grad_in0 only" in out, out)
    last, out = replay(biased, "--iters", "2", "--results", "grad.nope")
    check("--results naming no result: ERROR", last.startswith("MODCHECK_REPLAY_RESULT=ERROR"), out)
    last, out = replay(ac, "--iters", "3")
    rel_ac = float(last.split(" worst=")[1].split()[0])
    last0, out0 = replay(ac, "--iters", "3", ND_DIFF_AUTOCAST="0")
    rel_off = float(last0.split(" worst=")[1].split()[0])
    check("switch ND_DIFF_AUTOCAST=0 reaches the replay: bf16 rel -> fp32 rel, the line names it",
          rel_ac > 1e-3 and rel_off < 1e-5 and "switch autocast off" in out0 and " switch=ND_DIFF_AUTOCAST=0 " in last0,
          (last, last0))
    last, out = replay(good, "--iters", "2", ND_DIFF_OPTIM="forloop")
    check("a switch with no meaning for a module call: NOT_APPLICABLE, switch=not-applicable",
          "MODCHECK_REPLAY_SWITCH=NOT_APPLICABLE ND_DIFF_OPTIM=forloop" in out and " switch=not-applicable " in last, out)
    last, out = replay(good, "--iters", "2", "--contend", "side-stream")
    check("--contend on a device without a GPU: ERROR, not a solo CLEAN", last.startswith("MODCHECK_REPLAY_RESULT=ERROR"),
          out)

    # ---- the curve tap: no host read per step --------------------------------------------------------------
    d = os.path.join(tmp, "tap")
    res = os.path.join(tmp, "tap.json")
    e = dict(os.environ, PYTHONPATH=os.path.join(SCRIPTS, "diff_tap") + ":" + SCRIPTS + ":" + HERE, ND_DIFF_OUT=d,
             ND_DIFF_FLUSH="7")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--tap-child", res], env=e, capture_output=True,
                       text=True, timeout=600)
    ok = r.returncode == 0 and os.path.isfile(res)
    check("tap child trains", ok, r.stdout + r.stderr)
    if ok:
        got = json.load(open(res))
        recs = [json.loads(ln) for ln in open(os.path.join(d, "outputs.jsonl")) if '"step"' in ln]
        loss = [x for x in recs if "loss" in x]
        gn = [x for x in recs if "gnorm" in x]
        check("tap: 20 loss and 20 gnorm records, steps 0..19, loss before gnorm per step",
              [x["i"] for x in loss] == list(range(20)) and [x["i"] for x in gn] == list(range(20))
              and all(recs[2 * k]["i"] == k and "loss" in recs[2 * k] and "gnorm" in recs[2 * k + 1] for k in range(20)),
              recs[:4])
        check("tap: the values the script saw", all(abs(a["loss"] - b) <= 1e-6 * max(1, abs(b))
                                                     for a, b in zip(loss, got["loss"])) and
              all(abs(a["gnorm"] - b) <= 1e-6 * max(1, abs(b)) for a, b in zip(gn, got["gnorm"])))
        check("tap: host reads during 20 steps = 2 flushes of 7 (not 40: one per loss and gnorm)",
              got["reads"] == 2, got["reads"])
    print("MODCHECK_REPLAY_TEST=%s %d %d" % ("FAIL" if fails else "PASS", n[0], len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--tap-child":
        tap_child(sys.argv[2])
    else:
        sys.exit(main())
