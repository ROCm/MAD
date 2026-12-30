#!/usr/bin/env python3
"""source_suspects.py on synthetic trainers (no torch): each kind found, guards read, library and logging lines not."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import source_suspects as ss  # noqa: E402

TRAIN = '''import os, torch
import helper
def setup(model, args):
    if args.mode == "fast":
        model.fc.weight.register_hook(lambda g: g * 2)
    for g in opt.param_groups:
        g["lr"] = args.lr * step
    torch.nn.functional.gelu = my_gelu
    mod.forward = fwd
    print("scale x%d" % world)
    n = int(os.environ.get("SHARDS", 1))
    shard = rank * n // world
'''
HELPER = '''class F(torch.autograd.Function):
    pass
p.grad.mul_(2)
'''


def main():
    fails = []
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "train.py"), "w").write(TRAIN)
        open(os.path.join(d, "helper.py"), "w").write(HELPER)
        open(os.path.join(d, "run.sh"), "w").write("#!/bin/bash\ndocker run img python3 $HERE/train.py --x\n")
        os.makedirs(os.path.join(d, "site-packages"))
        open(os.path.join(d, "site-packages", "lib.py"), "w").write("p.grad.mul_(3)\n")
        cwd = os.getcwd()
        os.chdir(d)
        try:
            files = ss.files_of(["run.sh"])
            hits, total, _ = ss.scan(files)
        finally:
            os.chdir(cwd)
        names = sorted(os.path.basename(f) for f in files)
        if names != ["helper.py", "train.py"]:
            fails.append("files %s" % names)
        kinds = {h["kind"] for h in hits}
        for k in ("grad_hook", "lr_write", "patch", "env_default", "rank_math", "autograd", "grad_write"):
            if k not in kinds:
                fails.append("kind %s missing" % k)
        if any(h["text"].startswith("print") for h in hits):
            fails.append("print line reported")
        hook = [h for h in hits if h["kind"] == "grad_hook"]
        if not hook or "fast" not in (hook[0]["cond"] or ""):
            fails.append("guard not read: %s" % hook)
        if hits and hits[0]["cond"] is None:
            fails.append("guarded lines not first")
    out = subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "scripts", "source_suspects.py"), "--help"],
                         capture_output=True, text=True)
    if out.returncode:
        fails.append("--help rc=%d" % out.returncode)
    for f in fails:
        print("FAIL", f)
    print("SOURCE_SUSPECTS_UNIT=%s %d" % ("FAIL" if fails else "PASS", len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
