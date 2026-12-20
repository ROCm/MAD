"""modcheck_replay.py's choice of a training script's top-level statements (no torch, no GPU).

    python3 tests/converge/test_replay_setup.py        (login node)

A script without a main guard: the replay must run what the module's class reads (its arguments, a global it
computes) and never the run itself (a loader thread, a process group, the training call, the loop).
Last line: REPLAY_SETUP_UNIT=PASS|FAIL <n failed>.
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import modcheck_replay as mr  # noqa: E402

SRC = '''
import argparse
import torch
import torch.distributed as dist
p = argparse.ArgumentParser()
p.add_argument("--width", type=int, default=W0)
W0 = 8
args = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
SCALE = args.width ** -0.5
n = 3
dist.init_process_group("nccl")
class Block(torch.nn.Module):
    def forward(self, x):
        n = x.shape[0]
        return x * SCALE + n
class Loader:
    def __init__(self):
        self.t = start_thread()
data = Loader()
model = Block()
trainer = make_trainer(model, data)
trainer.train()
for step in range(10):
    model(data)
main()
'''
got = [ast.unparse(n).splitlines()[0] for n in mr._setup_nodes(ast.parse(SRC))]
want = ["import argparse", "import torch", "import torch.distributed as dist", "p = argparse.ArgumentParser()",
        "p.add_argument('--width', type=int, default=W0)", "W0 = 8", "args = p.parse_args()",
        "torch.backends.cuda.matmul.allow_tf32 = False", "torch.manual_seed(0)", "SCALE = args.width ** (-0.5)",
        "class Block(torch.nn.Module):", "class Loader:"]
fails = [] if got == want else ["got %s" % got]
for f in fails:
    print("FAIL", f)
print("REPLAY_SETUP_UNIT=%s %d" % ("FAIL" if fails else "PASS", len(fails)))
sys.exit(1 if fails else 0)
