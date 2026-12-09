"""Make a capsule for `test_adapters.py inductor <capsule.pt>`: a torch.compile'd pointwise kernel whose
first output is finite and correct (bf16) and whose second output goes NaN on one element. The adapter test
needs a capsule whose judged output is correct; a capture of a kernel that wrote NaN is not one.

    NAN_CAPTURE_DIR=<dir> NAN_CAPTURE_DATA=1 NAN_CAPTURE_ARM_AFTER_STEPS=1 \\
    NAN_CAPTURE_SUSPEND=torch._dynamo.eval_frame:OptimizedModule.__call__ \\
        python3 tests/twins/make_inductor_capsule.py        (in the PyTorch image, on a GPU)
    python3 tests/twins/test_adapters.py inductor <dir>/rank0_*.pt
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from op_nan_capture import capture_from_env  # noqa: E402


class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(256, device="cuda") * 0.1 + 1)

    def forward(self, x):
        x32 = x.float()
        return (x32 * self.w + 1.0).to(torch.bfloat16), torch.sqrt(x32)  # sqrt is NaN where x < 0


def main():
    m = torch.compile(M())
    cap = capture_from_env()
    try:
        for step in range(6):
            cap.step()
            x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16).abs()
            if step >= 3:
                x[3, 5] = -1.0
            m(x)
            torch.cuda.synchronize()
        cap.close()
    except RuntimeError as e:  # the capture raises once it has written the capsule
        if "[op-nan]" not in str(e):
            raise
        print(e, flush=True)
    print("CAPSULE_DONE", flush=True)


if __name__ == "__main__":
    main()
