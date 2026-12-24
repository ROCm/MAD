"""Test only: module classes with a planted fault, importable by a reproducer's replay (test_train_tap.py)."""
import torch


def install_foreach_adam_fault(scale=1.3):
    """torch's foreach Adam(W) kernel path applies `scale` x the update -- a wrong optimizer kernel inside the
    step (the hooks around optimizer.step see it). The for-loop path (foreach=False, fused=False: the optimizer
    check's float64 reference) is untouched."""
    import torch.optim.adam as adam
    orig = adam._multi_tensor_adam

    def faulty(params, *a, **kw):
        before = [p.detach().clone() for p in params]
        orig(params, *a, **kw)
        with torch.no_grad():
            for p, b in zip(params, before):
                p.add_((scale - 1.0) * (p - b))
    adam._multi_tensor_adam = faulty


class BiasedLinear(torch.nn.Linear):
    """A Linear whose output is off by 5% of its mean magnitude, the same sign every call -- in float32 / 16-bit
    only, as a wrong low-precision kernel is: the module check's float64 recompute takes the other path. (A fault
    in the formula itself would be recomputed the same way in float64 and is not a kernel fault.)"""

    def forward(self, x):
        y = super().forward(x)
        return y if y.dtype == torch.float64 else y + 0.05 * y.detach().abs().mean()


class NaNLinear(torch.nn.Linear):
    """A Linear whose output has one NaN, in float32 / 16-bit only: made by this call, not by the formula -- the module
    check's float64 recompute is finite."""

    def forward(self, x):
        y = super().forward(x)
        if y.dtype == torch.float64:
            return y
        bad = torch.zeros_like(y)
        bad.view(-1)[3] = float("nan")
        return y + bad


class FlakyLinear(torch.nn.Linear):
    """A Linear whose output is wrong in one call out of `every` (a few elements x 100) -- an intermittent fault, a
    race's shape: a replay's median over iterations is clean, its count of bad iterations is not
    (test_modcheck_replay.py)."""
    every = 5
    calls = 0

    def forward(self, x):
        y = super().forward(x)
        if y.dtype == torch.float64:
            return y
        FlakyLinear.calls += 1
        if FlakyLinear.calls % FlakyLinear.every == 0:
            y = y.clone()
            y.view(-1)[:8] *= 100.0
        return y


class LowPrecisionFaultLinear(torch.nn.Linear):
    """A Linear whose output is 5% off in bf16 / fp16 only (a wrong low-precision kernel): WRONG under autocast,
    CLEAN with ND_DIFF_AUTOCAST=0 (test_modcheck_package.sh: the switch reaches the replay)."""

    def forward(self, x):
        y = super().forward(x)
        return y + 0.05 * y.detach().abs().mean() if y.dtype in (torch.bfloat16, torch.float16) else y
