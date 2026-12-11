"""replay_nan_op's _scaled_mm magnitude bound (the fast [2] / terminal reference) against the full fp64 product.

    python3 tests/scaled_mm_bound/test_bound.py      (any PyTorch image with FP8, one GPU)

Cases, each on GPU operands as the replay binds them:
  tensorwise   e4m3fn x e4m3fn, scalar scales: bound >= max|ref|, sampled rows == the full reference's rows
  mixed        e5m2 x e4m3fn, scalar scales, saturated 448 entries
  rowwise      scale_a (M,1), scale_b (1,N): same two checks
  zero         an all-zero A: bound 0
  overflow     scales of 1e30: the bound exceeds bfloat16's max, so _bound_fits says no (the full product runs)
  blockwise    an unmodelled scale layout: None (the full product runs)
Last line: SCALED_MM_BOUND=PASS|FAIL <n> <failed>.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
sys.argv = [sys.argv[0]]
import torch                                            # noqa: E402
import replay_nan_op as r                               # noqa: E402
r._import_torch()

FAILS, N = [], [0]


def check(name, ok, why=""):
    N[0] += 1
    print("%-12s %s  %s" % (name, "ok  " if ok else "FAIL", why), flush=True)
    if not ok:
        FAILS.append(name)


def operands(M, K, N_, da, db, sa, sb, zero=False):
    g = torch.Generator().manual_seed(M + K + N_)
    A = torch.zeros(M, K) if zero else torch.randn(M, K, generator=g) * 2
    B = torch.randn(N_, K, generator=g) * 50
    B[0, :3] = 448.0
    return [A.to(da).cuda(), B.to(db).cuda().t(), sa.cuda(), sb.cuda(), None, None, torch.bfloat16]


def full(a):
    return r._ref_scaled_mm(None, r._cpu64(a[:6]), {})


def case(name, a):
    fast = r._scaled_mm_bound_ref(a, {})
    ref = full(a)
    rmax = ref.abs().max().item()
    check(name, fast is not None and fast["bound"] >= rmax and r._bound_fits(fast, torch.bfloat16)
          and torch.equal(fast["sample"], ref.index_select(0, fast["rows"])),
          "bound %.4g >= max|ref| %.4g, %d sampled rows equal" % (fast["bound"], rmax, len(fast["rows"]))
          if fast else "no bound")
    return a


e4, e5 = torch.float8_e4m3fn, torch.float8_e5m2
one = torch.tensor(1.0)
case("tensorwise", operands(300, 512, 96, e4, e4, torch.tensor(0.5), torch.tensor(0.01)))
case("mixed", operands(300, 512, 96, e5, e4, torch.tensor(1.7e-5), torch.tensor(0.012)))
case("rowwise", operands(300, 512, 96, e4, e4, torch.rand(300, 1) + 0.1, torch.rand(1, 96) + 0.1))
z = operands(300, 512, 96, e5, e4, torch.tensor(1.7e-17), torch.tensor(0.012), zero=True)
fz = r._scaled_mm_bound_ref(z, {})
check("zero", fz is not None and fz["bound"] == 0.0, "bound %s" % (fz and fz["bound"]))
o = operands(64, 512, 32, e4, e4, torch.tensor(1e30), torch.tensor(1e30))
fo = r._scaled_mm_bound_ref(o, {})
check("overflow", fo is not None and not r._bound_fits(fo, torch.bfloat16), "bound %.3g" % fo["bound"] if fo else "")
b = operands(64, 512, 32, e4, e4, torch.ones(64, 4), torch.ones(4, 32))
check("blockwise", r._scaled_mm_bound_ref(b, {}) is None)
print("SCALED_MM_BOUND=%s %d %s" % ("FAIL" if FAILS else "PASS", N[0], ",".join(FAILS)))
sys.exit(1 if FAILS else 0)
