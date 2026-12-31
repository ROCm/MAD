#!/usr/bin/env python3
"""Compare two arms of an A/B by counts: rates, exact 95% CIs, Fisher exact test (stdlib only).

    python3 scripts/ab_stats.py 0/300000 120/300000     # arm under test first, control second
    python3 scripts/ab_stats.py 3/4 1/4

Each argument is <bad>/<total> (corrupted copies / copies, or NaN trials / ended trials).
The decision test is the two-sided Fisher exact test; the one-sided p (arm 1 lower) is printed for
reference. With several arms against one control, multiply each p by the number of arms (Bonferroni).
Whether a 0 in the arm is a powered CLEAN is power.py's question: `power.py <control> --clean <arm>`.
p-values below 1e-300 print as "< 1e-300" (floating-point underflow, not 0).

Last line: FISHER_P=<two-sided p>.
"""
import math
import sys


def lchoose(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    return min(1.0, sum(math.exp(lchoose(n, i) + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(k + 1)))


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided CI for k hits in n, by bisection on the binomial CDF."""
    if n == 0:
        return 0.0, 1.0

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p) < alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) > alpha / 2)
    return lower, upper


def fisher(a, n1, c, n2):
    """(two-sided p, one-sided p for 'arm 1 rate < arm 2 rate') of a/n1 vs c/n2."""
    K = a + c
    if n1 + n2 > 2_000_000:
        # exact Fisher over millions of trials is slow in pure Python; conditional on K hits, a is
        # binomial(K, n1/(n1+n2)) to excellent approximation when hits are rare
        p = n1 / (n1 + n2)
        pmf = {x: math.exp(lchoose(K, x) + x * math.log(p) + (K - x) * math.log1p(-p)) for x in range(K + 1)}
    else:
        tot = lchoose(n1 + n2, K)
        pmf = {x: math.exp(lchoose(n1, x) + lchoose(n2, K - x) - tot) for x in range(max(0, K - n2), min(n1, K) + 1)}
    two = sum(v for v in pmf.values() if v <= pmf[a] * (1 + 1e-7))
    less = sum(v for x, v in pmf.items() if x <= a)
    return min(1.0, two), min(1.0, less)


def fmt(p):
    return '< 1e-300' if p < 1e-300 else '%.3g' % p


def parse(s):
    try:
        k, n = (int(x.replace(',', '')) for x in s.split('/'))
    except ValueError:
        sys.exit('ab_stats: %r is not <bad>/<total>' % s)
    if not 0 <= k <= n or n == 0:
        sys.exit('ab_stats: %r: need 0 <= bad <= total, total > 0' % s)
    return k, n


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    (a, n1), (c, n2) = parse(argv[0]), parse(argv[1])
    for name, k, n in (('arm    ', a, n1), ('control', c, n2)):
        lo, hi = clopper_pearson(k, n)
        print('%s %d/%d = %.3g  95%% CI [%.3g, %.3g]' % (name, k, n, k / n, lo, hi))
    two, less = fisher(a, n1, c, n2)
    print('Fisher%s: two-sided p = %s; one-sided (arm lower) p = %s'
          % (' (conditional binomial, large n)' if n1 + n2 > 2_000_000 else ' exact', fmt(two), fmt(less)))
    print('FISHER_P=%s' % fmt(two).replace('< ', '<'))


if __name__ == '__main__':
    main(sys.argv[1:])
