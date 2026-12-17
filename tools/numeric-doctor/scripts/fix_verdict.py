#!/usr/bin/env python3
"""debug-numeric step 8: the verdict of a fix package's validate.sh, read from its arms' output.

    python3 fix_verdict.py <validate log> --expect-hits N [--arms NAME,NAME,...]

validate.sh (make_fix_validate.py) runs it on its own output.  Prints EXPECTED_STOCK_HITS=N, one line per
arm it could read, and the last line

    VALIDATE_RESULT=PASS       the control (stock) reproduced >= 3 times and every fix arm hit 0
    VALIDATE_RESULT=FAIL       a fix arm still hit, printed no result, or a tool said FAIL
    VALIDATE_RESULT=VOID       the control did not reproduce, or hit < 3 times: underpowered, not a pass
    VALIDATE_RESULT=UNCHECKED  no result line this knows: read the arms' own lines

exit 0 (PASS, UNCHECKED), 1 (FAIL), 3 (VOID).  --arms: the fix arms validate.sh runs; one whose name is in
no counted arm line is FAIL (`missing`) -- an arm that printed nothing read as PASS once (2026-12-07-3).  A shipped validate.sh that reported "1/1 -> 0/1" and one
that compared one capsule passed as validations (2026-12-06-4): the power rule (step8-fix.md item 3,
>= 3 expected hits) was in the doc, not in the script.

Known result lines: env_workaround_validate.sh (`== ARM <arm>` blocks, `non-finite on n/N`),
aiter_fix_validate.sh (`FIX_VALIDATE=`), inductor_fix_values.py (`INDUCTOR_FIX_RESULT=`),
collective_arms.sh (`ARMS_RESULT=<n> stock=n/N <name>=n/N ...`), fix_values.py (`VALUES=`: a values
check, AND-ed in).  A hand-written values.py: print `ARM <name> hits=<n>/<N>` per arm (name `stock*` =
a control; also `ARM=<name> ... nonfinite_runs=n/N`) and it is read too.  Fix arms without a control arm: VOID.
"""
import argparse
import re
import sys

POWER = 3


def arms_from(text):
    """[(name, hits or None, runs or None, control?)] from the known per-arm formats."""
    arms = []
    # env_workaround_validate.sh: "== ARM STOCK=1" ... "  non-finite on 72/525000 chain runs"
    for blk in re.split(r'^== ARM ', text, flags=re.M)[1:]:
        name = blk.split('\n', 1)[0].strip()
        m = re.search(r'non-finite on (\d+)/(\d+)', blk)
        arms.append((name, int(m.group(1)) if m else None, int(m.group(2)) if m else None,
                     name.startswith('STOCK')))
    # collective_arms.sh: ARMS_RESULT=3 stock=1000/1000 T1=0/1000 stock_again=1000/1000
    for m in re.finditer(r'^ARMS_RESULT=\d+(.*)$', text, flags=re.M):
        for name, n, N in re.findall(r'(\S+?)=(\d+)/(\d+)', m.group(1)):
            arms.append((name, int(n), int(N), name.lower().startswith('stock')))
    # inductor_fix_values.py: INDUCTOR_FIX_ARM arm=stock replaced=0 nonfinite_runs=100/100 ... -- read per arm, so its
    # INDUCTOR_FIX_RESULT=OK alone cannot pass a check with < 3 stock hits (2026-12-07)
    for name, n, N in re.findall(r'^INDUCTOR_FIX_ARM arm=(\S+) .*?nonfinite_runs=(\d+)/(\d+)', text, flags=re.M):
        arms.append((name, int(n), int(N), name.lower().startswith('stock')))
    # a hand-written arm line: `ARM <name> hits=n/N`, also `ARM=<name> ... nonfinite_runs=n/N` / `nonfinite=n`
    # (the forms 2026-12-06-4's values.py scripts printed); one line per arm, the first that counts
    seen = set()
    for name, n, N in re.findall(r'^ARM[= ](\S+?):?\s.*?\b(?:hits|nonfinite_runs|nonfinite)=(\d+)(?:/(\d+))?',
                                 text, flags=re.M):
        if name in seen:
            continue
        seen.add(name)
        # a bare `nonfinite=<n>` counts bad VALUES of one launch, not runs: one run, hit or not (445440
        # non-finite elements read as 445440 hits of a check that ran one launch per arm, 2026-12-06-4)
        n, N = (int(n), int(N)) if N else (min(int(n), 1), 1)
        arms.append((name, n, N, name.lower().startswith('stock')))
    return arms


def verdict(text, expected=()):
    notes, fail, void, ok = [], False, False, False
    arms = arms_from(text)
    counted = [ln for ln in text.splitlines() if re.search(r'\d+/\d+', ln)]
    for name in expected:
        if not any(name in a[0] for a in arms) and not any(name in ln for ln in counted):
            notes.append('ARM %s: missing (no counted result line)' % name)
            fail = True
    if arms and not any(c for _, _, _, c in arms):
        # fix arms with no control beside them: a clean fix arm says nothing without a stock arm that
        # reproduces in the same run (2026-12-06-4: a shipped check ran only its fix arms)
        notes.append('no control (stock) arm: the fix arms\' 0 proves nothing')
        void = True
    for name, n, N, ctl in arms:
        if n is None:
            notes.append('ARM %s: no result line' % name)
            fail = fail or not ctl
            void = void or ctl
        elif ctl:
            notes.append('ARM %s (control): %d/%s%s' % (name, n, N or '-', '' if n >= POWER else
                                                          '  < %d hits: underpowered' % POWER))
            void = void or n < POWER
            ok = True
        else:
            notes.append('ARM %s: %d/%s%s' % (name, n, N or '-', '' if n == 0 else '  still hits'))
            fail = fail or n > 0
            ok = True
    for v in re.findall(r'^INDUCTOR_FIX_RESULT=(\w+)', text, flags=re.M):
        notes.append('INDUCTOR_FIX_RESULT=%s' % v)
        fail, void, ok = fail or v == 'FAIL', void or v == 'NO_REPRO', True
    for v in re.findall(r'^FIX_VALIDATE=(\w+)', text, flags=re.M):
        under = 'stock hit < 3' in text
        notes.append('FIX_VALIDATE=%s%s' % (v, ' (stock hit < 3)' if under else ''))
        void = void or (v != 'PASS' and under)
        fail = fail or (v != 'PASS' and not under)
        ok = True
    for v in re.findall(r'^(?:FIX_)?VALUES(?:_RESULT)?=(\w+)', text, flags=re.M):
        notes.append('VALUES=%s' % v)
        fail = fail or v not in ('OK', 'PASS')
    if fail:
        return 'FAIL', notes
    if void:
        return 'VOID', notes
    return ('PASS' if ok else 'UNCHECKED'), notes


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('log')
    p.add_argument('--expect-hits', type=float, required=True,
                   help='stock hits the arms\' size implies (rate x runs): >= 3')
    p.add_argument('--arms', default='', help='comma-separated fix arm names that must each report a count')
    a = p.parse_args()
    text = re.sub(r'\x1b\[[0-9;]*m', '', open(a.log, errors='replace').read())
    print('EXPECTED_STOCK_HITS=%g%s' % (a.expect_hits, '' if a.expect_hits >= POWER else
                                       '  (< %d: the arms are too small to show a fix)' % POWER))
    v, notes = verdict(text, [x for x in a.arms.split(',') if x])
    if a.expect_hits < POWER and v == 'PASS':
        v, notes = 'VOID', notes + ['expected stock hits < %d: underpowered' % POWER]
    for n in notes:
        print('  ' + n)
    print('VALIDATE_RESULT=%s' % v)
    return {'PASS': 0, 'UNCHECKED': 0, 'FAIL': 1, 'VOID': 3}[v]


if __name__ == '__main__':
    sys.exit(main())
