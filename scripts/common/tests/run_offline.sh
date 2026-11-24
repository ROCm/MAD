#!/bin/bash
# Every GPU-free check of the distributed-inference launchers, in one command: the static
# checks (scripts/common/check_*.py), every *_assert.sh suite, the vllm_dissag offline suites,
# the unittest directories under scripts/common, and the snapshot harness in each of its modes. Each suite is found by its location, so a
# suite added later runs without editing this file or the CI workflow that calls it.
#
#   bash scripts/common/tests/run_offline.sh          # from the MAD root
#
# Needs bash, python3 and PyYAML; no GPU, scheduler or Docker. Exit status 1 when any fails.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

failed=()
run() {  # NAME CMD...
    local name="$1"; shift
    local out
    if out="$("$@" 2>&1)"; then
        echo "ok   ${name}"
    else
        echo "FAIL ${name}"
        echo "${out}" | tail -40 | sed 's/^/     /'
        failed+=("${name}")
    fi
}

for f in scripts/common/check_*.py; do
    [ -f "$f" ] && run "$f" python3 "$f"
done
for f in scripts/common/tests/*_assert.sh scripts/sglang_disagg/tests/*_assert.sh \
         scripts/vllm_multinode/tests/*_assert.sh; do
    [ -f "$f" ] && run "$f" bash "$f"
done
[ -f docker/patches/verify.py ] && run "docker/patches/verify.py --offline" python3 docker/patches/verify.py --offline
[ -f scripts/vllm_dissag/tests/run_all.sh ] && run "vllm_dissag offline suites" bash scripts/vllm_dissag/tests/run_all.sh
for d in scripts/common/*/tests; do
    ls "$d"/test_*.py >/dev/null 2>&1 && run "unittest $d" python3 -m unittest discover -s "$d" -t "$d"
done
for f in scripts/common/tests/test_*.py; do
    [ -f "$f" ] && run "$f" python3 "$f"
done

# The snapshot harness: every card through the real launchers (recorded cases, then each
# dispatch and input form against the card's own run). Each mode runs if this checkout has it.
snap=scripts/common/tests/snapshot/snapshot.py
if [ -f "$snap" ]; then
    run "snapshot" python3 "$snap"
    help="$(python3 "$snap" --help 2>&1)"
    for mode in --spooled --spec-file "--equivalence spur-array" "--equivalence k8s-indexed" --from-emitted; do
        case "$help" in *"${mode%% *}"*) run "snapshot $mode" python3 "$snap" $mode ;; esac
    done
fi

if [ ${#failed[@]} -gt 0 ]; then
    echo "${#failed[@]} failed: ${failed[*]}"
    exit 1
fi
echo "all offline checks passed"
