#!/bin/bash
# diff_wave.sh SEEDS=k without a GPU: a stub `nd` whose `run` writes a synthetic training curve to $ND_DIFF_OUT --
# a 6% loss drift unless the arm turns TF32 off (a planted TF32 bug; at 4%, near the 3-seed wave's power limit, about
# one test run in 20 named no switch). The seeds wave must say DIVERGE and name
# the tf32 switch. Then (SCEN=race) the run-to-run noise only where TF32 is on -- the same-seed repeat must say
# CONVERGE_NONDETERMINISTIC; and an image reference: REF recorded in one wave (RECORDED), read by A's (REF_FROM).
#
#   bash tests/converge/test_seed_wave.sh        (login node, no torch)
#
# Last line: SEED_WAVE_TEST=PASS|FAIL <result line>.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd -P)
T=$(mktemp -d /tmp/nd-seedwave.XXXX)
mkdir -p "$T/repo/scripts" "$T/art"
for f in "$R"/scripts/*; do ln -s "$f" "$T/repo/scripts/"; done
rm "$T/repo/scripts/nd"
cat > "$T/repo/scripts/nd" <<'EOF'
#!/bin/bash
[ "$1" = run ] || exit 0; shift
while [ $# -gt 0 ]; do case $1 in --env) export "$2"; shift 2;; --) shift; break;; *) shift 2;; esac; done
python3 - <<'PY'
import os, json, math, random
seed = int(os.environ.get("ND_SEED", "0"))
bias = 0.0 if os.environ.get("ND_DIFF_TF32") == "0" or os.environ.get("GOODIMG") else 0.06
data, own, w = random.Random(seed), random.Random(os.environ["ND_DIFF_OUT"]), 0.0
if os.environ.get("SCEN") == "race" and bias == 0.0:
    own = random.Random(seed)          # deterministic: a repeat of the seed is bit-identical
with open(os.path.join(os.environ["ND_DIFF_OUT"], "outputs.jsonl"), "w") as f:
    f.write(json.dumps({"kind": "meta", "framework": "torch"}) + "\n")
    for t in range(600):
        w += own.gauss(0, 1e-4)
        loss = (3 * math.exp(-t / 300) + 2) * math.exp(data.gauss(0, 0.02) + w) * (1 + bias * t / 600)
        f.write(json.dumps({"kind": "step", "i": t, "loss": loss}) + "\n")
PY
EOF
chmod +x "$T/repo/scripts/nd"
out=$(cd "$T" && ND_REPO_HOST=$T/repo ND_ART_HOST=$T/art NGPUS=8 RUNTIME=native FRAMEWORK=torch SEEDS=3 \
  CMD='python3 train.py --seed $ND_SEED' bash "$R/scripts/jobs/diff_wave.sh" 2>&1)
last=$(printf '%s\n' "$out" | grep '^CONVERGE_WAVE_RESULT=' | tail -n 1)
a2=$(printf '%s\n' "$out" | grep -c 'DIFF_ARM_DONE A2')
wave() { (cd "$T" && ND_REPO_HOST=$T/repo ND_ART_HOST=$T/art NGPUS=8 RUNTIME=native FRAMEWORK=torch SEEDS=3 \
  CMD='python3 train.py --seed $ND_SEED' "$@" bash "$R/scripts/jobs/diff_wave.sh" 2>&1); }
race=$(SCEN=race wave env ARMS='A REF')
refw=$(SCEN=race GOODIMG=1 wave env SEEDS=5 ARMS=REF REF_PLAIN=1 OUT=$T/art/diff/goodimg | tail -n 1)
img=$(SCEN=race wave env SEEDS=5 ARMS=A REF_FROM=$T/art/diff/goodimg | grep '^CONVERGE_WAVE_RESULT=' | tail -n 1)
rm -rf "$T"
fail=""
printf '%s\n' "$race" | grep -q '^CONVERGE_NONDETERMINISTIC' || fail="$fail race:no-NONDETERMINISTIC"
printf '%s\n' "$race" | grep -q 'same_seed=A:differs@[0-9]*,REF:identical' || fail="$fail race:same_seed"
case $refw in CONVERGE_WAVE_RESULT=RECORDED*) ;; *) fail="$fail refwave:$refw" ;; esac
case $img in "CONVERGE_WAVE_RESULT=DIVERGE "*) ;; *) fail="$fail ref_from:$img" ;; esac
[ -n "$fail" ] && { echo "SEED_WAVE_TEST=FAIL$fail"; exit 1; }
case $last in
  "CONVERGE_WAVE_RESULT=DIVERGE switch=tf32 "*) [ "$a2" = 0 ] && { echo "SEED_WAVE_TEST=PASS $last"; exit 0; } ;;
esac
printf '%s\n' "$out" | tail -n 20
echo "SEED_WAVE_TEST=FAIL ${last:-no result line} (A2 runs: $a2)"
exit 1
