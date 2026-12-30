#!/bin/bash
# nd session / nd x without a GPU: SCHED=local + RUNTIME=native (the holder is a local job, nd x runs on this
# host), two profiles (A and REF in A/good) with different IMAGE / EXTRA_ENV.  Checks: start (ready), status,
# one command (output, rc, log, the right profile), --env-file, --timeout, fan-out (all commands, per-command
# profile, GPU groups never shared at the same time, more commands than groups queue, parallel), the Slurm
# command line (ND_X_DRYRUN), stop (the holder gone).
#
#   bash tests/session/test_session.sh        (login node, no torch, no GPU)
#
# Last line: SESSION_TEST=PASS|FAIL <what failed>.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd -P)
ND=$R/scripts/nd
T=$(mktemp -d /tmp/nd-session.XXXX)
A=$T/art; G=$A/good; mkdir -p "$G"
cat > "$T/p.env" <<'P'
SCHED=local
RUNTIME=native
NGPUS=8
P
"$ND" profile "$T/p.env" --art "$A" IMAGE=imgA EXTRA_ENV="WHICH=A" >/dev/null
"$ND" profile "$T/p.env" --art "$G" IMAGE=imgB EXTRA_ENV="WHICH=REF" >/dev/null
export ND_ENV=$A/env.sh
fail=""
chk() { printf '%s\n' "$2" | grep -qE -- "$3" || { fail="$fail $1"; echo "--- $1: no /$3/ in:"; printf '%s\n' "$2" | tail -n 8; }; }

out=$("$ND" session start --images "$G/env.sh" --time 0:10:00 --wait 30 2>&1)
chk start "$out" '^ND_SESSION=local:[0-9]+ NODE=.* IMAGES=ready'
out=$("$ND" session status 2>&1); chk status "$out" 'STATE=RUNNING .*IMAGES=ready GPUS=8'
out=$("$ND" session start --wait 5 2>&1); chk reuse "$out" '^SESSION_EXISTS'

out=$("$ND" x --gpus 1 -- 'echo "hi $WHICH $IMAGE gpu=$HIP_VISIBLE_DEVICES art=$ND_ART"' 2>&1); rc=$?
chk x1 "$out" "^hi A imgA gpu=1 art=$A\$"; chk x1rc "$out" '^ND_X rc=0 gpus=1 secs=[0-9]+ log=.*x_x_.*\.log$'
[ $rc = 0 ] || fail="$fail x1-exit:$rc"
log=$(printf '%s\n' "$out" | sed -n 's/^ND_X .* log=//p'); grep -q '^hi A' "$log" 2>/dev/null || fail="$fail x1-log"
out=$("$ND" x --env-file "$G/env.sh" -- 'echo "ref $WHICH $IMAGE art=$ND_ART"; exit 3' 2>&1); rc=$?
chk xref "$out" "^ref REF imgB art=$G\$"; [ $rc = 3 ] || fail="$fail xref-exit:$rc"
# a REF profile's own ND_ENV finds the parent's session
out=$(ND_ENV=$G/env.sh "$ND" x -- 'echo "own $WHICH"' 2>&1); chk xrefenv "$out" '^own REF$'
s0=$SECONDS; out=$("$ND" x --timeout 2 -- 'sleep 30' 2>&1); rc=$?
[ $rc = 124 ] && [ $((SECONDS - s0)) -lt 15 ] || fail="$fail timeout:rc=$rc,$((SECONDS - s0))s"

# fan-out: 10 commands, 2 GPUs each -> 4 groups; A for 0-4, REF for 5-9; each records its GPUs and times
mkdir -p "$A/fan"
c='s=$(date +%s.%N); sleep 1; echo "$ND_X_I $WHICH $HIP_VISIBLE_DEVICES $s $(date +%s.%N)" > '$A'/fan/$ND_X_I; echo "done $ND_X_I $WHICH"'
s0=$SECONDS
out=$("$ND" x --fan --gpus-per 2 --name fan "$c" "$c" "$c" "$c" "$c" --env-file "$G/env.sh" "$c" "$c" "$c" "$c" "$c" 2>&1); rc=$?
el=$((SECONDS - s0))
chk fanhead "$out" '^ND_X_FAN session=local:[0-9]+ .*cmds=10 slots=4 gpus-per=2'
chk fandone "$out" '^ND_X_FAN_DONE n=10 ok=10 failed=0'
[ "$(printf '%s\n' "$out" | grep -c '^ND_X cmd=[0-9] rc=0 gpus=[0-9],[0-9] ')" = 10 ] || fail="$fail fan-lines"
chk fantail "$out" '^  \| done 7 REF$'
[ $rc = 0 ] || fail="$fail fan-exit:$rc"
[ $el -lt 9 ] || fail="$fail fan-not-parallel:${el}s"
python3 - "$A/fan" <<'PY' || fail="$fail fan-overlap"
import sys, os
rows = [open(os.path.join(sys.argv[1], f)).read().split() for f in os.listdir(sys.argv[1])]
assert len(rows) == 10, len(rows)
for i, w, g, s, e in rows:
    assert w == ("A" if int(i) < 5 else "REF"), (i, w)
for a in rows:
    for b in rows:
        if a is not b and set(a[2].split(",")) & set(b[2].split(",")):
            assert float(a[4]) <= float(b[3]) or float(b[4]) <= float(a[3]), (a, b)
PY
# a fan file, with a failing command and a profile switch
printf '%s\n' 'echo one $WHICH' '--env-file '"$G/env.sh" 'echo two $WHICH; exit 5' > "$T/cmds"
out=$("$ND" x --fan-file "$T/cmds" 2>&1); rc=$?
chk ffile "$out" '^ND_X cmd=1 rc=5 .*profile=good'; chk ffile2 "$out" '^  \| one A$'
chk ffdone "$out" 'ND_X_FAN_DONE n=2 ok=1 failed=1'; [ $rc = 1 ] || fail="$fail ffile-exit:$rc"

# the Slurm command line, without Slurm: a recorded slurm session
J=$T/sl; mkdir -p "$J/jobs"; cp "$A/env.sh" "$J/env.sh"; sed -i -e 's/^SCHED=.*/SCHED=slurm/' -e "s|^ND_ART_HOST=.*|ND_ART_HOST=$J|" "$J/env.sh"
printf 'id=slurm:4242\nlog=/dev/null\n' > "$J/jobs/s1.job"; echo s1 > "$J/jobs/SESSION"
printf 'job=4242\nnode=nodeX\ngpus=8\nimages=ready\nstate=up\n' > "$J/jobs/s1.session"
out=$(ND_X_DRYRUN=1 ND_ENV=$J/env.sh "$ND" x --env-file "$G/env.sh" --timeout 60 --env K=1 -- 'python3 -c 1' 2>&1)
chk plan "$out" '^ND_X_PLAN cmd=0 gpus=0 argv=srun --jobid=4242 --overlap -w nodeX -N1 -n1 .* timeout -k 30 60 env '
chk planenv "$out" "-u IMAGE .*ND_ENV=$G/env.sh bash $ND run --gpus 0 --name ndx-4242-x-0-[0-9]+ --env ND_X_I=0 --env K=1 -- "
out=$(ND_X_DRYRUN=1 ND_ENV=$J/env.sh "$ND" x --fan --gpus-per 8 a b 2>&1)
[ "$(printf '%s\n' "$out" | grep -c '^ND_X_PLAN cmd=[01] gpus=all ')" = 2 ] || fail="$fail plan-fan"
out=$("$ND" x 'no dashes' 2>&1); chk usage "$out" 'the command goes after --'

hp=$(sed -n 's/^id=local://p' "$A/jobs/session.job")
out=$("$ND" session stop 2>&1); chk stop "$out" '^SESSION_STOPPED local:'
sleep 1; kill -0 "$hp" 2>/dev/null && fail="$fail holder-alive"
out=$("$ND" x -- true 2>&1); chk nosession "$out" 'no session'
[ -z "$fail" ] && rm -rf "$T"
[ -n "$fail" ] && { echo "SESSION_TEST=FAIL$fail (kept $T)"; exit 1; }
echo "SESSION_TEST=PASS"
