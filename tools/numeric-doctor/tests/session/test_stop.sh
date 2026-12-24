#!/bin/bash
# Stopping `nd run` without a GPU: RUNTIME=native, and RUNTIME=apptainer through a stub `apptainer` that runs the
# command on this host.  A command that acts on TERM ends with its own rc, at once; one that does not (a rank inside
# a hung GPU sync: here TERM ignored, and a child in its own session, as torchrun starts its ranks) is KILLed after
# ND_KILL_GRACE seconds, the child too, and the job script around it lives on -- also under `timeout -s TERM`, as
# diff_wave.sh's ARM_TIMEOUT runs an arm.
#
#   bash tests/session/test_stop.sh        (login node, no torch, no GPU)
#
# Last line: STOP_TEST=PASS|FAIL <what failed>.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd -P)
T=$(mktemp -d /tmp/nd-stop.XXXX)
mkdir -p "$T/bin"; echo sif > "$T/x.sif"; ln -s "$R" "$T/mnt"      # the stub's "bind" of PROJ
cat > "$T/bin/apptainer" <<'P'
#!/bin/bash
# apptainer exec <flags> <sif> <argv...>: the command as a child, TERM passed on to it, as the real one does
while [ "$1" != "$SIF" ]; do shift; done; shift
"$@" & c=$!
trap 'kill -TERM $c 2>/dev/null' TERM
while :; do wait $c; rc=$?; kill -0 $c 2>/dev/null || exit $rc; done
P
chmod +x "$T/bin/apptainer"
export PATH=$T/bin:$PATH SIF=$T/x.sif PROJ=$R CONTAINER_PROJ=$T/mnt ND_ALLOW_NO_GPU=1 NODE_SCRATCH=$T/scratch
export SCHED=local NGPUS=8 ND_KILL_GRACE=3
unset ND_ENV ND_ART_HOST
cat > "$T/hang.sh" <<P
trap '' TERM
setsid bash -c 'echo \$\$ > $T/rank; exec sleep 300' &
echo \$\$ > $T/main; exec sleep 300
P
cat > "$T/good.py" <<P
import signal, sys, time
signal.signal(signal.SIGTERM, lambda *a: sys.exit(7))
open("$T/main", "w").write("1")
time.sleep(300)
P
fail=""
up() { for _ in $(seq 100); do [ -s "$1" ] && return; sleep 0.1; done; fail="$fail $rt:not-started"; }
for rt in native apptainer; do
  rm -f "$T/main" "$T/rank"
  RUNTIME=$rt bash "$R/scripts/nd" run -- "python3 $T/good.py" > "$T/$rt.good" 2>&1 & p=$!
  up "$T/main"; s=$SECONDS; kill -TERM $p; wait $p; rc=$?
  [ $rc = 7 ] && [ $((SECONDS - s)) -le 2 ] || fail="$fail $rt:graceful(rc=$rc,$((SECONDS - s))s)"
  grep -q 'KILL' "$T/$rt.good" && fail="$fail $rt:graceful-KILLed"

  for how in term timeout; do
    rm -f "$T/main" "$T/rank"; s=$SECONDS
    if [ $how = term ]; then
      RUNTIME=$rt bash "$R/scripts/nd" run -- "bash $T/hang.sh" > "$T/$rt.$how" 2>&1 & p=$!
      up "$T/main"; up "$T/rank"; s=$SECONDS; kill -TERM $p; want=137
    else
      RUNTIME=$rt timeout -s TERM 3 bash "$R/scripts/nd" run -- "bash $T/hang.sh" > "$T/$rt.$how" 2>&1 & p=$!; want=124
    fi
    ( sleep 30; kill -KILL $p ) 2>/dev/null & w=$!       # the old behaviour: it never ends
    wait $p; rc=$?; el=$((SECONDS - s)); kill $w 2>/dev/null
    [ $rc = $want ] && [ $el -ge 3 ] && [ $el -le 12 ] || fail="$fail $rt:$how(rc=$rc,${el}s)"
    for f in main rank; do
      q=$(cat "$T/$f" 2>/dev/null); [ -n "$q" ] || { fail="$fail $rt:$how:no-$f"; continue; }
      kill -0 "$q" 2>/dev/null && { fail="$fail $rt:$how:$f-alive"; kill -KILL "$q"; }
    done
  done
done
[ -n "$fail" ] && { echo "STOP_TEST=FAIL$fail (kept $T)"; exit 1; }
rm -rf "$T"
echo "STOP_TEST=PASS"
