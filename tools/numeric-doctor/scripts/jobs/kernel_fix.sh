#!/bin/bash
#SBATCH --job-name=nd-kernel-fix
#SBATCH --nodes=1
#SBATCH --time=00:45:00
# The kernel lane's fix job (reference/kernel-lane.md): every fix candidate on the reproducer, and the reproducer
# packaged and verified, in one whole-node allocation:
#   * GPUs 1..: every candidate -- CANDS (the probe's fixed_by variants, library variables) plus the deep job's `pin`
#     (the merged TunableOp pin file) and `patch` (the minimal CLEAN patch's overlay) -- and the stock call, on every
#     WRONG capsule of the probe, one modcheck_replay.py process each, the probe's contention and --dynamic,
#     ITERS iterations (scripts/kernel_lane.py fix);
#   (a WRONG op capsule of the op check, opcheck_<op>_<i>.pt, is one more capsule: replayed alone)
#   * GPU 0, at the same time: modcheck_package.sh on the probe's capsule (CONTEND = the probe's mode; SWITCH_ENV =
#     PKG_SWITCH, default the first CANDS entry that names no file) -- the step-6 tarball, verified extracted.
# The model side is ONE seeds wave with every candidate an arm, submitted in the same call (kernel-lane.md):
#   CMD='<A>' SEEDS=3 ARMS='A REF' ENV_ARMS='<the same CANDS string>' ... nd submit --name fixwave ... -- diff_wave.sh
#
#   PROBE_DIR=<ART>/diff/<probe job> [DEEPEN=<PROBE_DIR>/kernel_lane/deepen.json] [CANDS='<name>=<VAR=V ...>;...']
#   [ITERS=600] [PKG=1] [PKG_MODULE=<m>] [PKG_SWITCH='VAR=V ...'] [CONTEND=..] [DYNAMIC=1] [OUT=<PROBE_DIR>/kernel_lane/fix]
#     ND_ENV=<ARTIFACT_DIR>/env.sh nd submit --name kfix --gpus 8 --exclusive --step step8 -- kernel_fix.sh
#
# Output:
#   KERNEL_FIX cand=<c> module=<m> bad=<k>/<N> verdict=<CLEAN|WRONG|UNDERPOWERED|NOT_APPLICABLE|ERROR> expected=<e>
#     (cand=patch.own / stock.own ... results=<r>: the patch judged on its own kernel's results only)
#   KERNEL_FIX_BEST cand=<c> clean=<c,..> stock=<m>:<k>/<N>
#   KERNEL_FIX_PACKAGE MODCHECK_PACKAGE_RESULT=<WRONG|CLEAN|ERROR> validate=<PASS|FAIL|-> tarball=<path> switch=<..>
#   KERNEL_FIX_RESULT=<CLEAN|NONE_CLEAN|NO_REPRO> best=<c|-> package=<WRONG|..> validate=<..> json=<OUT>/fix.json
set -u
# shellcheck disable=SC1091
source "${ND_REPO_HOST:?run through nd submit, or export ND_REPO_HOST}/scripts/env/lib.sh"
nd_job_init
: "${PROBE_DIR:?PROBE_DIR=<ART>/diff/<the probe job>}"
ART=${ND_ART_HOST:?no artifact dir: use the investigation env.sh as ND_ENV}
[ -d "$PROBE_DIR" ] || PROBE_DIR=$ART/$PROBE_DIR
[ -f "$PROBE_DIR/probe.txt" ] || [ -f "$PROBE_DIR/opprobe.txt" ] || nd_die "PROBE_DIR=$PROBE_DIR: no probe.txt / opprobe.txt"
DEEPEN=${DEEPEN:-$PROBE_DIR/kernel_lane/deepen.json}
OUT=${OUT:-$PROBE_DIR/kernel_lane/fix}
mkdir -p "$OUT" && chmod 777 "$OUT"
NG=$(nd_ngpus)
# the probe's module, its contention mode and dynamic flag (kernel_lane.py's reading of probe.txt)
# (the package: the capsule that fails most often -- the deep job's first module -- else the probe's module)
# (an op capsule -- opcheck_<op>_<i>, the op check's WRONG call outside every module -- is a capsule like a module's)
read -r P_CONTEND P_DYN P_MOD < <(python3 -c 'import json, os, sys; sys.path.insert(0, sys.argv[1])
import kernel_lane as k
p = k.read_probe(sys.argv[2]); c, d = k.replay_mode(p)
j = json.load(open(sys.argv[3])) if os.path.isfile(sys.argv[3]) else {}
print(c, int(d), (j.get("modules") or [p["first"] or "-"])[0])' "$ND_REPO_HOST/scripts" "$PROBE_DIR" "$DEEPEN")
CONTEND=${CONTEND:-$P_CONTEND}
PKG_MODULE=${PKG_MODULE:-$P_MOD}
case $PKG_MODULE in opcheck_*) PKG_CAPSULE=$PROBE_DIR/A/$PKG_MODULE.pt ;; *) PKG_CAPSULE=$PROBE_DIR/A/modcheck_$PKG_MODULE.pt ;; esac
PKG_AUTO=0
if [ -z "${PKG_SWITCH+x}" ]; then   # the first candidate that is plain variables (a file path does not ship)
  PKG_SWITCH=$(printf '%s' "${CANDS:-}" | tr ';' '\n' | grep -v '/' | grep '=' | head -1 | cut -d= -f2-); PKG_AUTO=1
fi
echo "[$(date)] kernel_fix host=$(hostname -s) job=${SLURM_JOB_ID:-local} probe=$PROBE_DIR out=$OUT contend=$CONTEND" \
  "dynamic=${DYNAMIC:-$P_DYN} package=${PKG:-1}:$PKG_MODULE switch='${PKG_SWITCH:-}'"
t0=$SECONDS
pkg_pid=""
if [ "${PKG:-1}" = 1 ] && [ "$PKG_MODULE" != - ]; then
  pc=$CONTEND; [ "$pc" = none ] || [ "$pc" = side-stream ] || [ "$pc" = process ] || pc=side-stream
  ( CAPSULE=$PKG_CAPSULE CONTEND=$pc SWITCH_ENV=${PKG_SWITCH:-} STEP=${PKG_STEP:-step6[G1]} \
      bash "$ND_REPO_HOST/scripts/jobs/modcheck_package.sh" > "$OUT/package.log" 2>&1 ) &
  pkg_pid=$!
  gl=$(seq -s, 1 $((NG - 1)))
else
  gl=$(seq -s, 0 $((NG - 1)))
fi
args=(fix --probe "$(rt_path "$PROBE_DIR")" --out "$(rt_path "$OUT")" --iters "${ITERS:-600}" --gpus "$gl")
[ -f "$DEEPEN" ] && args+=(--deepen "$(rt_path "$DEEPEN")")
[ -n "${CANDS:-}" ] && args+=(--cands "$CANDS")
[ -n "${CONTEND:-}" ] && args+=(--contend "$CONTEND")
[ "${DYNAMIC:-$P_DYN}" = 1 ] && args+=(--dynamic)
"$ND" run --gpus all --env PYTHONUNBUFFERED=1 -- \
  "python3 \$ND_REPO/scripts/kernel_lane.py $(printf '%q ' "${args[@]}")" > >(tee "$OUT/fix.log") 2>&1 &
c=$!
trap 'echo "[$(date)] TERM -- stopping"; kill -TERM $c $pkg_pid 2>/dev/null' TERM INT
nd_wait_pid $c; rc=$?
echo "KERNEL_FIX_CANDIDATES_TIME seconds=$((SECONDS - t0))"
pl="MODCHECK_PACKAGE_RESULT=- validate=- tarball=-"
if [ -n "$pkg_pid" ]; then
  nd_wait_pid "$pkg_pid"
  pl=$(grep -h '^MODCHECK_PACKAGE_RESULT=' "$OUT/package.log" | tail -1)
  [ -n "$pl" ] || pl="MODCHECK_PACKAGE_RESULT=ERROR validate=- tarball=- ($(tail -1 "$OUT/package.log"))"
  [ "${DYNAMIC:-$P_DYN}" = 1 ] && pl="$pl (the package replays the static compile: no --dynamic)"
fi
# the package was built in parallel with the candidates, on a guessed switch; if that switch did not fix it, build
# it again on the best CLEAN plain-variable candidate -- in this job (2026-12-17: a run resubmitted the whole fix job)
if [ -n "$pkg_pid" ] && [ "$PKG_AUTO" = 1 ] && ! grep -q 'validate=PASS' <<< "$pl"; then
  best=$(python3 - "$OUT/fix.log" "${CANDS:-}" <<'PYEOF'
import re, sys
env = dict(c.split("=", 1) for c in sys.argv[2].split(";") if "=" in c and "/" not in c)
clean = []
for l in open(sys.argv[1], errors="replace"):
    m = re.match(r"KERNEL_FIX cand=(\S+) .*bad=(\d+)/(\d+).*verdict=CLEAN", l)
    if m and m.group(1) in env:
        clean.append((int(m.group(2)), m.group(1)))
print(env[sorted(clean)[0][1]] if clean else "")
PYEOF
)
  if [ -n "$best" ] && [ "$best" != "$PKG_SWITCH" ]; then
    echo "KERNEL_FIX_PACKAGE_RETRY first switch '$PKG_SWITCH' did not validate: rebuilding with '$best'"
    PKG_SWITCH=$best
    ( CAPSULE=$PKG_CAPSULE CONTEND=$pc SWITCH_ENV=$PKG_SWITCH STEP=${PKG_STEP:-step6[G1]} \
        bash "$ND_REPO_HOST/scripts/jobs/modcheck_package.sh" > "$OUT/package.log" 2>&1 )
    pl=$(grep -h '^MODCHECK_PACKAGE_RESULT=' "$OUT/package.log" | tail -1)
    [ -n "$pl" ] || pl="MODCHECK_PACKAGE_RESULT=ERROR validate=- tarball=- ($(tail -1 "$OUT/package.log"))"
  fi
fi
sleep 1
echo "KERNEL_FIX_PACKAGE $pl switch=${PKG_SWITCH:--} log=$OUT/package.log"
res=$(python3 - "$OUT/fix.json" "$pl" "${PKG_SWITCH:-}" "$PKG_MODULE" "$OUT/package.log" <<'PYEOF'
import json, os, re, sys
f, pl, sw, mod, plog = sys.argv[1:6]
j = json.load(open(f)) if os.path.isfile(f) else {}
g = lambda k: (re.search(r"\b%s=(\S+)" % k, pl) or [None, None])[1]
j["package"] = {"line": pl, "result": g("MODCHECK_PACKAGE_RESULT"), "validate": g("validate"), "tarball": g("tarball"),
                "switch": sw, "module": mod}
tb = j["package"]["tarball"]
if tb and tb != "-" and os.path.isfile(tb):
    import hashlib
    h = hashlib.sha256()
    with open(tb, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    j["package"]["sha256"], j["package"]["size"] = h.hexdigest(), os.path.getsize(tb)
json.dump(j, open(f, "w"), indent=1)
v = "NO_REPRO" if not j.get("reproduces") else "CLEAN" if j.get("best") else "NONE_CLEAN"
print("KERNEL_FIX_RESULT=%s best=%s package=%s validate=%s json=%s" % (
    v, j.get("best") or "-", j["package"]["result"], j["package"]["validate"], f))
PYEOF
)
echo "$res"
echo "KERNEL_FIX_TIME seconds=$((SECONDS - t0)) rc=$rc"
LEDGER=${LEDGER:-$ART/ledger.md}
[ -f "$LEDGER" ] && [ -n "$res" ] && python3 "$ND_REPO_HOST/scripts/ledger.py" "$LEDGER" note "${STEP:-step8[G1]}" "$res" >/dev/null
exit $rc
