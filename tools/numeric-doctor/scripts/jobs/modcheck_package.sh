#!/bin/bash
#SBATCH --job-name=nd-modcheck-package
#SBATCH --nodes=1
#SBATCH --time=00:30:00
# Package a module-check reproducer (step4-lockstep.md) as a tarball a vendor runs without the model, and verify it
# the way the capture-to-reproducer job verifies its capsule packages: extracted, its own run.sh in an empty
# environment, on this node.
#
#   CAPSULE=<ART>/diff/<job>/A/modcheck_<module>.pt  [SWITCH_ENV='VAR=value ...']  [NAME=repro-mod-<module>]
#   [CONTEND=none|side-stream|process] [ITERS=10, 200 with CONTEND]
#     ND_ENV=<ARTIFACT_DIR>/env.sh scripts/nd submit --name modpkg --gpus 1 --step 'step6[G1]' -- modcheck_package.sh
#
# CONTEND: a fault that fires only beside other GPU work (a race: the training script's loader on its own stream, a
# co-tenant job) is CLEAN in a solo replay however many iterations run; with CONTEND the package's run.sh replays
# beside that load (modcheck_replay.py --contend) and judges every iteration: WRONG bad=<k>/<N> with k > 0, and
# validate.sh needs the switched run CLEAN bad=0/<N> beside the same load.
#
# The package: capsule/<the .pt>, scripts/modcheck_replay.py, the runtime layer (scripts/nd + env, the profile's
# image and runtime knobs baked in: package_lib.sh), run.sh (replays the module's call ITERS times and compares it
# with the float64 results in the capsule), README.md; with SWITCH_ENV also validate.sh -- run.sh as is (must be
# WRONG) and with SWITCH_ENV added to the environment (the configuration the seeds wave's switch names: must be
# CLEAN). The module's class must import in the image (the model's own image): a class defined in the training
# script (`__main__`) is shipped as model_src/<file>.py when the capsule names its file.
# An OP CAPSULE (CAPSULE=<..>/A/opcheck_<op>_<i>.pt: one GEMM-family call outside every module, the op check's) is
# packaged the same way as repro-op-<op>_<i>, with scripts/op_replay.py and nd_opcheck.py (its judge: the output's
# rows recomputed in float64) beside modcheck_replay.py.
# Ledger: `TARBALL <sha256> <path> size=<n>` (step 6's line), last line
#   MODCHECK_PACKAGE_RESULT=<WRONG|CLEAN|ERROR> validate=<PASS|FAIL|-> tarball=<path>
set -u
# shellcheck disable=SC1091
source "${ND_REPO_HOST:?run through nd submit, or export ND_REPO_HOST}/scripts/env/lib.sh"
nd_job_init
source "$ND_LIB_DIR/package_lib.sh"
ART=${ND_ART_HOST:?no artifact dir: use the investigation env.sh as ND_ENV}
LEDGER=${LEDGER:-$ART/ledger.md}
LG() { [ -f "$LEDGER" ] && python3 "$(nd_tool ledger.py)" "$LEDGER" "$@" >/dev/null; return 0; }
STEP=${STEP:-step6[G1]}
CONTEND=${CONTEND:-none}
case $CONTEND in none|side-stream|process) ;; *) nd_die "CONTEND=$CONTEND: none, side-stream or process" ;; esac
# a race hit 5-13% of contended replays (2026-12-17): 200 iterations miss it with p < 1e-4
if [ "$CONTEND" = none ]; then ITERS=${ITERS:-10}; else ITERS=${ITERS:-200}; fi
case $CONTEND in
  side-stream) cdesc="a thread of the replay loops an elementwise kernel on its own stream, as a data loader does" ;;
  process) cdesc="a second process on the same GPU loops an elementwise kernel, as a co-tenant job does" ;;
  *) cdesc="" ;;
esac
: "${CAPSULE:?CAPSULE=<modcheck_<module>.pt>}"
[ -f "$CAPSULE" ] || CAPSULE=$ART/$CAPSULE
[ -s "$CAPSULE" ] || nd_die "CAPSULE=$CAPSULE: no such file"
cap=$(basename -- "$CAPSULE"); mod=${cap#modcheck_}; mod=${mod%.pt}
OPCAP=0; case $cap in opcheck_*) OPCAP=1; mod=${mod#opcheck_} ;; esac
if [ "$OPCAP" = 1 ]; then NAME=${NAME:-repro-op-$mod}; else NAME=${NAME:-repro-mod-$mod}; fi
P=$ART/$NAME; V=$ART/verify/$NAME.$ND_JOB_TAG; host=$(hostname -s)
rm -rf "$P" && mkdir -p "$P/capsule" "$P/scripts" || nd_die "cannot create $P"
cp -- "$CAPSULE" "$P/capsule/" && cp -- "$ND_REPO_HOST/scripts/modcheck_replay.py" "$P/scripts/"
# the run's command line: the replay reruns the script's setup under it, not under parse_args()' defaults
[ -f "$CAPSULE.argv" ] && { cp -- "$CAPSULE.argv" "$P/capsule/" || nd_die "cannot copy $CAPSULE.argv"; }
[ "$OPCAP" = 1 ] && { cp -- "$ND_REPO_HOST/scripts/op_replay.py" "$ND_REPO_HOST/scripts/diff_tap/nd_opcheck.py" "$P/scripts/" \
  || nd_die "cannot copy the op replay"; }
ship_runtime "$P" || nd_die "ship_runtime failed"
# a module class the image cannot import (defined in the training script): its source file, when the capsule names it
# (read by modcheck_replay.py --module-src: a plain torch.load fails on exactly such a class -- the class is not
# importable, so the capsule did not load and model_src/ was never shipped)
src=-
[ "$OPCAP" = 1 ] || src=$("$ND" run --gpus 0 -- "python3 \$ND_REPO/scripts/modcheck_replay.py --module-src \$ND_ART/${CAPSULE#"$ART"/}" 2>/dev/null | sed -n 's/^MODSRC //p' | tail -1)
msrc=${src%% *}
if [ -n "$msrc" ] && [ "$msrc" != - ] && [ -f "$msrc" ]; then
  mkdir -p "$P/model_src" && cp -- "$msrc" "$P/model_src/"
fi
bake_runtime
if [ "$OPCAP" = 1 ]; then
  hdr="# Reproduce the wrong library call without the model: replay one call of the op \`$mod\` from capsule/ (its
# inputs in the run's layout) ITERS times, and compare its output's rows with a float64 recompute."
else
  hdr="# Reproduce the wrong module call without the model: replay one call of \`$mod\` from capsule/ -- forward under
# the run's autocast, backward with the gradient it received -- ITERS times, and compare every result with the
# float64 recompute stored in the capsule."
fi
cat >"$P/run.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=modcheck-repro
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --time=00:30:00
$hdr
#
#   bash run.sh          # on a GPU node
#   sbatch [<site args: account, partition, GPU request>] run.sh    # Slurm, from this directory
#   RUNTIME=apptainer|docker|podman|native  IMAGE=...  GPU=0  ITERS=$ITERS  CONTEND=$CONTEND  EXTRA_ENV='VAR=value ...'
# this site: ${site_cmd:-bash run.sh}
# CONTEND=$CONTEND${cdesc:+: $cdesc -- the fault needs other GPU work beside it; CONTEND=none replays alone}
#
# Result: the last line, MODCHECK_REPLAY_RESULT=<WRONG|CLEAN|ERROR> bad=<k>/<N> worst=<rel> result=<r> ... See README.md.
set -uo pipefail
if [ -n "\${SLURM_JOB_ID:-}" ]; then HERE=\$SLURM_SUBMIT_DIR; else HERE=\$(dirname -- "\$0"); fi
HERE=\$(cd -- "\$HERE" && pwd -P) || exit 2
[ -f "\$HERE/scripts/modcheck_replay.py" ] || { echo "run.sh must run from (or be submitted from) its own directory"; exit 2; }
$(runtime_lines)
exec "\$HERE/scripts/nd" run --gpus "\${GPU:-0}" -- "PYTHONPATH=\\\$ND_REPO/model_src:\\\${PYTHONPATH:-} python3 \\\$ND_REPO/scripts/modcheck_replay.py \\\$ND_REPO/capsule/$cap --iters \${ITERS:-$ITERS} --contend \${CONTEND:-$CONTEND}"
EOF
chmod +x "$P/run.sh"
if [ -n "${SWITCH_ENV:-}" ]; then
  cat >"$P/validate.sh" <<EOF
#!/bin/bash
# The verdict: run.sh in the run's configuration must be WRONG (bad > 0 of its ITERS iterations), and with
# \`$SWITCH_ENV\` (the configuration the investigation's switch names) CLEAN (bad = 0 of as many)${cdesc:+ -- both beside
# the same GPU load, CONTEND=$CONTEND}. A switch the replay cannot apply (an optimizer switch: one module call has
# no optimizer) fails: its CLEAN would prove nothing.
# Last line: VALIDATE_RESULT=<PASS|FAIL> stock=<..> bad=<k>/<N> switched=<..> bad=<k>/<N>
set -uo pipefail
HERE=\$(cd -- "\$(dirname -- "\$0")" && pwd -P) || exit 2
ao=\$(bash "\$HERE/run.sh" 2>&1)
a=\$(printf '%s\n' "\$ao" | sed -n 's/^MODCHECK_REPLAY_RESULT=//p' | tail -1)
base=\$(sed -n "s/^export EXTRA_ENV=\\\${EXTRA_ENV-'\\(.*\\)'}.*/\\1/p" "\$HERE/run.sh")
bo=\$(EXTRA_ENV="\${EXTRA_ENV:-\$base} $SWITCH_ENV" bash "\$HERE/run.sh" 2>&1)
b=\$(printf '%s\n' "\$bo" | sed -n 's/^MODCHECK_REPLAY_RESULT=//p' | tail -1)
echo "stock:    \${a:-no result}"; echo "switched: \${b:-no result}"
case "\$a|\$b" in WRONG*"|"CLEAN*) v=PASS ;; *) v=FAIL ;; esac
na=\$(printf '%s\n' "\$bo" | sed -n 's/^MODCHECK_REPLAY_SWITCH=NOT_APPLICABLE \([^ ]*\).*/\1/p' | paste -sd, -)
[ -n "\$na" ] && { v=FAIL; echo "the switch does not apply to a module replay: \$na"; }
ka=\$(grep -o 'bad=[0-9]*/[0-9]*' <<<"\$a" | head -1); kb=\$(grep -o 'bad=[0-9]*/[0-9]*' <<<"\$b" | head -1)
echo "VALIDATE_RESULT=\$v stock=\${a%% *} \${ka:-bad=?} switched=\${b%% *} \${kb:-bad=?}\${na:+ switch_not_applicable=\$na}"
EOF
  chmod +x "$P/validate.sh"
fi

# verify: the extracted tarball's own run.sh (and validate.sh) in an empty environment, as a vendor runs it
tb=$ART/$NAME.tar.gz
# a module capsule is GBs of float data: level 1 compresses it about as well as the default, several times faster
# (pigz: on all cores) -- still a plain .tar.gz for the vendor (2026-12-16: 1.5 GB, two default-level packs)
if command -v pigz >/dev/null; then GZ="pigz -1"; else GZ="gzip -1"; fi
t0=$SECONDS
tar -I "$GZ" -cf "$tb" -C "$ART" "$NAME" || nd_die "tar failed"
rm -rf "$V" && mkdir -p "$V" && tar -xzf "$tb" -C "$V" || nd_die "extract failed"
X=$V/$NAME
vr() { env -i HOME="$HOME" USER="${USER:-$(id -un)}" LOGNAME="${LOGNAME:-$(id -un)}" PATH="$PATH" \
         LANG="${LANG:-C.UTF-8}" bash -c 'cd -- "$1" && exec bash "./$2"' _ "$X" "$1" >"$V/$1.$host.out" 2>&1; }
vr run.sh
res=$(sed -n 's/^MODCHECK_REPLAY_RESULT=//p' "$V/run.sh.$host.out" | tail -1)
val=-
if [ -n "${SWITCH_ENV:-}" ]; then
  vr validate.sh
  val=$(sed -n 's/^VALIDATE_RESULT=\([A-Z]*\).*/\1/p' "$V/validate.sh.$host.out" | tail -1); val=${val:-FAIL}
fi
v=${res%% *}; [ -n "$v" ] || v=ERROR
if [ "$OPCAP" = 1 ]; then
cat >"$P/README.md" <<EOF
# Op reproducer: \`$mod\`

One call of a GEMM-family op (\`$mod\`) that computed wrong in the model run outside every module, captured by
debug-numeric's op check: its inputs with their shapes, strides and storage offsets (the out= tensor's layout too),
the run's matmul precision settings. \`run.sh\` replays the call and recomputes the output's rows in float64 (a
sample of rows for a huge output, the start of the wrong region refined to the exact row): an iteration is bad when
rel = ||replay - reference|| / ||reference|| is above the dtype's floor (bf16 0.02, fp16 0.005, fp32 1e-4) or more
than 1e-4 of the elements are off; an out= tensor is filled with NaN before each call, so elements the kernel never
writes count as wrong. WRONG = at least one bad iteration of ITERS ($ITERS). The \`OP_REPLAY worst\` line says where
the wrong region starts (row, column, byte offset from the output's first element; near=2^k: a power-of-two bound).

    bash run.sh             # last line MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> bad=<k>/<N> worst=<rel> result=out ...
$( [ -n "${SWITCH_ENV:-}" ] && printf '    bash validate.sh        # WRONG as is, CLEAN with %s: VALIDATE_RESULT=PASS\n' "$SWITCH_ENV")

Verified from the extracted tarball on $host ($(date +%F)): run.sh -> ${res:-no result}${SWITCH_ENV:+; validate.sh -> $val}.
Image: ${IMAGE:-${SIF:-as in the profile}}.
EOF
else
cat >"$P/README.md" <<EOF
# Module reproducer: \`$mod\`

One call of the module \`$mod\`, captured in lockstep from the model run (debug-numeric step4-lockstep.md):
its inputs, the gradient its output received, the run's autocast state (torch's, and TransformerEngine's fp8 /
fp4 recipe), and the same call recomputed in float64 (float32 for a module that refuses float64).
\`run.sh\` replays the call -- forward and backward -- and compares each result (out, grad_in<i>, grad.<param>) with
the stored high-precision one: \`rel\` = ||replay - reference|| / ||reference||, judged in every iteration: an
iteration is bad when a result is off by more than the floor (bf16 autocast 0.02, else 0.005), or by more than 3x the
same result's best iteration (a race's small hit). WRONG = at least one bad iteration of ITERS ($ITERS).
$( [ -n "$cdesc" ] && printf '\nThe fault fires only while other GPU work runs: run.sh replays beside a GPU load, CONTEND=%s (%s).\n`CONTEND=none bash run.sh` replays alone: CLEAN there is expected.\n' "$CONTEND" "$cdesc")

    bash run.sh             # last line MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> bad=<k>/<N> worst=<rel> result=<r> ...
$( [ -n "${SWITCH_ENV:-}" ] && printf '    bash validate.sh        # WRONG as is, CLEAN with %s: VALIDATE_RESULT=PASS\n' "$SWITCH_ENV")

Verified from the extracted tarball on $host ($(date +%F)): run.sh -> ${res:-no result}${SWITCH_ENV:+; validate.sh -> $val}.
Image: ${IMAGE:-${SIF:-as in the profile}}. The module class must import in that image$( [ -d "$P/model_src" ] && printf ' (model_src/ holds its source file; run.sh puts it on PYTHONPATH)').
EOF
fi
# an empty README is a broken package, not a pass (2026-12-16: a heredoc expansion error left it empty, PASS)
[ -s "$P/README.md" ] || { echo "MODCHECK_PACKAGE_RESULT=ERROR validate=$val tarball=- (README.md empty: the heredoc failed)"; exit 1; }
# the README is part of the package: pack again (the verified files are unchanged)
tar -I "$GZ" -cf "$tb" -C "$ART" "$NAME" || nd_die "tar failed"
sha=$(sha256sum "$tb" | cut -d' ' -f1); size=$(stat -c %s "$tb")
LG note "$STEP" "TARBALL $sha $tb size=$size module=$mod contend=$CONTEND replay=${res:-none} validate=$val (verified extracted on $host)"
echo "MODCHECK_PACKAGE_TIME seconds=$((SECONDS - t0)) size=$size (pack, verify, pack)"
echo "MODCHECK_PACKAGE_RESULT=$v validate=$val tarball=$tb"
