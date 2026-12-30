#!/bin/bash
#SBATCH --job-name=nd-diff-wave
#SBATCH --nodes=1
#SBATCH --time=01:00:00
# debug-numeric differential mode (`step2-diff.md`): the same model command under the user's configuration (A),
# A again (A2: the noise floor), the conservative reference (REF) and A with one switch flipped per switch
# (flip_<s>: the bisection), side by side on one node -- then scripts/output_diff.py compares what each run
# returned (scripts/diff_tap records it, no model edit).
#
#   CMD='<the model, once, as nd run takes it: e.g. python3 $ND_REPO/examples/.../serve.py --seed 0>' \
#   [FRAMEWORK=auto|vllm|sglang|torch] [ONLY=a,b] [DROP=a,b] [EXTRA=fp32] [SETS='VAR=VALUE ...'] \
#   [GPUS_PER_RUN=1] [ARMS='A A2 REF ...'] [DTYPE=bfloat16] [TAP=gen,step|fwd] [FUNC=[module:]name] \
#   [SEEDS=3 [PAIRED=1] [CURVES=tap|log] [LOGRE='loss=<regex>']] [REF_ARGS='--precision bf16' [REF_PLAIN=1]] [REF_SETS='VAR=VALUE'] \
#   [ARGS_ARMS='<name>=<args>;...'] [CMD_ARMS='<name>=<command>;...'] [ENV_ARMS='<name>=<VAR=V ...>;...'] \
#   [ARM_TIMEOUT=<s, 1800: one run's limit -- a hung arm is stopped, the wave goes on>] \
#     ND_ENV=<ARTIFACT_DIR>/env.sh scripts/nd submit --name diff --gpus 8 --exclusive -- diff_wave.sh
#
# The inputs must be the same in every run (fixed seed, fixed data order): output_diff says INPUTS_DIFFER
# otherwise. Arms run GPUS_PER_RUN GPUs each, as many at once as the node holds; the rest queue.
# Writes <ART>/diff/<job>/: <arm>/outputs.jsonl, <arm>.log, diff.json, diff.txt. Last line:
#   DIFF_WAVE_RESULT=<AGREE|DIVERGE|NONDETERMINISTIC|INPUTS_DIFFER|NO_OUTPUTS> switch=<s|-> dir=<dir>
#
# Convergence (SEEDS=<k>, step2-converge.md): every arm runs k times, `<arm>.s<i>` with ND_SEED=<i> in its environment
# (CMD passes it to the model's seed: `--seed $ND_SEED`, or $ND_SEED1 = ND_SEED + 1 for a trainer that rejects 0 --
# Megatron; expanded in the runtime like $ND_REPO); no A2 (the seeds are
# the noise). scripts/curve_compare.py then compares A's runs with REF's (Welch; PAIRED=1: seed i of A vs seed i of
# REF), each flip_<s> against REF, from the tap's outputs.jsonl -- or from each run's log (CURVES=log; LOGRE = one
# NAME=REGEX per line, groups (step, value); unset: the built-in torchtitan / Megatron / HF patterns). Last line
#   CONVERGE_WAVE_RESULT=<DIVERGE|SAME|NOISE_TOO_HIGH|NONFINITE|NEED_SEEDS|NO_OVERLAP|NO_OUTPUTS> switch=<s|-> dir=<dir>
#     [same_seed=A:<identical|differs@t>,REF:<..>]
# Same-seed repeat (DETCHECK=1, the default with SEEDS): A and REF run seed 0 once more (`<arm>.d0`); two runs of
# one seed are bit-identical in a deterministic configuration -- A's differing while REF's do not is
# `CONVERGE_NONDETERMINISTIC`: a race / contention / atomics suspect (step2-converge.md). DETCHECK=0: off.
# REF from another wave (REF_FROM=<that wave's dir>, an image reference): REF's runs are read from there -- a wave
# in the good image with ARMS=REF REF_PLAIN=1 (it ends CONVERGE_WAVE_RESULT=RECORDED), then this one in A's image.
#
# Telemetry (TELEMETRY=<every N optimizer steps>, step2-converge.md *Locate*): every arm records per-tensor telemetry
# (scripts/diff_tap/nd_train_tap.py); run it with ARMS='A A2 REF' and ONE seed (the same batches in every arm), a
# short horizon. scripts/telemetry_compare.py names the first tensor and phase that leave REF: a
# `TELEMETRY_RESULT=FIRST|GLOBAL|NONE_ABOVE ...` line before the last line.
#
# Module probe (PROBE=<regex on module names>, step2-converge.md / converge-quick.md *Decisive tests*): A alone runs
# CMD (a short horizon: PROBE_FROM + a few steps) with the module capture on the matching modules at step PROBE_FROM
# (default 2; PROBE_MAX modules, 6), then every captured call is replayed against float64 -- alone and under each
# PROBE_CONTEND mode (default "none side-stream"), PROBE_ITERS iterations (100), and once per PROBE_ENV variant
# ('<name>=<VAR=V ...>;...': REF's environment, a workaround) -- one table, no REF run, no lockstep:
#   MODULE_PROBE module=<m> variant=<stock|name> contend=<c> MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> bad=<k>/<N> ...
#   MODULE_PROBE_RESULT=WRONG module=<m> gated=<no|contention|dynamic|dynamic+contention> [fixed_by=<variant,..>]
#     | CLEAN modules=<n> | NO_CAPSULES   (variant `dynamic`: A's replay compiled with dynamic shapes, PROBE_DYNAMIC=1;
#     the fix variants run with --dynamic too -- a no-op for a module that compiles nothing)
#
# PROBE_OPS=<regex on aten op names, e.g. 'aten\.(mm|addmm|bmm)'> adds the op check (scripts/diff_tap/nd_opcheck.py):
# GEMM-family calls OUTSIDE any module (a loss, a custom autograd.Function) recomputed in float64 in the run --
#   OP_PROBE op=<..> shapes=<..> rel=<..> frac_off=<..> rows_off=<k>/<rows> <WRONG|ok>;  OP_PROBE_RESULT=WRONG|CLEAN
#
# Several ranks per arm (GPUS_PER_RUN=8, CMD = torchrun ...): every rank writes its own telemetry; the comparison runs per
# rank (TELEMETRY_RESULT[rank k]), plus each arm's data sharing / replica agreement (telemetry_compare.py --replicas);
# COLLCHECK=1 checks every collective in the window from the ranks' records (collcheck_compare.py: COLLCHECK_RESULT).
#
# Lockstep (LOCKSTEP=1 [LOCKSTEP_FROM=1 LOCKSTEP_STEPS=3] [MODCHECK=<regex> MODCHECK_MAX=2] [OPTCHECK=1], with TELEMETRY and
# ARMS='A A2 REF', step4-lockstep.md): REF saves the state each window step starts from, A and A2 load it --
# telemetry judged on the window only; MODCHECK: the matching modules' calls recomputed in float64
# (scripts/diff_tap/nd_lockstep.py), A vs REF by scripts/modcheck_compare.py (`MODCHECK_RESULT=` line), each
# arm's <arm>/modcheck_<module>.pt the reproducer (scripts/modcheck_replay.py). The state files are removed at the
# end (LOCKSTEP_KEEP=1 keeps them).
#
# Localisation (MODULES=<request / step indices>): only A and REF run (ARMS to change), each with per-module
# recording for those requests (ND_DIFF_MODULES) and LOCATE_ENV added to both (e.g. ND_VLLM_COMPILE=0
# ND_VLLM_CUDAGRAPH_MODE=NONE: module forwards must run in Python); last line
#   DIFF_LOCATE_RESULT=<FOUND module=<m>|NO_JUMP|NONE_ABOVE|NO_OVERLAP> dir=<dir>
set -u
# shellcheck disable=SC1091
source "${ND_REPO_HOST:?run through nd submit, or export ND_REPO_HOST}/scripts/env/lib.sh"
nd_job_init
: "${CMD:?CMD=<the model command, once>}"
GPR=${GPUS_PER_RUN:-1}
OUT=${OUT:-${ND_ART_HOST:-$PWD}/diff/${SLURM_JOB_ID:-$$}}
mkdir -p "$OUT" && chmod 777 "$OUT"
[ "${LOCKSTEP:-0}" = 1 ] && { mkdir -p "$OUT/lockstep" && chmod 777 "$OUT/lockstep"; }
PY=$(command -v python3 || command -v python) || nd_die "no python3 on this host (output_diff.py needs one, no torch)"
FW=${FRAMEWORK:-auto}
if [ "$FW" = auto ]; then
  FW=$("$PY" "$ND_REPO_HOST/scripts/configs.py" detect --root "$ND_REPO_HOST" $CMD | sed -n 's/^FRAMEWORK=//p')
fi
case $FW in vllm|sglang|torch) ;; *) nd_die "framework '$FW': set FRAMEWORK=vllm|sglang|torch" ;; esac
setargs=(); for s in ${SETS:-}; do setargs+=(--set "$s"); done
mapfile -t ARMLINES < <("$PY" "$ND_REPO_HOST/scripts/configs.py" arms --framework "$FW" --only "${ONLY:-}" \
                          --drop "${DROP:-}" --extra "${EXTRA:-}" "${setargs[@]+"${setargs[@]}"}")
if [ -n "${MODULES:-}" ]; then ARMS=${ARMS:-"A REF"}; fi
if [ -n "${ARMS:-}" ]; then
  keep=(); for l in "${ARMLINES[@]}"; do for a in $ARMS; do [ "${l%%|*}" = "$a" ] && keep+=("$l"); done; done
  ARMLINES=("${keep[@]}")
fi
# script-argument bisection arms (ARGS_ARMS='<name>=<args>;<name2>=<args2>'): flip_<name> = A's command + <args>,
# judged like a switch's arm (curve_compare names the one that closes the gap) -- options of the trainer itself
# (a --use-* / --no-* flag of the trainer), which no environment switch reaches
declare -A ARGARM=() CMDARM=()
if [ -n "${ARGS_ARMS:-}" ]; then
  IFS=';' read -r -a _aa <<< "$ARGS_ARMS"
  for x in "${_aa[@]}"; do
    [ -n "$x" ] || continue
    ARGARM[flip_${x%%=*}]=${x#*=}; ARMLINES+=("flip_${x%%=*}|")
  done
fi
# source-suspect arms (CMD_ARMS='<name>=<command>;...'): flip_<name> runs <command> instead of A's -- a patched copy
# of the trainer with one suspect line disabled (step1-converge.md *Read the run's own code*), judged the same way
if [ -n "${CMD_ARMS:-}" ]; then
  IFS=';' read -r -a _ca <<< "$CMD_ARMS"
  for x in "${_ca[@]}"; do
    [ -n "$x" ] || continue
    CMDARM[flip_${x%%=*}]=${x#*=}; ARMLINES+=("flip_${x%%=*}|")
  done
fi
# environment arms (ENV_ARMS='<name>=<VAR=VALUE ...>;...'): flip_<name> = A with those variables set -- step 8's fix
# candidates (a library variable, a workaround) side by side in ONE wave instead of one wave each (2026-12-17: four
# sequential fix waves, 37 min)
if [ -n "${ENV_ARMS:-}" ]; then
  IFS=';' read -r -a _ea <<< "$ENV_ARMS"
  for x in "${_ea[@]}"; do
    [ -n "$x" ] || continue
    ARMLINES+=("flip_${x%%=*}|${x#*=}")
  done
fi
# a reference that is a script argument (step1-converge.md `config:`, e.g. --precision bf16): REF_ARGS is appended to
# REF's command; REF_PLAIN=1 drops the catalogue's switches from REF (REF = A + REF_ARGS, nothing else)
if [ "${REF_PLAIN:-0}" = 1 ]; then
  for i in "${!ARMLINES[@]}"; do [ "${ARMLINES[$i]%%|*}" = REF ] && ARMLINES[$i]="REF|"; done
fi
# a reference that is an environment value (`config: VAR=VALUE`): REF = A + these variables, none of the catalogue's
# switches. SETS adds a switch to the catalogue, so REF also changed SDPA, TF32 and compile (2026-12-23, two runs)
if [ -n "${REF_SETS:-}" ]; then
  for i in "${!ARMLINES[@]}"; do [ "${ARMLINES[$i]%%|*}" = REF ] && ARMLINES[$i]="REF|$REF_SETS"; done
fi
# a switch an arm sets must not be pinned in CMD: a command-line `VAR=value cmd` wins over the arm's environment,
# and every arm would run the user's value (2026-12-16: NVTE_USE_CAST_TRANSPOSE_TRITON=1 in CMD -> REF and the flip
# arm ran the Triton path too, a meaningless NOISE_TOO_HIGH). Put the user's setting in the profile (EXTRA_ENV).
for l in "${ARMLINES[@]}"; do
  for w in ${l#*|}; do
    v=${w%%=*}
    if [[ " $CMD" =~ [[:space:]\;\&\|]$v= ]]; then
      echo "DIFF_WAVE_RESULT=CMD_PINS_SWITCH switch=- dir=$OUT  ($v is set in CMD, so no arm can change it: move it to"\
        "the profile -- nd profile ... EXTRA_ENV=\"$v=...\" -- or the run script's environment)"
      exit 0
    fi
  done
done
if [ "${SEEDS:-0}" -ge 2 ] 2>/dev/null; then
  case $CMD in *ND_SEED*) ;; *) echo "WARNING: CMD does not use \$ND_SEED: the seed runs differ only by nondeterminism (no data-order noise)";; esac
  seeded=()
  for l in "${ARMLINES[@]}"; do
    [ "${l%%|*}" = A2 ] && continue
    for i in $(seq 0 $((SEEDS - 1))); do seeded+=("${l%%|*}.s$i|${l#*|} ND_SEED=$i ND_SEED1=$((i + 1))"); done
    case ${l%%|*} in A|REF) [ "${DETCHECK:-1}" = 1 ] && seeded+=("${l%%|*}.d0|${l#*|} ND_SEED=0 ND_SEED1=1") ;; esac
  done
  ARMLINES=("${seeded[@]}")
fi
# lockstep: REF writes the states the others load -- it runs first (several-GPU arms run one after the other)
if [ "${LOCKSTEP:-0}" = 1 ]; then
  ref=(); rest=()
  for l in "${ARMLINES[@]}"; do case ${l%%|*} in REF|REF.s*|REF.d*) ref+=("$l") ;; *) rest+=("$l") ;; esac; done
  ARMLINES=("${ref[@]}" "${rest[@]}")
fi
[ -n "${PROBE:-}" ] && ARMLINES=("A|")       # the module probe runs A alone
NG=$(nd_ngpus); SLOTS=$((NG / GPR)); [ "$SLOTS" -ge 1 ] || nd_die "GPUS_PER_RUN=$GPR > $NG GPUs on this node"
echo "diff wave: framework=$FW arms=${#ARMLINES[@]} gpus_per_run=$GPR slots=$SLOTS out=$OUT${MODULES:+ modules=$MODULES}"
for l in "${ARMLINES[@]}"; do echo "  arm ${l%%|*}: ${l#*|}"; done
TAP_PP=$(rt_path "$ND_REPO_HOST/scripts/diff_tap"):$(rt_path "$ND_REPO_HOST/scripts")

run_arm() { # run_arm <line> <gpu list>
  local line=$1 gl=$2 arm=${1%%|*} envw=${1#*|} ao w; ao=$OUT/$arm; mkdir -p "$ao" && chmod 777 "$ao"
  local envs=(--env "ND_DIFF_OUT=$(rt_path "$ao")" --env "PYTHONPATH=$TAP_PP" --env PYTHONUNBUFFERED=1)
  [ -n "${TAP:-}" ] && envs+=(--env "ND_DIFF_TAP=$TAP")
  [ -n "${FUNC:-}" ] && envs+=(--env "ND_DIFF_FUNC=$FUNC")
  [ -n "${TELEMETRY:-}" ] && envs+=(--env "ND_DIFF_TELEMETRY=$TELEMETRY")
  [ "${COLLCHECK:-0}" = 1 ] && envs+=(--env ND_DIFF_COLLCHECK=1 --env "ND_DIFF_LOCKSTEP_FROM=${LOCKSTEP_FROM:-1}" \
                                     --env "ND_DIFF_LOCKSTEP_STEPS=${LOCKSTEP_STEPS:-3}")
  # the collective check's window counts the steps the telemetry tap counts: without TELEMETRY (or PROBE) it rides
  # on the tap as PROBE does -- a huge interval, no activations
  [ "${COLLCHECK:-0}" = 1 ] && [ -z "${TELEMETRY:-}" ] && [ -z "${PROBE:-}" ] && \
    envs+=(--env "ND_DIFF_TELEMETRY=1000000000" --env ND_DIFF_TELEMETRY_ACT=0)
  if [ "${LOCKSTEP:-0}" = 1 ]; then   # REF writes each window step's starting state, the other arms load it
    envs+=(--env "ND_DIFF_LOCKSTEP=$([ "$arm" = REF ] && echo save || echo load)"
           --env "ND_DIFF_LOCKSTEP_DIR=$(rt_path "$OUT/lockstep")"
           --env "ND_DIFF_LOCKSTEP_FROM=${LOCKSTEP_FROM:-1}" --env "ND_DIFF_LOCKSTEP_STEPS=${LOCKSTEP_STEPS:-3}")
    [ -n "${MODCHECK:-}" ] && envs+=(--env "ND_DIFF_MODCHECK=$MODCHECK" --env "ND_DIFF_MODCHECK_MAX=${MODCHECK_MAX:-2}")
    [ "${OPTCHECK:-0}" = 1 ] && envs+=(--env ND_DIFF_OPTCHECK=1)
  fi
  if [ -n "${PROBE:-}" ]; then   # module discovery rides on the telemetry tap: a huge interval, no activations
    envs+=(--env "ND_DIFF_TELEMETRY=1000000000" --env ND_DIFF_TELEMETRY_ACT=0 --env "ND_DIFF_MODCHECK=$PROBE"
           --env "ND_DIFF_MODCHECK_MAX=${PROBE_MAX:-6}" --env "ND_DIFF_LOCKSTEP_FROM=${PROBE_FROM:-2}"
           --env ND_DIFF_LOCKSTEP_STEPS=1)
    [ -n "${PROBE_OPS:-}" ] && envs+=(--env "ND_DIFF_OPCHECK=$PROBE_OPS")
    for v in ND_DIFF_OPCHECK_CAPSULES ND_DIFF_OPCHECK_CAPSULE_MAX ND_DIFF_OPCHECK_MAX ND_DIFF_OPCHECK_SAMPLE; do
      [ -n "${!v:-}" ] && envs+=(--env "$v=${!v}")
    done
  fi
  if [ -n "${MODULES:-}" ]; then
    envs+=(--env "ND_DIFF_MODULES=$MODULES")
    for w in ${LOCATE_ENV:-}; do envs+=(--env "$w"); done
  fi
  # shellcheck disable=SC2086
  for w in $envw; do envs+=(--env "$(eval "printf '%s' $w")"); done
  local cmd=$CMD
  # REF.d0 (the same-seed repeat) is REF too (2026-12-17: it ran A's command, and REF "differed" from itself)
  case $arm in REF|REF.s*|REF.d*) [ -n "${REF_ARGS:-}" ] && cmd="$CMD $REF_ARGS" ;; esac
  local base=${arm%.s*}
  [ -n "${ARGARM[$base]:-}" ] && cmd="$CMD ${ARGARM[$base]}"
  [ -n "${CMDARM[$base]:-}" ] && cmd="${CMDARM[$base]}"
  # an arm that hangs (a candidate whose loader thread died and whose loop waits forever, 2026-12-17) is stopped after
  # ARM_TIMEOUT seconds (nd run stops its command on TERM, with KILL when it hangs on the GPU) and its partial curve set
  # aside: the wave goes on
  timeout -s TERM "${ARM_TIMEOUT:-1800}" "$ND" run --gpus "$gl" --name "nd-diff-${SLURM_JOB_ID:-$$}-$arm" "${envs[@]}" -- \
    "echo DIFF_ARM $arm env=[$envw]${REF_ARGS:+ ref_args=[$REF_ARGS]}; $cmd" > "$OUT/$arm.log" 2>&1
  local rc=$? n
  rm -f "$ao.timeout"
  if [ "$rc" = 124 ]; then
    [ -f "$ao/outputs.jsonl" ] && mv "$ao/outputs.jsonl" "$ao/outputs.timeout.jsonl"
    : > "$ao.timeout"   # CURVES=log reads $arm.log: the marker keeps its partial curve out of the wave too
    echo "DIFF_ARM_TIMEOUT $arm after ${ARM_TIMEOUT:-1800}s: stopped, its curve set aside (read $OUT/$arm.log: a hang?)"
  fi
  n=$(grep -cv '"kind": "meta"' "$ao/outputs.jsonl" 2>/dev/null; true)
  echo "DIFF_ARM_DONE $arm rc=$rc records=${n:-0} tap_errors=$(grep -c 'tap failed\|patching .* failed' "$OUT/$arm.log"; true)"
}

# batches of SLOTS arms, slot s = GPUs s*GPR .. s*GPR+GPR-1 (a fixed loop: the site's sbatch filter rejects
# open-ended waits)
n=${#ARMLINES[@]}
for b in $(seq 0 "$SLOTS" $((n - 1))); do
  for s in $(seq 0 $((SLOTS - 1))); do
    k=$((b + s)); [ "$k" -lt "$n" ] || break
    run_arm "${ARMLINES[$k]}" "$(seq -s, $((s * GPR)) $((s * GPR + GPR - 1)))" &
  done
  wait
done

if [ -n "${PROBE:-}" ]; then
  mapfile -t CAPS < <(ls "$OUT"/A/modcheck_*.pt 2>/dev/null | grep -v '\.r[0-9]*\.pt$')
  if [ -s "$OUT/A/opcheck.jsonl" ]; then   # ops outside every module (PROBE_OPS): judged in the run itself
    "$PY" - "$OUT/A/opcheck.jsonl" "$ND_REPO_HOST/scripts/diff_tap" <<'PYEOF' | tee "$OUT/opprobe.txt"
import json, sys
sys.path.insert(0, sys.argv[2])
from nd_opcheck import wrong as is_wrong   # the run's own verdict: a NaN rel is WRONG too
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
worst = None
for r in recs:
    if "error" in r:
        print("OP_PROBE op=%s ERROR %s" % (r["op"], r["error"]))
        continue
    wrong = is_wrong(r)
    where = ""
    if r.get("first_bad") is not None:
        where = " first_bad=row%d,col%d@%dB%s" % (r["first_bad"][0], r["first_bad"][1], r["first_bad_bytes"],
                                                  " (=2^%d+: a bound)" % r["first_bad_near_pow2"] if r.get("first_bad_near_pow2") else "")
    print("OP_PROBE op=%s step=%s shapes=%s dtype=%s rel=%.3g max_abs=%.3g frac_off=%.3g rows_off=%d/%d%s%s %s" % (
        r["op"], r["step"], r["shapes"], r["dtype"].replace("torch.", ""), r["rel"], r["max_abs"], r["frac_off"],
        r["rows_off"], r["rows"], " (sampled of %d)" % r["rows_total"] if r.get("sampled") else "", where,
        "WRONG" if wrong else "ok") + (" capsule=%s" % r["capsule"] if r.get("capsule") else
                                         " capsule_skipped=%s" % r["capsule_skipped"] if r.get("capsule_skipped") else ""))
    if wrong and (worst is None or r["frac_off"] > worst["frac_off"]):
        worst = r
if worst:
    print("OP_PROBE_RESULT=WRONG op=%s shapes=%s rel=%.3g frac_off=%.3g rows_off=%d/%d%s" % (
        worst["op"], worst["shapes"], worst["rel"], worst["frac_off"], worst["rows_off"], worst["rows"],
        " first_bad_bytes=%d%s" % (worst["first_bad_bytes"], " near=2^%d" % worst["first_bad_near_pow2"]
                                   if worst.get("first_bad_near_pow2") else "") if worst.get("first_bad_bytes") is not None else "")
          + (" capsule=%s" % worst["capsule"] if worst.get("capsule") else ""))
else:
    print("OP_PROBE_RESULT=CLEAN ops=%d" % sum("error" not in r for r in recs))
PYEOF
  fi
  [ "${#CAPS[@]}" -gt 0 ] || [ -s "$OUT/A/opcheck.jsonl" ] || { echo "MODULE_PROBE_RESULT=NO_CAPSULES dir=$OUT  (no module matched PROBE='$PROBE' at step"\
    "${PROBE_FROM:-2}, or the run ended first -- read $OUT/A.log: '[diff-tap] module check on ...')"; exit 0; }
  # a module class defined in the training script pickles as __main__.<Class>: the replay loads it from
  # <OUT>/model_src/ (modcheck_replay.py _model_src) -- the run's own .py files (CMD's, and their same-dir imports)
  mkdir -p "$OUT/model_src"
  # shellcheck disable=SC2086
  "$PY" -c 'import sys; sys.path.insert(0, sys.argv[1] + "/scripts"); import source_suspects as s
print("\n".join(s.files_of(sys.argv[2:], sys.argv[1])))' "$ND_REPO_HOST" $CMD 2>/dev/null |
    while read -r f; do [ -f "$f" ] && cp "$f" "$OUT/model_src/"; done
  variants=("stock|")
  # a compiled module recompiled with dynamic shapes in training (shapes that change: a warm-up) runs another kernel
  # than a replay's static compile: the same replay with --dynamic (PROBE_DYNAMIC=0: off)
  [ "${PROBE_DYNAMIC:-1}" = 1 ] && variants+=("dynamic|ND_REPLAY_DYNAMIC=1")
  if [ -n "${PROBE_ENV:-}" ]; then IFS=';' read -r -a _pe <<< "$PROBE_ENV"; for x in "${_pe[@]}"; do [ -n "$x" ] && n_=${x%%=*} && variants+=("${n_//_/-}|${x#*=}"); done; fi
  k=0
  for cap in "${CAPS[@]}"; do
    m=$(basename "$cap" .pt); m=${m#modcheck_}
    for v in "${variants[@]}"; do
      for c in ${PROBE_CONTEND:-none side-stream}; do
        case ${v%%|*} in stock|dynamic) ;; *) [ "$c" = none ] && [ "${PROBE_CONTEND:-none side-stream}" != none ] && continue ;; esac
        f="$OUT/probe_${m}_${v%%|*}_$c.log"; g=$(( k % NG )); k=$((k + 1))
        ( "$ND" run --gpus "$g" --name "nd-probe-${SLURM_JOB_ID:-$$}-$k" --env "PYTHONPATH=$TAP_PP" -- \
            "${v#*|} python3 \$ND_REPO/scripts/modcheck_replay.py $(rt_path "$cap") --contend $c --iters ${PROBE_ITERS:-100}$([ "${v%%|*}" != stock ] && [ "${PROBE_DYNAMIC:-1}" = 1 ] && echo ' --dynamic')" \
            > "$f" 2>&1 ) &
        [ $(( k % NG )) -eq 0 ] && wait
      done
    done
  done
  wait
  "$PY" - "$OUT" <<'PYEOF' | tee "$OUT/probe.txt"
import glob, os, re, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(out, "probe_*.log"))):
    m = re.match(r"probe_(.+)_([^_]+)_(none|side-stream|process)\.log$", os.path.basename(f))
    if not m:
        continue
    res = [l.strip() for l in open(f, errors="replace") if l.startswith("MODCHECK_REPLAY_RESULT=")]
    rows.append((m.group(1), m.group(2), m.group(3), res[-1] if res else "MODCHECK_REPLAY_RESULT=ERROR (no result line)"))
for r in rows:
    print("MODULE_PROBE module=%s variant=%s contend=%s %s" % r)
def verdict(line):
    v = re.search(r"MODCHECK_REPLAY_RESULT=(\w+)", line)
    return v.group(1) if v else "ERROR"
wrong = []
for mod in sorted({r[0] for r in rows}):
    base = ("stock", "dynamic")          # A as it is: the replay's static compile, and the dynamic one training uses
    st = {(r[1], r[2]): verdict(r[3]) for r in rows if r[0] == mod and r[1] in base}
    if "WRONG" not in st.values():
        continue
    if st.get(("stock", "none")) == "WRONG":
        gated = "no"
    elif "WRONG" in (st.get(("stock", c)) for c in ("side-stream", "process")):
        gated = "contention"
    elif st.get(("dynamic", "none")) == "WRONG":
        gated = "dynamic"
    else:
        gated = "dynamic+contention"
    bad_modes = {c for (v, c), x in st.items() if x == "WRONG"}
    fixed = sorted({r[1] for r in rows if r[0] == mod and r[1] not in base and r[2] in bad_modes and verdict(r[3]) == "CLEAN"})
    nbad = max([int(b) for r in rows if r[0] == mod and r[1] in base for b in re.findall(r"bad=(\d+)/", r[3])] or [0])
    wrong.append((mod, gated, fixed, nbad))
wrong.sort(key=lambda w: (w[1] != "no", -w[3]))       # wrong alone first, then the most bad iterations
if not rows:
    print("MODULE_PROBE_RESULT=NONE  (no module captured -- the op check above, if any, is the result)")
elif wrong:
    mod, gated, fixed, _ = wrong[0]
    print("MODULE_PROBE_RESULT=WRONG module=%s gated=%s%s modules_wrong=%d" % (
        mod, gated, " fixed_by=" + ",".join(fixed) if fixed else "", len(wrong)))
elif rows and all(verdict(r[3]) == "CLEAN" for r in rows if r[1] in ("stock", "dynamic")):
    print("MODULE_PROBE_RESULT=CLEAN modules=%d  (every probed module computes right against float64, alone and "
          "contended: the cause is not in these modules' kernels -- a formula, a setting, data, or another module)"
          % len({r[0] for r in rows}))
else:
    print("MODULE_PROBE_RESULT=ERROR  (a replay gave no verdict: read the probe_*.log files)")
PYEOF
  echo "dir=$OUT"
  exit 0
fi
if [ -n "${MODULES:-}" ]; then
  a=${ARMS%% *}; r=${ARMS##* }
  "$PY" "$ND_REPO_HOST/scripts/output_diff.py" --modules "$OUT/$a/modules.jsonl" --modules-ref "$OUT/$r/modules.jsonl" \
    ${DTYPE:+--dtype "$DTYPE"} ${MODULE_THR:+--module-thr "$MODULE_THR"} | tee "$OUT/locate.txt"
  v=$(sed -n 's/^ND_DIFF_LOCATE verdict=\([A-Z_]*\).*/\1/p' "$OUT/locate.txt")
  m=$(sed -n 's/^ND_DIFF_LOCATE .* module=\([^ ]*\).*/\1/p' "$OUT/locate.txt")
  echo "DIFF_LOCATE_RESULT=${v:-ERROR}${m:+ module=$m} dir=$OUT"
  exit 0
fi

if [ "${SEEDS:-0}" -ge 2 ] 2>/dev/null; then
  cf() { # cf <arm dir prefix> <run>: one run's curve file
    if [ "${CURVES:-tap}" = log ]; then echo "$1/$2.log"; else echo "$1/$2/outputs.jsonl"; fi
  }
  runs() { # runs <arm>: its per-seed curve files, seed order (REF from REF_FROM when set)
    local i f d=$OUT; [ "$1" = REF ] && [ -n "${REF_FROM:-}" ] && d=$REF_FROM
    for i in $(seq 0 $((SEEDS - 1))); do
      f=$(cf "$d" "$1.s$i")
      if [ -e "$d/$1.s$i.timeout" ]; then echo "CONVERGE_WAVE_SKIP run=$1.s$i timed out: its partial curve left out" >&2
      elif [ -s "$f" ]; then printf '%s\n' "$f"; fi
    done
  }
  mapfile -t RA < <(runs A); mapfile -t RR < <(runs REF)
  if [ "${#RA[@]}" -eq 0 ] && [ "${#RR[@]}" -gt 0 ] && [ -z "${REF_FROM:-}" ]; then
    echo "CONVERGE_WAVE_RESULT=RECORDED arms=REF runs=${#RR[@]} dir=$OUT  (no A arm: run A's wave with REF_FROM=$OUT)"; exit 0
  fi
  if [ "${#RA[@]}" -eq 0 ] || [ "${#RR[@]}" -eq 0 ]; then
    echo "CONVERGE_WAVE_RESULT=NO_OUTPUTS switch=- dir=$OUT  (A: ${#RA[@]} runs, REF: ${#RR[@]} with curves -- read"\
      "$OUT/A.s0.log; a trainer that never calls clip_grad_norm_ / a scalar backward: CURVES=log)"; exit 0
  fi
  args=(--a "${RA[@]}" --ref "${RR[@]}" --json "$OUT/curve.json")
  [ "${PAIRED:-0}" = 1 ] && args+=(--paired)
  [ -n "${MIN_EFFECT:-}" ] && args+=(--min-effect "$MIN_EFFECT")   # the user's gap is smaller than 1% loss / 10% gnorm
  for x in A REF; do
    d=$OUT; [ $x = REF ] && [ -n "${REF_FROM:-}" ] && d=$REF_FROM
    [ -s "$(cf "$d" $x.s0)" ] && [ -s "$(cf "$d" $x.d0)" ] && [ ! -e "$d/$x.s0.timeout" ] && [ ! -e "$d/$x.d0.timeout" ] &&
      args+=(--same-seed "$x=$(cf "$d" $x.s0),$(cf "$d" $x.d0)")
  done
  while IFS= read -r r; do [ -n "$r" ] && args+=(--re "$r"); done <<< "${LOGRE:-}"
  for l in "${ARMLINES[@]}"; do
    a=${l%%|*}; a=${a%.s*}
    case $a in flip_*) case " ${done_arms:-} " in *" $a "*) ;; *)
      done_arms="${done_arms:-} $a"; mapfile -t RX < <(runs "$a")
      [ "${#RX[@]}" -gt 0 ] && args+=(--arm "${a#flip_}=$(IFS=,; echo "${RX[*]}")") ;; esac ;; esac
  done
  "$PY" "$ND_REPO_HOST/scripts/curve_compare.py" "${args[@]}" | tee "$OUT/curve.txt"
  v=$(sed -n 's/^CONVERGE_RESULT=\([A-Z_]*\).*/\1/p' "$OUT/curve.txt")
  # NOISE_TOO_HIGH in one pairing mode: judge the same runs in the other, instead of a second wave (2026-12-17: one
  # run resubmitted the wave to pair it; another ran paired, NOISE_TOO_HIGH, where unpaired said DIVERGE p=6e-6).
  # Paired needs seed i of every arm on the same batches and a deterministic A; a decisive answer replaces it
  if [ "$v" = NOISE_TOO_HIGH ] && [ "${#RA[@]}" -ge 3 ]; then
    if [ "${PAIRED:-0}" = 1 ]; then other=(); mode=unpaired
    elif [ "${#RA[@]}" = "${#RR[@]}" ] && ! grep -q '^CONVERGE_SAME_SEED arm=A differs' "$OUT/curve.txt"; then other=(--paired); mode=paired
    else mode=""; fi
    if [ -n "$mode" ]; then
      a2=(); for x in "${args[@]}"; do [ "$x" = --paired ] || a2+=("$x"); done
      "$PY" "$ND_REPO_HOST/scripts/curve_compare.py" "${a2[@]}" "${other[@]}" > "$OUT/curve.$mode.txt"
      vo=$(sed -n 's/^CONVERGE_RESULT=\([A-Z_]*\).*/\1/p' "$OUT/curve.$mode.txt")
      echo "CONVERGE_REJUDGED $mode=$vo (the same runs; curve.$mode.txt)"
      case $vo in DIVERGE|SAME) cp "$OUT/curve.txt" "$OUT/curve.first.txt"; cp "$OUT/curve.$mode.txt" "$OUT/curve.txt"
        grep '^CONVERGE_' "$OUT/curve.txt"; v=$vo ;; esac
    fi
  fi
  sw=$(sed -n 's/^CONVERGE_SWITCH=\([^ ]*\).*/\1/p' "$OUT/curve.txt")
  ssa=$(sed -n 's/^CONVERGE_SAME_SEED arm=A \([a-z_]*\)\( step=\([0-9]*\)\)\{0,1\}.*/\1@\3/p' "$OUT/curve.txt")
  ssr=$(sed -n 's/^CONVERGE_SAME_SEED arm=REF \([a-z_]*\)\( step=\([0-9]*\)\)\{0,1\}.*/\1@\3/p' "$OUT/curve.txt")
  ss=""; [ -n "$ssa$ssr" ] && ss=" same_seed=A:${ssa%@},REF:${ssr%@}"
  case "$ssa|$ssr" in differs*"|identical"*)
    echo "CONVERGE_NONDETERMINISTIC A's two seed-0 runs differ from step ${ssa#*@}, REF's are bit-identical: A's"\
      "configuration computes differently run to run -- a race, contention, atomics (step2-converge.md: Locate with"\
      "A A2 REF, then step4-lockstep.md's contended replay)" ;;
  esac
  echo "CONVERGE_WAVE_RESULT=${v:-ERROR} switch=${sw:--} dir=$OUT$ss"
  exit 0
fi

case " ${ARMS:-A REF} " in *" A "*) ;; *) echo "DIFF_WAVE_RESULT=RAN switch=- dir=$OUT  (no A arm)"; exit 0 ;; esac
case " ${ARMS:-A REF} " in *" REF "*) ;; *) echo "DIFF_WAVE_RESULT=RAN switch=- dir=$OUT  (no REF arm: nothing to compare -- check mode reads each arm's log)"; exit 0 ;; esac
args=(--a "$OUT/A/outputs.jsonl" --ref "$OUT/REF/outputs.jsonl" --json "$OUT/diff.json")
[ -s "$OUT/A2/outputs.jsonl" ] && args+=(--a2 "$OUT/A2/outputs.jsonl")
for l in "${ARMLINES[@]}"; do
  a=${l%%|*}; case $a in flip_*) [ -s "$OUT/$a/outputs.jsonl" ] && args+=(--arm "${a#flip_}=$OUT/$a/outputs.jsonl") ;; esac
done
[ -n "${DTYPE:-}" ] && args+=(--dtype "$DTYPE")
# no outputs (a trainer the tap does not see: Megatron calls torch.autograd.backward, never a scalar Tensor.backward
# or clip_grad_norm_) still has telemetry / module / collective records to compare below -- not an early exit
# (2026-12-17: every Megatron Locate wave stopped here)
nout=""
for f in "$OUT/A/outputs.jsonl" "$OUT/REF/outputs.jsonl"; do
  [ -s "$f" ] || nout="$f"
done
if [ -z "$nout" ]; then
  "$PY" "$ND_REPO_HOST/scripts/output_diff.py" "${args[@]}" | tee "$OUT/diff.txt"
fi
if [ -n "${TELEMETRY:-}" ] && [ -s "$OUT/A/telemetry.jsonl" ] && [ -s "$OUT/REF/telemetry.jsonl" ]; then
  : > "$OUT/telemetry.txt"
  # one comparison per rank (telemetry.jsonl = rank 0, telemetry.r<k>.jsonl): A's rank k against REF's rank k
  for fa in "$OUT"/A/telemetry.jsonl "$OUT"/A/telemetry.r*.jsonl; do
    [ -s "$fa" ] || continue
    f=$(basename -- "$fa"); [ -s "$OUT/REF/$f" ] || continue
    rk=$(sed -n 's/^telemetry\.r\([0-9]*\)\.jsonl$/\1/p' <<<"$f"); rk=${rk:-0}
    targs=(--a "$fa" --ref "$OUT/REF/$f" --json "$OUT/telemetry.r$rk.json")
    [ -s "$OUT/A2/$f" ] && targs+=(--a2 "$OUT/A2/$f")
    [ "${REF_PLAIN:-0}" = 1 ] && targs+=(--same-kernels)
    [ "${LOCKSTEP:-0}" = 1 ] && targs+=(--lockstep --steps "${LOCKSTEP_FROM:-1}-$(( ${LOCKSTEP_FROM:-1} + ${LOCKSTEP_STEPS:-3} - 1 ))")
    "$PY" "$ND_REPO_HOST/scripts/telemetry_compare.py" "${targs[@]}" | sed "s/^TELEMETRY_RESULT=/TELEMETRY_RESULT[rank $rk]=/" >> "$OUT/telemetry.txt"
  done
  # several ranks: also each arm's own data sharing and replica agreement
  for d in "$OUT"/A "$OUT"/REF; do
    n=$(ls "$d"/telemetry*.jsonl 2>/dev/null | wc -l)
    [ "$n" -gt 1 ] && "$PY" "$ND_REPO_HOST/scripts/telemetry_compare.py" --replicas "$d"/telemetry*.jsonl |
      sed "s/^/[$(basename -- "$d")] /" >> "$OUT/telemetry.txt"
  done
  cat "$OUT/telemetry.txt"
fi
for d in "$OUT"/A "$OUT"/REF "$OUT"/A2; do      # the collective check (ND_DIFF_COLLCHECK): per arm, no comparison needed
  ls "$d"/collcheck*.jsonl >/dev/null 2>&1 &&
    "$PY" "$ND_REPO_HOST/scripts/collcheck_compare.py" "$d" | sed "s/^/[$(basename -- "$d")] /" | tee -a "$OUT/collcheck.txt"
done
# module check and optimizer check, per rank (rank k's modules live in modcheck.r<k>.jsonl: a pipeline's last stage
# holds the output layer, 2026-12-17); several ranks: one summary line, the first WRONG rank's
: > "$OUT/modcheck.txt"
for fa in "$OUT"/A/modcheck*.jsonl; do
  [ -s "$fa" ] && [ -s "$OUT/REF/$(basename -- "$fa")" ] || continue
  rk=$(basename -- "$fa" .jsonl); rk=${rk#modcheck}; rk=${rk#.}; rk=${rk:-r0}
  "$PY" "$ND_REPO_HOST/scripts/modcheck_compare.py" --a "$fa" --ref "$OUT/REF/$(basename -- "$fa")" | sed "s/^/[$rk] /" >> "$OUT/modcheck.txt"
done
if [ -s "$OUT/modcheck.txt" ]; then
  nr=$(grep -c '\] MODCHECK_RESULT=' "$OUT/modcheck.txt")
  if [ "$nr" -le 1 ]; then sed -i 's/^\[r0\] //' "$OUT/modcheck.txt"; cat "$OUT/modcheck.txt"
  else
    grep -v '\] MODCHECK module=' "$OUT/modcheck.txt"
    # a rank whose own call made the NaN before one that received it
    w=$(grep -m1 -E '\] MODCHECK_RESULT=NONFINITE .*origin=(here|math)' "$OUT/modcheck.txt" ||
        grep -m1 '\] MODCHECK_RESULT=NONFINITE' "$OUT/modcheck.txt" || grep -m1 '\] MODCHECK_RESULT=WRONG' "$OUT/modcheck.txt")
    if [ -n "$w" ]; then echo "MODCHECK_RESULT=${w#*MODCHECK_RESULT=} rank=$(echo "$w" | sed 's/^\[\(r[0-9]*\)\].*/\1/') ranks=$nr"
    else echo "MODCHECK_RESULT=CLEAN ranks=$nr"; fi
  fi
fi
[ "${LOCKSTEP:-0}" = 1 ] && [ "${LOCKSTEP_KEEP:-0}" != 1 ] && rm -f "$OUT"/lockstep/state_*.pt   # GBs per step
# no step outputs, but telemetry / the module check ran (a trainer whose backward the step tap does not see:
# Megatron, 2026-12-17): those lines are the result, not "no outputs"
if [ -n "$nout" ] && { [ -s "$OUT/telemetry.txt" ] || [ -s "$OUT/modcheck.txt" ]; }; then
  echo "DIFF_WAVE_RESULT=RECORDED switch=- dir=$OUT  (no step curves ($nout): read the TELEMETRY_RESULT / MODCHECK_RESULT lines above)"
  exit 0
fi
[ -n "$nout" ] && { echo "DIFF_WAVE_RESULT=NO_OUTPUTS switch=- dir=$OUT  ($nout empty: the tap saw no generate / backward"\
  "-- the records above still compared; a hand-written loop: TAP=fwd, or FUNC=<the function returning the outputs>)"; exit 0; }
v=$(sed -n 's/^ND_DIFF verdict=\([A-Z_]*\).*/\1/p' "$OUT/diff.txt")
sw=$(sed -n 's/^ND_DIFF_SWITCH=\([^ ]*\).*/\1/p' "$OUT/diff.txt")
echo "DIFF_WAVE_RESULT=${v:-ERROR} switch=${sw:--} dir=$OUT"
