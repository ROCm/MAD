#!/bin/bash
# debug-numeric step 8: validate env-setting workarounds on the step-6 reproducer -- stock first
# (the control: it must reproduce), then each "VAR=VALUE" arm, every arm in its own process,
# the chain loop at the same iteration count.  No --restore-env: it would put the capture's
# environment back, i.e. UNSET the TENSILE_* / HIPBLASLT_* variable under test.
#
# Op-only capsules (the capture job's default package) replay the op itself (--chain-fallback);
# an arm whose replay printed no result says so with the replay's last lines -- never an empty arm.
#
#   bash env_workaround_validate.sh <capsule.pt> "TENSILE_FIXED_WGMXCC=1 TENSILE_STREAMK_DYNAMIC_GRID=0" [iters] [-- extra replay args]
#   (an arm of several variables joins them with commas: "A=1,B=2"; values must not hold spaces or commas;
#   $VAR / ${VAR} in a value is expanded here, so an arm passed through a single-quoted --cmd still reaches
#   $ND_ART / $ND_REPO -- 2026-11-26: a literal "$ND_ART/..." TunableOp file voided a T1 arm)
#   Every arm runs [iters] in full; ARM_SECONDS=<s> caps each arm's loop (its line then says how many ran).
#
# Every arm, STOCK included, inherits the caller's environment and nothing else: export the setting the
# bug needs (e.g. PYTORCH_TUNABLEOP_ENABLED=1 and the shipped PYTORCH_TUNABLEOP_FILENAME) before the call.
# A STOCK arm that does not reproduce is flagged: the arms after it then prove nothing.
#
# Per arm: ARM_ENV (what the process saw -- a dropped variable reads as a clean pass), the
# replay's libpath: line, the chain count, the walk's WRONG VALUE line, and with PERF_CMD set, its output (a timing
# command run under the same env, e.g. "python3 my_timing.py").  Run under <GPU_EXEC>;
# PYTHONPATH must reach scripts/ (nd run sets it).  2026-11-09 qwen3 MoE:
# stock 2000/2000, TENSILE_FIXED_WGMXCC=1 0/2000, TENSILE_STREAMK_DYNAMIC_GRID=0 0/2000.
set -u
CAP=${1:?capsule}; ARMS=${2:?'"VAR=VALUE ..." arms'}; ITERS=${3:-2000}; shift $(( $# < 3 ? $# : 3 ))
[ "${1:-}" = "--" ] && shift
expand() { # "A=$ND_ART/x,B=1" -> "A=/art/x B=1": commas to spaces, $VAR / ${VAR} from the environment
  local out=() kv n re='\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?'
  for kv in ${1//,/ }; do
    while [[ $kv =~ $re ]]; do n=${BASH_REMATCH[1]}; kv=${kv/"${BASH_REMATCH[0]}"/${!n-}}; done
    out+=("$kv")
  done
  echo "${out[*]}"
}
for arm in STOCK=1 $ARMS; do
  arm=$(expand "$arm")
  echo "== ARM $arm"
  env $arm python3 -c 'import os; print("ARM_ENV", {k: v for k, v in os.environ.items()
      if k.startswith(("TENSILE_", "HIPBLASLT_", "TORCH_BLAS", "TORCH_ROCM", "HSA_", "PYTORCH_TUNABLEOP_"))})'
  # --chain-fallback: the capture job ships an op-only capsule by default, and --chain alone died on
  # it ("no chain") with the grep below hiding the error -- a validate.sh that printed no counts (2026-11-23)
  # no time cap by default: every arm runs the ITERS asked for (a 600 s cap ran 182k of 340k asked --
  # comparable across arms, but not the count the power calculation used, 2026-12-01); ARM_SECONDS=<s> caps
  out=$(env $arm python3 -m replay_nan_op "$CAP" --chain --chain-fallback --chain-iters "$ITERS" \
          --iters "$ITERS" --seconds "${ARM_SECONDS:-0}" "$@" 2>&1); rc=$?
  # libpath: the library the replay was given -- step8-binary.md asks for it on every patched arm, and a dropped
  # overlay reads as "the fix still NaNs" (it was filtered out here, 2026-12-01)
  sel=$(grep -E '^libpath:|WRONG VALUE|non-finite on|terminal fp64|first op to go|^\[verdict\]|stopped at --seconds' <<<"$out" | head -10)
  if [ -n "$sel" ]; then echo "$sel"
  else echo "!! ARM $arm: the replay printed no result line (rc=$rc) -- its last lines:"; tail -8 <<<"$out"; fi
  [ "$arm" = STOCK=1 ] && grep -q 'NOT_REPRODUCED' <<<"$sel" &&
    echo "!! STOCK did not reproduce: export the environment the bug needs before this script; the arms prove nothing"
  [ -n "${PERF_CMD:-}" ] && env $arm bash -c "$PERF_CMD" 2>&1 | tail -n 50
done
echo ENV_VALIDATE_DONE
