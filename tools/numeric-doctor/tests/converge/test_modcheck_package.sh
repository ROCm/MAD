#!/bin/bash
# scripts/jobs/modcheck_package.sh end to end without a GPU: the native runtime, a venv with torch (CPU), a module
# that is wrong only in bf16 (tiny_faults.LowPrecisionFaultLinear) captured under bf16 autocast:
#   SWITCH_ENV=ND_DIFF_AUTOCAST=0   -> the package's validate.sh PASS (stock WRONG bad=N/N, switched CLEAN bad=0/N):
#                                      the switch reaches the replay
#   SWITCH_ENV=ND_DIFF_OPTIM=forloop -> FAIL switch_not_applicable (an optimizer switch, no optimizer in the replay)
#   CONTEND=side-stream on the CPU  -> the replay says ERROR (no GPU load possible), never a solo CLEAN
#   an op capsule (opcheck_mm_0.pt) -> repro-op-mm_0 with op_replay.py / nd_opcheck.py, CLEAN (a healthy CPU GEMM)
#
#   VENV=<a venv with torch> bash tests/converge/test_modcheck_package.sh       (login node; SKIP without torch)
# Last line: MODCHECK_PACKAGE_TEST=PASS|FAIL|SKIP ...
set -u
R=$(cd "$(dirname "$0")/../.." && pwd -P)
VENV=${VENV:-}
PY=python3; [ -n "$VENV" ] && PY=$VENV/bin/python
"$PY" -c 'import torch' 2>/dev/null || { echo "MODCHECK_PACKAGE_TEST=SKIP (no torch: VENV=<a venv with torch>)"; exit 0; }
[ -n "$VENV" ] || VENV=$(dirname "$(dirname "$(command -v python3)")")
T=$(mktemp -d /tmp/nd-modpkg.XXXX)
mkdir -p "$T/art"
cat > "$T/art/env.sh" <<EOT
SCHED=local
RUNTIME=native
VENV=$VENV
ND_ART_HOST=$T/art
EOT
PYTHONPATH=$R/tests/converge "$PY" - "$T/art/modcheck_fc.pt" "$R/tests/converge/tiny_faults.py" <<'PYEOF'
import sys, torch, tiny_faults
path, src = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
m = tiny_faults.LowPrecisionFaultLinear(64, 32)
x, g = torch.randn(16, 64), torch.randn(16, 32)
m64 = tiny_faults.LowPrecisionFaultLinear(64, 32).double(); m64.load_state_dict(m.state_dict())
x64 = x.double().requires_grad_(True); y = m64(x64); y.backward(g.double())
ref = {"out": y.detach(), "grad_in0": x64.grad, "grad.weight": m64.weight.grad, "grad.bias": m64.bias.grad}
torch.save({"module_name": "fc", "module": m, "module_class": "tiny_faults.LowPrecisionFaultLinear", "module_file": src,
            "inputs": [x], "grad_out": g, "autocast": (True, torch.bfloat16), "te_recipe": None, "device": "cpu",
            "ref64": ref, "actual": {}, "calls": 1}, path)
PYEOF
echo '["train.py", "--res", "64"]' > "$T/art/modcheck_fc.pt.argv"   # the run's command line, saved by the probe
pk() { # pk <name> <env...>: run the package job; its output in $T/<name>.out
  local n=$1; shift
  (cd "$T" && env ND_REPO_HOST="$R" ND_ENV="$T/art/env.sh" ND_ART_HOST="$T/art" CAPSULE=modcheck_fc.pt NAME=$n ITERS=4 "$@" \
     bash "$R/scripts/jobs/modcheck_package.sh") > "$T/$n.out" 2>&1
}
fails=0
pk p1 SWITCH_ENV=ND_DIFF_AUTOCAST=0
l1=$(grep '^MODCHECK_PACKAGE_RESULT=' "$T/p1.out" | tail -1)
v1=$(grep '^VALIDATE_RESULT=' "$T"/art/verify/p1.*/p1/../validate.sh.*.out 2>/dev/null | tail -1)
case "$l1|$v1" in
  "MODCHECK_PACKAGE_RESULT=WRONG validate=PASS "*"|VALIDATE_RESULT=PASS stock=WRONG bad=4/4 switched=CLEAN bad=0/4") echo "PASS  autocast switch: $v1" ;;
  *) echo "FAIL  autocast switch: $l1 | $v1"; tail -n 30 "$T/p1.out"; fails=$((fails + 1)) ;;
esac
[ -f "$T/art/p1/model_src/tiny_faults.py" ] && echo "PASS  model_src shipped" || { echo "FAIL  model_src not shipped"; fails=$((fails + 1)); }
cmp -s "$T/art/modcheck_fc.pt.argv" "$T/art/p1/capsule/modcheck_fc.pt.argv" && echo "PASS  capsule argv shipped" ||
  { echo "FAIL  capsule argv not shipped"; fails=$((fails + 1)); }
pk p2 SWITCH_ENV=ND_DIFF_OPTIM=forloop
v2=$(cat "$T"/art/verify/p2.*/validate.sh.*.out 2>/dev/null | grep '^VALIDATE_RESULT=' | tail -1)
case $v2 in
  "VALIDATE_RESULT=FAIL "*"switch_not_applicable=ND_DIFF_OPTIM=forloop") echo "PASS  optimizer switch: $v2" ;;
  *) echo "FAIL  optimizer switch: ${v2:-no line}"; tail -n 30 "$T/p2.out"; fails=$((fails + 1)) ;;
esac
pk p3 CONTEND=side-stream
l3=$(grep '^MODCHECK_PACKAGE_RESULT=' "$T/p3.out" | tail -1)
case $l3 in
  "MODCHECK_PACKAGE_RESULT=WRONG "*) # the fault is deterministic: WRONG even without the load, and it says the load failed
     grep -q 'contend=side-stream-failed' "$T"/art/verify/p3.*/run.sh.*.out && echo "PASS  CONTEND on a CPU: $l3, contend=side-stream-failed" ||
       { echo "FAIL  CONTEND on a CPU: no contend=side-stream-failed"; fails=$((fails + 1)); } ;;
  *) echo "FAIL  CONTEND on a CPU: ${l3:-no line}"; tail -n 30 "$T/p3.out"; fails=$((fails + 1)) ;;
esac
grep -q -- '--contend \${CONTEND:-side-stream}' "$T/art/p3/run.sh" && echo "PASS  run.sh bakes --contend side-stream" ||
  { echo "FAIL  run.sh lacks --contend"; fails=$((fails + 1)); }
# an op capsule (the op check's: one GEMM call outside every module) packages as repro-op-<op>_<i>, with its replay
PYTHONPATH=$R/scripts/diff_tap "$PY" - "$T/art/opcheck_mm_0.pt" <<'PYEOF2'
import sys, torch, nd_opcheck
a, b = torch.randn(16, 8), torch.randn(32, 8).t()
out = torch.empty(16, 32)
rec = {"op": "aten.mm.out", "dtype": "torch.float32", "shapes": [[16, 8], [8, 32]], "rel": 0.5, "frac_off": 0.5}
torch.save(nd_opcheck.capsule_record(torch, torch.ops.aten.mm.out, (a, b), {"out": out}, rec), sys.argv[1])
PYEOF2
(cd "$T" && env ND_REPO_HOST="$R" ND_ENV="$T/art/env.sh" ND_ART_HOST="$T/art" CAPSULE=opcheck_mm_0.pt ITERS=3 \
   bash "$R/scripts/jobs/modcheck_package.sh") > "$T/p4.out" 2>&1
l4=$(grep '^MODCHECK_PACKAGE_RESULT=' "$T/p4.out" | tail -1)
case $l4 in   # a healthy CPU GEMM: the replay runs from the extracted package and judges it CLEAN
  "MODCHECK_PACKAGE_RESULT=CLEAN "*"repro-op-mm_0.tar.gz")
     [ -f "$T/art/repro-op-mm_0/scripts/op_replay.py" ] && [ -f "$T/art/repro-op-mm_0/scripts/nd_opcheck.py" ] &&
       grep -q '^# Op reproducer' "$T/art/repro-op-mm_0/README.md" && echo "PASS  op capsule package: $l4" ||
       { echo "FAIL  op capsule package: files / README"; fails=$((fails + 1)); } ;;
  *) echo "FAIL  op capsule package: ${l4:-no line}"; tail -n 30 "$T/p4.out"; fails=$((fails + 1)) ;;
esac
[ "$fails" = 0 ] && rm -rf "$T" || echo "kept: $T"
[ "$fails" = 0 ] && { echo "MODCHECK_PACKAGE_TEST=PASS"; exit 0; }
echo "MODCHECK_PACKAGE_TEST=FAIL $fails"; exit 1
