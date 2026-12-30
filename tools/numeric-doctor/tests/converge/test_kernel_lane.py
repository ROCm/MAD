#!/usr/bin/env python3
"""kernel_lane.py's CPU parts (no torch, no GPU): the probe's reading (WRONG modules, gating, contention mode,
fixed_by), candidate strings, the pin-file merge, the WRONG-default ranking.

    python3 tests/converge/test_kernel_lane.py        Last line: KERNEL_LANE_UNIT=PASS|FAIL <n failed>
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import kernel_lane as kl  # noqa: E402

fails = []


def check(name, cond, detail=""):
    if not cond:
        fails.append("%s %s" % (name, detail))


d = tempfile.mkdtemp()
open(os.path.join(d, "probe.txt"), "w").write(
    "MODULE_PROBE module=a variant=stock contend=none MODCHECK_REPLAY_RESULT=CLEAN bad=0/100 worst=0.002\n"
    "MODULE_PROBE module=a variant=stock contend=process MODCHECK_REPLAY_RESULT=WRONG bad=2/100 worst=3\n"
    "MODULE_PROBE module=a variant=hwq contend=process MODCHECK_REPLAY_RESULT=CLEAN bad=0/100 worst=0.002\n"
    "MODULE_PROBE module=b variant=stock contend=none MODCHECK_REPLAY_RESULT=WRONG bad=9/100 worst=3\n"
    "MODULE_PROBE module=c variant=stock contend=none MODCHECK_REPLAY_RESULT=CLEAN bad=0/100 worst=0.002\n"
    "MODULE_PROBE module=c variant=dynamic contend=none MODCHECK_REPLAY_RESULT=WRONG bad=5/100 worst=3\n"
    "MODULE_PROBE_RESULT=WRONG module=b gated=no modules_wrong=3\n")
p = kl.read_probe(d)
check("wrong set", sorted(p["wrong"]) == ["a", "b", "c"], p["wrong"])
check("gated a", p["wrong"]["a"]["gated"] == "contention" and p["wrong"]["a"]["fixed_by"] == ["hwq"], p["wrong"]["a"])
check("gated b", p["wrong"]["b"]["gated"] == "no", p["wrong"]["b"])
check("gated c", p["wrong"]["c"]["gated"] == "dynamic", p["wrong"]["c"])
check("first", p["first"] == "b", p["first"])
check("mode a", kl.replay_mode(p, "a") == ("process", False), kl.replay_mode(p, "a"))
check("mode b", kl.replay_mode(p, "b") == ("none", False), kl.replay_mode(p, "b"))
check("mode c", kl.replay_mode(p, "c") == ("none", True), kl.replay_mode(p, "c"))
check("cands", kl.parse_cands("x=A=1 B=2; y=C=3;;bad") == [("x", "A=1 B=2"), ("y", "C=3")])
check("env prefix", kl.env_prefix("A=1 B=2") == "env A=1 B=2" and kl.env_prefix("") == ""
      and kl.env_prefix("source:/k/env.sh").startswith("source "))

# two sweeps' pin files merged into one results file; a key pinned twice is kept once
o = tempfile.mkdtemp()
sweeps = []
for m, rows in (("a", ["Op_NT,nt_1_2_3,Gemm_Hipblaslt_7,0", "Op_NN,nn_1_2_3,Gemm_Hipblaslt_5,0"]),
                ("b", ["Op_NT,nt_1_2_3,Gemm_Hipblaslt_7,0", "Op_TN,tn_3_2_1,Gemm_Hipblaslt_9,0"]), ("c", None)):
    so = os.path.join(o, m)
    os.makedirs(so)
    if rows:
        open(os.path.join(so, "solsweep_pins.csv"), "w").write("Validator,PT_VERSION,2\n" + "\n".join(rows) + "\n")
        json.dump({"meta": {"default": {"Op_NT,nt_1_2_3": 3}, "arch": "gfxX"}, "key_results": {"Op_NT,nt_1_2_3": ["grad.weight"]},
                   "rows": [{"key": "Op_NT,nt_1_2_3", "sol": 3, "default": True, "verdict": "WRONG", "bad": 2 if m == "a" else 9,
                             "n": 100, "kernel": "K%s" % m}]}, open(os.path.join(so, "solsweep.json"), "w"))
    sweeps.append({"module": m, "out": so, "capsule": "/c/%s.pt" % m})
f, rows = kl.merge_pins(sweeps, o, ordinals=2)
txt = open(f).read()
check("merged rows", len(rows) == 3 and txt.count("Validator") == 1, txt)
check("ordinal files", os.path.isfile(os.path.join(o, "kernel_pins0.csv")) and os.path.isfile(os.path.join(o, "kernel_pins1.csv")))
wk = kl.wrong_kernels(sweeps)
check("wrong defaults ranked", [w["module"] for w in wk] == ["b", "a"] and wk[0]["results"] == ["grad.weight"], wk)
check("solsweep lines", kl.solsweep_lines("x\nSOLSWEEP_RESULT=ALL_CLEAN\nSOLSWEEP_PIN_CHECK=CLEAN bad=0/9\n")["pin_check"]
      == "SOLSWEEP_PIN_CHECK=CLEAN bad=0/9")
for x in fails:
    print("FAIL", x)
print("KERNEL_LANE_UNIT=%s %d" % ("FAIL" if fails else "PASS", len(fails)))
sys.exit(1 if fails else 0)
