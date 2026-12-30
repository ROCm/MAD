#!/usr/bin/env python3
"""kernel_finish.py on synthetic probe / deep job / fix job / seeds wave files (no torch, no GPU): refuses what is
not proven, finishes what is, spells the kernel and the fix as the card requires.

    python3 tests/converge/test_kernel_finish.py        Last line: KERNEL_FINISH_UNIT=PASS|FAIL <n failed>
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "..", "scripts")
S = os.path.join(SCRIPTS, "kernel_finish.py")
sys.path.insert(0, SCRIPTS)
import kernel_finish as kf  # noqa: E402

PROBE = ("MODULE_PROBE module=enc variant=hwq contend=side-stream MODCHECK_REPLAY_RESULT=CLEAN bad=0/200 worst=0.002\n"
         "MODULE_PROBE module=enc variant=stock contend=none MODCHECK_REPLAY_RESULT=CLEAN bad=0/200 worst=0.002\n"
         "MODULE_PROBE module=enc variant=stock contend=side-stream MODCHECK_REPLAY_RESULT=WRONG bad=18/200 worst=8.7\n"
         "MODULE_PROBE_RESULT=WRONG module=enc gated=contention fixed_by=hwq modules_wrong=1\n")
KEY = "GemmTunableOp_BFloat16_NT,nt_512_32_32_ld_512_32_512"
OVL = "/art/diff/1/kernel_lane/patch_sol4242/overlay_x/lib"


def deepen(art):
    return {"modules": ["enc"], "contend": "side-stream", "dynamic": False,
            "sweeps": [{"module": "enc", "keys": [KEY], "out": "/x",
                        "result": "SOLSWEEP_RESULT=WRONG_SET n=3 sols=4242,4545,5151 common=NONE "
                                  "families=MT64x64x16(3) shared=LBSPP0 clean_pin=NT:4343 pin_file=/x/p.csv"}],
            "pins": [{"key": KEY, "sol": "Gemm_Hipblaslt_4343", "default": 4242},
                     {"key": "GemmAndBiasTunableOp_BFloat16_TN,tn_32_32_512", "sol": "Gemm_Hipblaslt_6161", "default": 6161}],
            "wrong_kernels": [{"key": KEY, "op": KEY.split(",")[0], "sol": 4242, "kernel": "Cijk_Ailk_Bjlk_MT64x64x16",
                               "bad": 19, "n": 300, "results": ["grad.weight"]}],
            "patch": [{"sol": 4242, "kernel": "Cijk_Ailk_Bjlk_MT64x64x16", "overlay": OVL,
                       "minimal": ["lgkmcnt0_each@0x1A2C"], "sites": ["0x1A2C"], "readback": "READBACK=OK",
                       "rows": [{"name": "lgkmcnt0", "outcome": "CLEAN", "hits": 0, "runs": 300, "sites": 2,
                                 "addrs": ["0x1A2C", "0x2B00"]},
                                {"name": "vmcnt0", "outcome": "NAN", "hits": 9, "runs": 300, "sites": 14},
                                {"name": "lgkmcnt0_each@0x1A2C", "outcome": "CLEAN", "hits": 0, "runs": 300,
                                 "sites": 1, "addrs": ["0x1A2C"]},
                                {"name": "lgkmcnt0_each@0x2B00", "outcome": "NAN", "hits": 7, "runs": 300,
                                 "sites": 1, "addrs": ["0x2B00"]}]}],
            "candidates": {"pin": "PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 "
                                  "PYTORCH_TUNABLEOP_FILENAME=/x/kernel_pins.csv",
                           "patch": "HIPBLASLT_TENSILE_LIBPATH=%s TENSILE_LIBPATH=%s" % (OVL, OVL),
                           "hwq": "GPU_MAX_HW_QUEUES=1"}}


def fixjson(stock_bad=40, patch_bad=0, pin_bad=0):
    c = deepen(None)["candidates"]
    rows = [{"cand": "stock", "module": "enc", "bad": stock_bad, "n": 600, "verdict": "WRONG" if stock_bad else "CLEAN"}]
    for n, b in (("pin", pin_bad), ("patch", patch_bad), ("hwq", 0)):
        rows.append({"cand": n, "module": "enc", "bad": b, "n": 600, "verdict": "WRONG" if b else "CLEAN"})
    return {"modules": ["enc"], "contend": "side-stream", "iters": 600, "candidates": c, "rows": rows,
            "reproduces": ["enc"] if stock_bad else [], "package": {"result": "WRONG", "validate": "PASS",
                                                                     "tarball": "/art/repro-mod-enc.tar.gz",
                                                                     "sha256": "ab" * 32, "size": 10, "module": "enc"}}


CURVE = ("CONVERGE_ARM name=pin verdict=SAME metric=loss runs=3/3 vs_a=DIVERGE+\n"
         "CONVERGE_ARM name=patch verdict=SAME metric=loss runs=3/3 vs_a=DIVERGE+\n"
         "CONVERGE_ARM name=hwq verdict=SAME metric=loss runs=3/3 vs_a=DIVERGE+\n"
         "CONVERGE_RESULT=DIVERGE metric=loss at=300 direction=+ gap=+0.02 p=0.001 runs=3/3\n")


def run(probe=PROBE, fx=None, curve=CURVE, extra=(), wave=True, opprobe=None, dp=None):
    d = tempfile.mkdtemp()
    art = os.path.join(d, "art")
    pd = os.path.join(art, "diff", "1")
    wd = os.path.join(art, "diff", "2")
    os.makedirs(os.path.join(pd, "A"))
    os.makedirs(wd)
    open(os.path.join(art, "ledger.md"), "w").write("")
    open(os.path.join(pd, "probe.txt"), "w").write(probe)
    if opprobe:
        open(os.path.join(pd, "opprobe.txt"), "w").write(opprobe)
        open(os.path.join(pd, "A", "opcheck_mm_0.pt"), "w").write("")
    json.dump(dp or deepen(art), open(os.path.join(pd, "deepen.json"), "w"))
    json.dump(fx or fixjson(), open(os.path.join(pd, "fix.json"), "w"))
    open(os.path.join(wd, "curve.txt"), "w").write(curve)
    args = [sys.executable, S, art, "--probe", pd, "--fix", os.path.join(pd, "fix.json"), "--deepen",
            os.path.join(pd, "deepen.json"), "--mechanism", "m"] + (["--wave", wd] if wave else []) + list(extra)
    r = subprocess.run(args, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    return art, (out[-1] if out else "")


fails = []
art, last = run()
if not last.startswith("KERNEL_FINISH=DONE card=OK escalate=no"):
    fails.append("proven: " + last)
else:
    c = json.load(open(os.path.join(art, "result.json")))
    want = {"verdict": c["bug"]["verdict"] == "KERNEL_BUG", "kernel": c["root_cause"]["location"]["kernel"] ==
            "hipblaslt solution 4242", "bug.kernel": c["bug"]["kernel"]["solution_index"] == "4242",
            "kind": c["fix"]["kind"] == "binary_patch" and c["fix"]["status"] == "FIX",
            "changes": c["fix"]["changes"] == ["lgkmcnt0@0x1A2C"],
            "sites": c["root_cause"]["location"]["sites"] == ["0x1A2C"],
            "alts": "tunableop:GemmTunableOp_BFloat16_NT=Gemm_Hipblaslt_4343" in c["fix"]["alternatives"]
            and "GPU_MAX_HW_QUEUES=1" in c["fix"]["alternatives"],
            "contention": any("contended" in x for x in c["root_cause"]["conditions"])}
    fails += ["card %s: %s" % (k, json.dumps(c)[:300]) for k, ok in want.items() if not ok]
    for f in ("ROOT_CAUSE.md", "report.md", "fix/README.md"):
        if not os.path.isfile(os.path.join(art, f)):
            fails.append("missing " + f)
    lt = open(os.path.join(art, "ledger.md")).read()
    if "VALIDATE_RESULT=PASS" not in lt:
        fails.append("no VALIDATE_RESULT=PASS in the ledger")
    for st in ("step6[G1]", "step7[G1]", "step8[G1]", "step9"):
        if "%s  start" % st not in lt or "%s  end" % st not in lt:
            fails.append("ledger: no %s visit" % st)

# the pin shipped: one entry per op signature whose pin is not its default, plus the variables it needs
art, last = run(extra=["--ship", "pin"])
if not last.startswith("KERNEL_FINISH=DONE"):
    fails.append("ship pin: " + last)
else:
    c = json.load(open(os.path.join(art, "result.json")))
    if c["fix"]["changes"] != ["tunableop:GemmTunableOp_BFloat16_NT=Gemm_Hipblaslt_4343", "PYTORCH_TUNABLEOP_ENABLED=1",
                               "PYTORCH_TUNABLEOP_TUNING=0"] or c["fix"]["status"] != "WORKAROUND":
        fails.append("pin changes: %s" % c["fix"])
    if c["root_cause"]["location"]["sites"] != ["0x1A2C"]:
        fails.append("pin shipped: the patch's sites still locate the cause: %s" % c["root_cause"]["location"])

# the patch WRONG on the reproducer: the pin is shipped instead
art, last = run(fx=fixjson(patch_bad=3))
c = json.load(open(os.path.join(art, "result.json"))) if last.startswith("KERNEL_FINISH=DONE") else {}
if (c.get("fix") or {}).get("kind") != "library_env":
    fails.append("patch WRONG -> pin: %s %s" % (last, (c.get("fix") or {}).get("changes")))

# the patch WRONG on the module but CLEAN on its own kernel's results: shipped as untested beside the workaround
fx = fixjson(patch_bad=3)
fx["rows"] += [{"cand": "stock.own", "module": "enc", "bad": 30, "n": 600, "verdict": "WRONG", "results": "grad.weight"},
               {"cand": "patch.own", "module": "enc", "bad": 0, "n": 600, "verdict": "CLEAN", "results": "grad.weight"}]
art, last = run(fx=fx)
c = json.load(open(os.path.join(art, "result.json"))) if last.startswith("KERNEL_FINISH=DONE") else {}
if (c.get("fix") or {}).get("untested") != ["lgkmcnt0@0x1A2C"]:
    fails.append("patch.own CLEAN -> untested: %s %s" % (last, (c.get("fix") or {}).get("untested")))

# a second capsule too rare to judge (UNDERPOWERED) does not veto; nothing powered CLEAN does
fx = fixjson()
fx["reproduces"] = ["enc", "dec"]
fx["rows"] += [{"cand": "stock", "module": "dec", "bad": 1, "n": 600, "verdict": "WRONG"}] + [
    {"cand": n, "module": "dec", "bad": 0, "n": 600, "verdict": "UNDERPOWERED"} for n in ("pin", "patch", "hwq")]
_, last = run(fx=fx)
if not last.startswith("KERNEL_FINISH=DONE"):
    fails.append("underpowered second capsule vetoed: " + last)
for r in fx["rows"]:
    if r["module"] == "enc" and r["cand"] != "stock":
        r["verdict"] = "UNDERPOWERED"
_, last = run(fx=fx)
if not last.startswith("KERNEL_FINISH=REFUSED"):
    fails.append("no powered CLEAN not refused: " + last)

# an explicit kernel, spelled the card's way
art, last = run(extra=["--kernel", "Gemm_Hipblaslt_4242 (the NT default)"])
c = json.load(open(os.path.join(art, "result.json"))) if last.startswith("KERNEL_FINISH=DONE") else {}
if (c.get("root_cause") or {}).get("location", {}).get("kernel") != "hipblaslt solution 4242":
    fails.append("--kernel spelling: %s" % last)

# the op case: the module probe CLEAN, the op check WRONG at a bound, its op capsule the reproducer, the pin shipped
OPKEY = "GemmTunableOp_BFloat16_TN,tn_4096_256_64_ld_64_64_4096"
dpo = {"modules": ["opcheck_mm_0"], "contend": "none", "dynamic": False,
       "op": {"op": "aten.mm.out", "near": "2^31", "first_bad_bytes": "2147516416", "key": OPKEY, "sol": 7777,
              "kernel": "Cijk_Alik_Bljk_MT128x128x32", "capsule": "/p/A/opcheck_mm_0.pt"},
       "sweeps": [{"module": "opcheck_mm_0", "keys": [OPKEY], "out": "/x", "result": "SOLSWEEP_RESULT=WRONG_SET n=2 "
                   "sols=7777,7778 common=MT128x128x32 families=- shared=- clean_pin=TN:6666 pin_file=/x/p.csv"}],
       "pins": [{"key": OPKEY, "sol": "Gemm_Hipblaslt_6666", "default": 7777}],
       "wrong_kernels": [{"key": OPKEY, "op": OPKEY.split(",")[0], "sol": 7777, "kernel": "Cijk_Alik_Bljk_MT128x128x32",
                          "bad": 20, "n": 20, "nondet": 0, "results": ["out"], "module": "opcheck_mm_0"}],
       "patch": [{"key": OPKEY, "sol": 7777, "rows": [], "minimal": [], "skipped": "deterministic bound"}],
       "candidates": {"pin": "PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=/x/k.csv"}}
fxo = {"modules": ["opcheck_mm_0"], "contend": "none", "iters": 600, "candidates": dpo["candidates"],
       "rows": [{"cand": "stock", "module": "opcheck_mm_0", "bad": 600, "n": 600, "verdict": "WRONG"},
                {"cand": "pin", "module": "opcheck_mm_0", "bad": 0, "n": 600, "verdict": "CLEAN"}],
       "reproduces": ["opcheck_mm_0"], "package": {"result": "WRONG", "validate": "PASS", "tarball": "/art/repro-op-mm_0.tar.gz",
                                                   "sha256": "cd" * 32, "size": 10, "module": "opcheck_mm_0"}}
art, last = run(probe="MODULE_PROBE_RESULT=CLEAN modules=2\n", opprobe="OP_PROBE_RESULT=WRONG op=aten.mm.out "
                "shapes=[[256, 64], [64, 4096]] rel=0.4 frac_off=0.2 rows_off=17/78 first_bad_bytes=2147516416 near=2^31\n",
                fx=fxo, dp=dpo, curve="CONVERGE_ARM name=pin verdict=SAME metric=loss runs=3/3 vs_a=DIVERGE+\n"
                "CONVERGE_RESULT=DIVERGE metric=loss at=300 direction=+ gap=+0.02 p=0.001 runs=3/3\n")
c = json.load(open(os.path.join(art, "result.json"))) if last.startswith("KERNEL_FINISH=DONE card=OK") else {}
if (c.get("root_cause") or {}).get("location", {}).get("kernel") != "hipblaslt solution 7777" \
        or not any("2^31" in x for x in c["root_cause"]["conditions"]) \
        or not c.get("convergence", {}).get("probe", "").startswith("OP_PROBE_RESULT=WRONG") \
        or "tunableop:GemmTunableOp_BFloat16_TN=Gemm_Hipblaslt_6666" not in c["fix"]["changes"]:
    fails.append("op case: %s %s" % (last, json.dumps(c.get("root_cause"))[:300]))

for name, kw in (("probe CLEAN", dict(probe="MODULE_PROBE_RESULT=CLEAN modules=2\n")),
                 ("stock does not reproduce", dict(fx=fixjson(stock_bad=0))),
                 ("no candidate clean", dict(fx=fixjson(patch_bad=2, pin_bad=1),
                                             curve=CURVE.replace("name=hwq verdict=SAME", "name=hwq verdict=DIVERGE"))),
                 ("wave not DIVERGE", dict(curve=CURVE.replace("CONVERGE_RESULT=DIVERGE", "CONVERGE_RESULT=SAME"))),
                 ("no wave", dict(wave=False)),
                 ("ship fails the model", dict(curve=CURVE.replace("name=pin verdict=SAME", "name=pin verdict=DIVERGE"),
                                               extra=["--ship", "pin"])),
                 ("ship not a candidate", dict(extra=["--ship", "nope"])),
                 ("arm missing", dict(curve=CURVE.replace("name=patch", "name=other"), extra=["--ship", "patch"]))):
    _, last = run(**kw)
    if not last.startswith("KERNEL_FINISH=REFUSED"):
        fails.append("%s not refused: %s" % (name, last))

for s, want in (("Gemm_Hipblaslt_123", "hipblaslt solution 123"), ("hipBLASLt solution: 123", "hipblaslt solution 123"),
                ("hipblaslt sol=77 (NT default)", "hipblaslt solution 77"), ("solution 5", "hipblaslt solution 5"),
                ("triton _fused_kernel_fwd", "triton _fused_kernel_fwd"),
                ("mylib ns::detail::reduce_kernel<float, 4>", "mylib reduce_kernel"),
                ("aiter /opt/x/libfoo.so mla_decode", "aiter mla_decode")):
    if kf.kernel_spelling(s) != want:
        fails.append("kernel_spelling(%r) = %r, want %r" % (s, kf.kernel_spelling(s), want))
for f in fails:
    print("FAIL", f)
print("KERNEL_FINISH_UNIT=%s %d" % ("FAIL" if fails else "PASS", len(fails)))
sys.exit(1 if fails else 0)
