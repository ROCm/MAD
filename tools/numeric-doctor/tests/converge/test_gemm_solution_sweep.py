"""scripts/gemm_solution_sweep.py without a GPU (no torch needed):

    python3 tests/converge/test_gemm_solution_sweep.py

- TunableOp files: the device ordinal goes into the file name; a results file round-trips; the verbose tuning
  output gives each key's supported hipBLASLt candidates;
- hipBLASLt's profile log: the solution of a key's problem (transposes, M, N, K);
- kernel names: tokens (WG32_8_1 kept whole), the macro tile; the selection (default, siblings, relatives, spread);
- grouping: the smallest conjunction every WRONG name has and no CLEAN one; none when CLEAN covers it;
- replay output: per-key view (only the key's results count), nondeterminism, power;
- --help imports no torch.
Last line: SOLSWEEP_TEST=PASS|FAIL <n checks> <n failed>.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(os.path.join(HERE, "..", "..", "scripts"))
sys.path.insert(0, SCRIPTS)
import gemm_solution_sweep as g  # noqa: E402

N = [0, 0]


def check(cond, what):
    N[0] += 1
    if not cond:
        N[1] += 1
        print("FAIL", what)


def K(mt, opt, extra="GRVWA8_WG32_8_1"):
    return "Cijk_Ailk_Bjlk_BBS_BH_Bias_HA_S_SAV_UserArgs_%s_MI16x16x1_SN_LDSB0_PGRA%d_PGRB%d_%s_XYZ3" % (mt, opt, opt,
                                                                                                    extra)


ENUM = """finding fastest for GemmTunableOp_BFloat16_NT(nt_8192_128_512_ld_8192_128_8192) out of 5 candidates
├──tuning using warmup iters 0 [0 ms] and tuning iters 1 [0.05 ms] instance id=0, GemmTunableOp_BFloat16_NT(nt_8192_128_512_ld_8192_128_8192) Default
├──unsupported id=1, GemmTunableOp_BFloat16_NT(nt_8192_128_512_ld_8192_128_8192) Gemm_Hipblaslt_90001
├──skip slow instance id=2, GemmTunableOp_BFloat16_NT(nt_8192_128_512_ld_8192_128_8192) Gemm_Hipblaslt_3101
├──found slower instance id=3. 0.06ms. Gemm_Hipblaslt_3007 min 0.06 max 0.06 mean 0.06 std -nan
├──tuning using warmup iters 0 [0 ms] and tuning iters 1 [0.06 ms] instance id=3, GemmTunableOp_BFloat16_NT(nt_8192_128_512_ld_8192_128_8192) Gemm_Hipblaslt_3007
├──2nd skip slow instance id=4, GemmAndBiasTunableOp_BFloat16_TN(tn_128_128_8192_ld_8192_8192_128) Gemm_Hipblaslt_4400
"""

PROF = """- { function: matmul, M: 8192, N: 128, K: 512, transA: N, transB: T, batch_count: 1, solution_index: 3101, call_count: 3 }
- { function: matmul, M: 8192, N: 128, K: 512, transA: N, transB: N, batch_count: 1, solution_index: 3505, call_count: 3 }
"""

REPLAY = """SOLSWEEP_DIGEST result=out sha=aaaa
SOLSWEEP_DIGEST result=grad_in0 sha=bbbb
SOLSWEEP_DIGEST result=grad.weight sha=cccc
MODCHECK_REPLAY result=out rel=0.0029 min=0.0029 max=0.0029 bad=0/10 identical=10/10 capture=0.0019 consistency=1.000 maxabs=0.02 bad_elems=0 worst_idx=-
MODCHECK_REPLAY result=grad_in0 rel=0.0033 min=0.0033 max=0.004231 bad=0/10 identical=9/10 capture=nan consistency=0.995 maxabs=6e-07 bad_elems=0 worst_idx=-
MODCHECK_REPLAY result=grad.weight rel=0.0031 min=0.0031 max=7.5 bad=2/10 identical=8/10 capture=0.0075 consistency=0.9 maxabs=4.5 bad_elems=6144 worst_idx=-
MODCHECK_REPLAY_ITER i=3 grad.weight=3.2
MODCHECK_REPLAY_ITER i=7 grad.weight=7.5
MODCHECK_REPLAY_RESULT=WRONG bad=2/10 worst=7.5 result=grad.weight floor=0.02 ref_rel=- module=proj contend=side-stream switch=- time=4.1s
"""


def main():
    # -- TunableOp files --
    check(g.ordinal_file("/x/pins.csv", 0) == "/x/pins0.csv", "ordinal before the extension")
    check(g.ordinal_file("/x/pins", 3) == "/x/pins3", "ordinal at the end without an extension")
    check(g.ordinal_file("/x.d/pins.csv", 1) == "/x.d/pins1.csv", "a dot in the directory is not the extension")
    vals = [("PT_VERSION", "2.10.0"), ("GCN_ARCH_NAME", "gfx950:sramecc+:xnack-")]
    key = ("GemmTunableOp_BFloat16_NT", "nt_8192_128_512_ld_8192_128_8192")
    with tempfile.TemporaryDirectory() as d:
        fs = g.write_results(os.path.join(d, "p.csv"), vals, [(key, "Gemm_Hipblaslt_3333")], ordinals=2, base=True)
        check(sorted(os.path.basename(f) for f in fs) == ["p.csv", "p0.csv", "p1.csv"], "ordinal copies + base")
        v2, rows = g.read_results(open(fs[0]).read())
        check(v2 == vals and rows == [(key[0], key[1], "Gemm_Hipblaslt_3333")], "results file round-trips")
    en = g.parse_enum(ENUM)
    e = en.get(key)
    check(e is not None and e["supported"] == [3007, 3101] and e["unsupported"] == 1 and e["total"] == 3,
          "enumeration: supported / unsupported per key (%s)" % e)
    check(("GemmAndBiasTunableOp_BFloat16_TN", "tn_128_128_8192_ld_8192_8192_128") in en, "a bias key")
    check(g.key_problem(key[1]) == ("N", "T", 8192, 128, 512), "key -> problem")
    check(g.key_tag(*key) == "NT:8192x128x512", "key tag %s" % g.key_tag(*key))
    check(g.key_tag("GemmAndBiasTunableOp_BFloat16_TN", "tn_128_128_8192_ld_1").endswith("+AndBias"), "bias tag")
    prof = g.parse_prof(PROF)
    check(g.solutions_for(prof, key[1]) == {3101}, "log -> the key's solution")
    check(g.solutions_for(prof, "nn_8192_128_512_ld_8192_128_8192") == {3505}, "NN problem")
    check(g.solutions_for(prof, "tn_1_2_3_ld") == set(), "no such problem")
    # -- kernel names --
    t = g.kernel_tokens(K("MT192x96x64", 1))
    check("WG32_8_1" in t and "MT192x96x64" in t and "PGRA1" in t, "tokens %s" % t)
    check(g.token_key("GRVWA8") == "GRVWA" and g.token_key("EMLLn1") == "EMLL" and g.token_key("SN") == "SN",
          "token keys")
    check(g.macro_tile(K("MT64x96x64", 0)) == "MT64x96x64", "macro tile")
    names = {1: K("MT192x96x64", 1), 2: K("MT192x96x64", 1, "GRVWA4_WG32_8_1"), 3: K("MT192x48x64", 1),
             4: K("MT192x96x64", 0), 5: K("MT96x96x64", 1), 6: K("MT32x16x128", 0, "GRVWA1_WG16_4_2"),
             7: K("MT96x192x64", 0)}
    sel = g.select(1, sorted(names), names, 8)
    check(sel[:2] == [1, 2] and set(sel[2:4]) == {3, 4} and sorted(sel) == sorted(names),
          "selection: default, sibling, nearest relatives, spread (%s)" % sel)
    check(g.select(None, [3, 5], names, 5) == [3, 5], "no default: what there is")
    # -- grouping --
    wrong = [names[1], names[2]]
    clean = [names[3], names[4], names[5], names[6]]
    conj, shared = g.common_features(wrong, clean)
    check(conj and conj[0] == "MT192x96x64&PGRA1" or conj[0] == "MT192x96x64&PGRB1",
          "conjunction tile & an option (%s)" % conj)
    check("MT192x96x64" in shared and "PGRA1" in shared and "XYZ3" not in shared, "shared tokens %s" % shared)
    conj1, _ = g.common_features([names[6]], [names[1], names[5]])
    check(conj1 and "&" not in conj1[0], "a single token when one suffices (%s)" % conj1)
    conj0, _ = g.common_features([names[1]], [names[1], names[3]])
    check(conj0 == [], "a CLEAN with the same name: no answer")
    # two tiles of one option fail: no single conjunction, a cover by two families; the option is enriched
    fw = [K("MT192x96x64", 1), K("MT192x96x64", 1, "GRVWA4_WG32_8_1"), K("MT48x96x64", 1)]
    fc = [K("MT192x48x64", 1), K("MT96x96x64", 1), K("MT192x96x64", 0), K("MT48x96x64", 0), K("MT32x16x128", 0)]
    fam = g.families(fw, fc)
    check(fam == [("MT192x96x64&PGRA1", 2), ("MT48x96x64&PGRA1", 1)] or
          [n for _, n in fam] == [2, 1] and all("MT" in f for f, _ in fam), "families %s" % fam)
    check(g.common_features(fw, fc)[0] == [], "no one conjunction for two families")
    en = g.enriched(fw, fc)
    check("PGRA1" in en and "MI16x16x1" not in en, "enriched %s" % en)
    # the pin: not a near twin of a failing kernel, without the enriched major parameters, the default when its
    # key never failed
    ka, kb = ("GemmTunableOp_BFloat16_NT", "nt_1_2_3_ld"), ("GemmTunableOp_BFloat16_NN", "nn_1_2_3_ld")
    WEIGHT_PGR = g.WEIGHT.get("PGRA")
    g.WEIGHT["PGRA"] = g.WEIGHT["PGRB"] = 6          # make the toy option a major parameter
    rows = [dict(key=ka, sol=1, default=True, kernel=fw[0], verdict="WRONG", rel=0.003),
            dict(key=ka, sol=2, default=False, kernel=fw[0].replace("_SN_", "_SN_NTA4_"), verdict="CLEAN", rel=0.003),
            dict(key=ka, sol=3, default=False, kernel=fc[0], verdict="CLEAN", rel=0.003),
            dict(key=ka, sol=4, default=False, kernel=fc[2], verdict="CLEAN", rel=0.003),
            dict(key=kb, sol=7, default=True, kernel=fc[3], verdict="CLEAN", rel=0.003),
            dict(key=kb, sol=8, default=False, kernel=fc[4], verdict="CLEAN", rel=0.003)]

    class A:
        nondet = "report"
    sw = g.Sweep.__new__(g.Sweep)
    sw.a = A()
    gr = sw.group(rows, [ka, kb], {1: fw[0], 7: fc[3]}, {ka: 1, kb: 7})
    pins = {k: r["sol"] for k, r in gr["pins"]}
    check(pins == {ka: 4, kb: 7}, "pins: no twin (2), no enriched option (3), the default of a clean key (%s)" % pins)
    if WEIGHT_PGR is None:
        g.WEIGHT.pop("PGRA")
        g.WEIGHT.pop("PGRB")
    # -- replay output --
    r = g.parse_replay(REPLAY)
    check(r["verdict"] == "WRONG" and r["bad"] == 2 and r["digest"]["grad.weight"] == "cccc", "replay parsed")
    kv = g.key_view(r, {"grad.weight"})
    check(kv == (2, 10, 2, 0.0031), "the key's view %s" % (kv,))
    check(g.key_view(r, {"out"}) == (0, 10, 0, 0.0029), "another key: none of grad.weight's bad iterations")
    check(g.key_view(r, {"grad_in0"})[2] == 1, "nondeterminism below the floor counted")
    check(g.key_view(r, {"nothing"}) is None, "no such result")
    p = g.power(14, 200, 300)
    check(p is not None and p > 0.99, "power at 7%% over 300 (%s)" % p)
    check(g.power(0, 200, 300) is None, "no power without a stock fault")
    # -- --help without torch --
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "torch.py"), "w") as f:
            f.write("raise ImportError('torch imported by --help')\n")
        env = dict(os.environ, PYTHONPATH=d)
        pr = subprocess.run([sys.executable, os.path.join(SCRIPTS, "gemm_solution_sweep.py"), "--help"], env=env,
                            capture_output=True, text=True)
        check(pr.returncode == 0 and "SOLSWEEP_RESULT" in pr.stdout, "--help without torch: %s" % pr.stderr[-200:])
    print("SOLSWEEP_TEST=%s %d %d" % ("PASS" if not N[1] else "FAIL", N[0], N[1]))
    return 1 if N[1] else 0


if __name__ == "__main__":
    sys.exit(main())
