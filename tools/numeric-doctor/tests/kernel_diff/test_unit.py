"""kernel_diff.py's parsing, instruction classes, histogram diff, lead and pairing on synthetic listings (CPU only).

    python3 tests/kernel_diff/test_unit.py

Also builds two fake side dirs (a Triton cache with .amdgcn / .json, an Inductor kernel file, a profiler trace) and
runs the analysis on them end to end. Last line: KERNEL_DIFF_UNIT=PASS|FAIL <n> <failed>.
"""
import contextlib
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import kernel_diff as kd  # noqa: E402

FAILS, N = [], [0]


def check(name, ok, why=""):
    N[0] += 1
    print("%-34s %s  %s" % (name, "ok  " if ok else "FAIL", why), flush=True)
    if not ok:
        FAILS.append(name)


# a Triton .amdgcn (assembler source) and an llvm-objdump listing of the "same" code
ASM_BAD = """\t.text
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\ttriton_k
triton_k:                               ; @triton_k
; %bb.0:
\ts_load_dwordx4 s[4:7], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\tbuffer_load_dwordx2 v[2:3], v1, s[4:7], 0 offen
\ts_waitcnt vmcnt(0)
\tv_pk_mul_f32 v[4:5], v[2:3], v[6:7] op_sel_hi:[1,0]
\tv_pk_fma_f32 v[8:9], v[4:5], v[2:3], v[8:9]
\tds_write_b64 v1, v[8:9] offset:4096
\ts_waitcnt lgkmcnt(0)
\ts_barrier
\tbuffer_store_dwordx2 v[8:9], v1, s[4:7], 0 offen offset:16
\ts_endpgm
\t.amdhsa_group_segment_fixed_size 8192
\t.amdhsa_next_free_vgpr 32
"""
ASM_GOOD = ASM_BAD.replace("\tv_pk_mul_f32 v[4:5], v[2:3], v[6:7] op_sel_hi:[1,0]\n",
                           "\tv_mul_f32_e32 v4, v2, v6\n\tv_mul_f32_e32 v5, v3, v6\n").replace(
    "group_segment_fixed_size 8192", "group_segment_fixed_size 4096")
OBJDUMP = """
/tmp/x.elf:\tfile format elf64-amdgpu

Disassembly of section .text:

0000000000001900 <Cijk_Foo>:
\ts_load_dwordx4 s[4:7], s[0:1], 0x0                         // 000000001900: C00A0100 00000000
\tds_read_b128 v[10:13], v1 offset:512                       // 000000001908: D9FE0200 0A000001
\ts_waitcnt lgkmcnt(3)                                       // 000000001910: BF8CC37F
\tv_mfma_f32_16x16x32_bf16 a[0:3], v[10:13], v[14:17], a[0:3] // 000000001914: D3B50000 04021D0A
\ts_barrier                                                  // 00000000191C: BF8A0000
\ts_endpgm                                                   // 000000001920: BF810000
"""


def t_parse():
    ins = kd.instructions(ASM_BAD.splitlines())
    names = [s.split()[0] for _, s in ins]
    check("parse: asm directives / labels skipped", names[0] == "s_load_dwordx4" and "triton_k:" not in names
          and not any(n.startswith(".") for n in names), str(names[:3]))
    check("parse: asm count", len(ins) == 11, str(len(ins)))
    od = kd.instructions(OBJDUMP.splitlines())
    check("parse: objdump encoding dropped", len(od) == 6 and "//" not in od[1][1] and "D9FE" not in od[1][1],
          str(od[:2]))


def t_classes():
    c = kd.insn_class
    check("class: op_sel_hi kept", c("v_pk_mul_f32 v[4:5], v[2:3], v[6:7] op_sel_hi:[1,0]")
          == "v_pk_mul_f32+op_sel_hi:[1,0]", c("v_pk_mul_f32 v[4:5], v[2:3], v[6:7] op_sel_hi:[1,0]"))
    check("class: registers dropped", c("v_pk_fma_f32 v[8:9], v[4:5], v[2:3], v[8:9]") == "v_pk_fma_f32")
    check("class: store offset width", c("buffer_store_dwordx2 v[8:9], v1, s[4:7], 0 offen offset:16")
          == "buffer_store_dwordx2+offen+off<=8b", c("buffer_store_dwordx2 v[8:9], v1, s[4:7], 0 offen offset:16"))
    check("class: ds offset 4096 is 13 bits", c("ds_write_b64 v1, v[8:9] offset:4096") == "ds_write_b64+off<=13b")
    check("class: no offset", c("global_store_dword v[0:1], v2, off") == "global_store_dword+off0",
          c("global_store_dword v[0:1], v2, off"))
    check("class: waitcnt zero vs n", c("s_waitcnt vmcnt(0) lgkmcnt(3)") == "s_waitcnt+vmcnt(0)+lgkmcnt(n)",
          c("s_waitcnt vmcnt(0) lgkmcnt(3)"))
    check("class: cache bits", c("global_load_dword v1, v[2:3], off sc0 sc1") == "global_load_dword+sc0+sc1+off0",
          c("global_load_dword v1, v[2:3], off sc0 sc1"))
    check("class: dpp", c("v_add_f32_dpp v1, v2, v3 row_shr:1 row_mask:0xf") == "v_add_f32_dpp+dpp")
    cats = {k: kd.category(k) for k in ("v_pk_mul_f32+op_sel_hi:[1,0]", "v_pk_add_f16", "v_mfma_f32_16x16x32_bf16",
                                        "ds_read_b128+off<=12b", "ds_write_b64", "s_barrier", "s_waitcnt+vmcnt(0)",
                                        "buffer_store_dword+offen+off0", "v_mul_f32_e32", "v_cvt_f32_bf16",
                                        "s_add_u32", "v_exp_f32_e32", "buffer_load_dword+offen+lds+off0",
                                        "v_readlane_b32")}
    want = ["valu_packed_f32", "valu_packed_16", "mfma", "lds_load", "lds_store", "barrier", "wait", "buffer_store",
            "valu_f32", "valu_cvt", "salu", "valu_trans", "lds_dma", "valu_lane_move"]
    check("category", list(cats.values()) == want, str(cats))


def t_diff_lead():
    ha = kd.histogram(kd.instructions(ASM_BAD.splitlines()))
    hb = kd.histogram(kd.instructions(ASM_GOOD.splitlines()))
    oa, ob = kd.diff_hist(ha, hb)
    check("diff: only_a", oa == [("v_pk_mul_f32+op_sel_hi:[1,0]", 1, True)], str(oa))
    check("diff: only_b", ob == [("v_mul_f32_e32", 2, True)], str(ob))
    lc, why, _ = kd.lead(oa, ob, ha, hb)
    check("lead: the bad-only class", lc == "v_pk_mul_f32+op_sel_hi:[1,0]" and "never occurs" in why, "%s %s" % (lc, why))
    # a barrier only the good build has beats a scalar class only the bad build has
    hb2 = dict(ha)
    ha2 = {k: v for k, v in ha.items() if k != "s_barrier"}
    ha2["s_add_u32"] = 1
    oa2, ob2 = kd.diff_hist(ha2, hb2)
    lc2, _, _ = kd.lead(oa2, ob2, ha2, hb2)
    check("lead: missing barrier", lc2 == "missing:s_barrier", str(lc2))
    # only count differences: the largest weighted excess
    ha3 = dict(ha)
    ha3["v_pk_fma_f32"] = 9
    oa3, ob3 = kd.diff_hist(ha3, ha)
    lc3, why3, _ = kd.lead(oa3, ob3, ha3, ha)
    check("lead: excess only", lc3 == "v_pk_fma_f32" and "more frequent" in why3, "%s %s" % (lc3, why3))
    # a class new only by a cache hint ranks below one whose operation / data path is new
    hx = {"buffer_store_short+offen+off0": 50, "buffer_load_dwordx4+offen+lds+off0": 4, "s_barrier": 1}
    hy = {"buffer_store_short+nt+offen+off0": 50, "buffer_load_dwordx4+offen+off0": 4, "s_barrier": 1}
    ox, oy = kd.diff_hist(hx, hy)
    lx, wx, _ = kd.lead(ox, oy, hx, hy)
    check("lead: data path beats cache hint", lx == "buffer_load_dwordx4+offen+lds+off0" and "never" in wx,
          "%s %s %s" % (lx, wx, ox))
    check("sem key", kd.sem_key("buffer_store_short+nt+offen+off0") == "buffer_store_short"
          and kd.sem_key("s_waitcnt+vmcnt(0)") == "s_waitcnt"
          and kd.sem_key("v_pk_mul_f32+op_sel_hi:[1,0]") == "v_pk_mul_f32+op_sel_hi:[1,0]")
    long_name = "Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x64x32_MI16x16x1_SN_LDSB0_AFC0_AG1_" + "X1_" * 40
    sn = kd.short(long_name)
    check("short name", sn.startswith("Cijk_Ailk_Bljk_MT256x64x32_MI16x16x1_LDSB0~") and len(sn) < 70
          and kd.short("triton_k") == "triton_k", sn)
    check("fmt rows", kd.fmt_rows(oa) == "v_pk_mul_f32+op_sel_hi:[1,0]:!+1", kd.fmt_rows(oa))
    lines = ASM_BAD.splitlines()
    cx = kd.contexts(lines, kd.instructions(lines), "v_pk_mul_f32+op_sel_hi:[1,0]", around=2)
    check("context", len(cx) == 1 and cx[0][2].startswith("v_pk_mul_f32") and len(cx[0][1]) == 2
          and cx[0][3][0].startswith("v_pk_fma_f32"), str(cx))
    check("seq diff hunks", kd.seq_diff(kd.instructions(ASM_BAD.splitlines()),
                                        kd.instructions(ASM_GOOD.splitlines())) == 1)
    check("asm config", kd.asm_config(ASM_BAD) == {"group_segment_fixed_size": "8192", "next_free_vgpr": "32"},
          str(kd.asm_config(ASM_BAD)))
    check("config diff", kd.config_diff({"num_warps": 2, "x": 1}, {"num_warps": 4, "x": 1}) == "num_warps:2->4")


def t_pairing():
    h = {"k1": {"a": 5, "b": 1}, "k2": {"a": 1, "c": 7}, "k3": {"a": 5, "b": 2}, "k4": {"a": 1, "c": 6}}
    ra = [{"id": "k1"}, {"id": "k2"}]
    rb = [{"id": "k4"}, {"id": "k3"}]
    pairs, ua, ub = kd.pair_by_distance(ra, rb, lambda r: h[r["id"]])
    got = sorted((x["id"], y["id"]) for x, y in pairs)
    check("pair: by histogram distance", got == [("k1", "k3"), ("k2", "k4")] and not ua and not ub, str(got))
    la = [{"name": "Cijk_A_MT256x64x32_SK3", "op": "aten::mm", "dims": "[[64, 8], [8, 4]]"},
          {"name": "elementwise_k", "op": "aten::add", "dims": "x"},
          {"name": "Cijk_B_MT256x64x32_SK3", "op": "aten::mm", "dims": "[[8, 64], [64, 4]]"}]
    lb = [{"name": "Cijk_A_MT64x64x256_SK0", "op": "aten::mm", "dims": "[[64, 8], [8, 4]]"},
          {"name": "elementwise_k", "op": "aten::add", "dims": "x"},
          {"name": "Cijk_B_MT256x64x32_SK3", "op": "aten::mm", "dims": "[[8, 64], [64, 4]]"}]
    lp, lua, lub = kd.pair_library(la, lb)
    check("pair: library by op+dims, same name dropped",
          [(x["name"], y["name"]) for x, y in lp] == [("Cijk_A_MT256x64x32_SK3", "Cijk_A_MT64x64x256_SK0")]
          and not lua and not lub, str(lp))
    check("name tokens", kd.name_tokens_diff("Cijk_A_MT256x64x32_SK3", "Cijk_A_MT64x64x256_SK0")
          == "-MT256x64x32,-SK3,+MT64x64x256,+SK0")
    check("parse env", kd.parse_env("A=1 'B=x y'") == {"A": "1", "B": "x y"} and kd.parse_env("") == {})


def t_trace():
    tr = {"traceEvents": [
        {"cat": "cpu_op", "name": "aten::mm", "ts": 1, "args": {"External id": 7, "Input Dims": [[4, 8], [8, 2]]}},
        {"cat": "kernel", "name": "Cijk_X", "ts": 5, "args": {"External id": 7, "grid": [4, 1, 1],
                                                                 "block": [256, 1, 1], "shared memory": 0}},
        {"cat": "kernel", "name": "triton_tem_fused_0", "ts": 3, "args": {"External id": 9, "grid": [8, 1, 1],
                                                                             "block": [128, 1, 1]}}]}
    ks = kd.trace_kernels(tr)
    check("trace: launch order + op", [k["name"] for k in ks] == ["triton_tem_fused_0", "Cijk_X"]
          and ks[1]["op"] == "aten::mm" and ks[1]["grid"] == [4, 1, 1], str(ks))


SRC = '''
import triton

@triton_heuristics.template(
    num_stages=1,
    num_warps=%d,
)
@triton.jit
def triton_tem_fused_0(arg_Q, out_ptr0):
    BLOCK_M : tl.constexpr = %d
    x = tl.load(arg_Q)
'''


def fake_side(d, asm, warps, block, verdict):
    tri = os.path.join(d, "triton", "HASH%d" % warps)
    os.makedirs(tri)
    open(os.path.join(tri, "triton_tem_fused_0.amdgcn"), "w").write(asm)
    json.dump({"name": "triton_tem_fused_0", "num_warps": warps, "num_stages": 1, "shared": 4096},
              open(os.path.join(tri, "triton_tem_fused_0.json"), "w"))
    json.dump({"name": "x"}, open(os.path.join(tri, "__grp__triton_tem_fused_0.json"), "w"))
    ind = os.path.join(d, "inductor", "ab")
    os.makedirs(ind)
    open(os.path.join(ind, "cabc.py"), "w").write(SRC % (warps, block))
    json.dump({"env": "-", "verdict": verdict, "worst": 0.05 if verdict == "WRONG" else 0.003, "worst_result": "out",
               "arch": "gfx950", "launched": [{"name": "triton_tem_fused_0", "grid": [8, 1, 1],
                                               "block": [64 * warps, 1, 1], "smem": 0, "op": None, "dims": ""}]},
              open(os.path.join(d, "side.json"), "w"))


def t_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        da, db = os.path.join(t, "a"), os.path.join(t, "b")
        fake_side(da, ASM_BAD, 2, 64, "WRONG")
        fake_side(db, ASM_GOOD, 4, 32, "CLEAN")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            kd.analyze(da, db, t)
        out = buf.getvalue()
        last = out.strip().splitlines()[-1]
        check("e2e: result line", last.startswith("KERNEL_DIFF_RESULT=DIFFERS kernel=triton_tem_fused_0 "
                                                  "lead=v_pk_mul_f32+op_sel_hi:[1,0]"), last)
        pl = next((ln for ln in out.splitlines() if ln.startswith("KERNEL_DIFF pair=")), "")
        check("e2e: pair line config", "num_warps:2->4" in pl and "block:[128,1,1]->[256,1,1]" in pl and "BLOCK_M:64->32" in pl
              and "group_segment_fixed_size:8192->4096" in pl and "src_diff=4" in pl, pl)
        check("e2e: ctx line", any(ln.startswith("KERNEL_DIFF_CTX side=a") and ">> v_pk_mul_f32" in ln
                                   for ln in out.splitlines()))
        check("e2e: files", os.path.exists(os.path.join(t, "pair_0", "a.s")) and
              os.path.exists(os.path.join(t, "pair_0", "ops.diff")) and os.path.exists(os.path.join(t, "pair_0",
                                                                                                   "a.py")))
        # identical builds: SAME_CODE
        dc = os.path.join(t, "c")
        fake_side(dc, ASM_BAD, 2, 64, "WRONG")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            kd.analyze(da, dc, os.path.join(t, "same"))
        last = buf.getvalue().strip().splitlines()[-1]
        check("e2e: same code", last.startswith("KERNEL_DIFF_RESULT=SAME_CODE pairs=1"), last)


for f in (t_parse, t_classes, t_diff_lead, t_pairing, t_trace, t_end_to_end):
    try:
        f()
    except Exception as e:                                         # noqa: BLE001
        import traceback
        traceback.print_exc()
        check(f.__name__, False, repr(e))
print("KERNEL_DIFF_UNIT=%s %d %s" % ("FAIL" if FAILS else "PASS", N[0], ",".join(FAILS)))
sys.exit(1 if FAILS else 0)
