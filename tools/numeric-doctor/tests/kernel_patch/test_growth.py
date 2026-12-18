"""Growth mutators on multi-kernel code objects (no GPU, no ROCm needed).

    python3 tests/kernel_patch/test_growth.py [<artifacts root>]

1. find_pcrel decodes the three s_getpc_b64 displacement shapes, the run-time-direction
   one included (both literal signs).
2. relocate_region `prefixes`: an s_barrier in front of a backward branch and in front of
   an s_getpc_b64 long jump -- both still land after the move, and a jump to a prefixed
   instruction lands on its prefix.
3. select_back_jump: backward SOPP branches and backward long jumps, minus the ones a
   barrier already guards.
4. relocate_out_of_line on a synthetic two-kernel ELF: the grown kernel A goes after the
   last kernel, A's descriptor and symbols follow it, kernel B / its descriptor / its
   symbols stay byte-identical, .dynamic and the segments after .text slide by a
   page-aligned amount, the old body is s_trap; refusals (relocations, a descriptor that
   does not name the kernel).
5. Optional: a real hipBLASLt Tensile library extracted into an investigation's
   artifacts (not in git; SKIP when missing or without LLVM tools): a growth mutator
   through OverlayCache, read back with llvm-objdump, and a byte diff of the rebuilt
   device ELF limited to the header fields, the moved FUNC symbol and the descriptor.
Last line: GROWTH_TESTS=PASS|FAIL <checks> <failed> skipped=<n>.
"""
import glob
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import kernel_patch as kp                     # noqa: E402
import replay_hipblaslt_log_with_nan as rnan  # noqa: E402

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "artifacts")
N, FAILS, SKIP = [0], [], [0]


def check(name, ok, detail=""):
    N[0] += 1
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  " + detail) if detail else ""))
    if not ok:
        FAILS.append(name)


def raises(fn):
    try:
        fn()
    except kp.PatchError as e:
        return str(e)
    return None


# ---- a synthetic kernel ---------------------------------------------------------------

def insn(addr, text, *words):
    line = "\t%s // %012X: %s" % (text, addr, " ".join("%08X" % w for w in words))
    return rnan.Insn(addr, 4 * len(words), text, line)


def sopp_branch(op, addr, target):
    simm = (target - (addr + 4)) // 4
    return 0xBF800000 | (op << 16) | (simm & 0xFFFF)


NOP, ENDPGM, BARRIER = 0xBF800000, 0xBF810000, 0xBF8A0000


def kernel_a(base=0x1500, nops=38):
    """Kernel A: a loop back edge (s_cbranch), a backward long jump (getpc/abs/sub), a
    run-time-direction long jump forward, s_nop filler, s_endpgm.  -> (insns, labels)."""
    out, a = [], base
    def put(text, *w):
        nonlocal a
        out.append(insn(a, text, *w))
        a += 4 * len(w)
    put("s_mov_b32 s0, 0", 0xBE800080)
    loop = a
    put("s_nop 0", NOP)
    put("s_cmp_eq_u32 s0, 0", 0xBF068000)
    put("s_cbranch_scc0 label_loop", sopp_branch(4, a, loop))          # back edge
    g1 = a
    lit1 = (-(g1 + 4 - loop) - 4) & 0xFFFFFFFF                          # backward long jump
    put("s_getpc_b64 s[4:5]", 0xBE841C00)
    put("s_add_i32 s6, 0x%x, 4" % lit1, 0x810684FF, lit1)
    put("s_abs_i32 s6, s6", 0xBE863006)
    put("s_sub_u32 s4, s4, s6", 0x80840604)
    put("s_subb_u32 s5, s5, 0", 0x82858005)
    put("s_setpc_b64 s[4:5]", 0xBE801D04)
    g2 = a                                                             # run-time direction
    put("s_getpc_b64 s[4:5]", 0xBE841C00)
    lit_at = len(out)
    put("s_add_i32 s6, 0x0, 4", 0x810684FF, 0)                          # literal fixed below
    put("s_cmp_ge_i32 s6, 0", 0xBF038006)
    put("s_cbranch_scc1 label_fwd", 0xBF850004)
    put("s_abs_i32 s6, s6", 0xBE863006)
    put("s_sub_u32 s4, s4, s6", 0x80840604)
    put("s_subb_u32 s5, s5, 0", 0x82858005)
    put("s_setpc_b64 s[4:5]", 0xBE801D04)
    fwd = a
    put("s_add_u32 s4, s4, s6", 0x80040604)
    put("s_addc_u32 s5, s5, 0", 0x82058005)
    put("s_setpc_b64 s[4:5]", 0xBE801D04)
    guarded = a
    put("s_barrier", BARRIER)                                          # a guarded back edge
    put("s_branch label_loop", sopp_branch(2, a, loop))
    for _ in range(nops):
        put("s_nop 0", NOP)
    end = a
    put("s_endpgm", ENDPGM)
    lit2 = (end - (g2 + 4) - 4) & 0xFFFFFFFF
    i = out[lit_at]
    out[lit_at] = insn(i.addr, "s_add_i32 s6, 0x%x, 4" % lit2, 0x810684FF, lit2)
    assert fwd == out[lit_at].addr + 8 + 24
    return out, dict(loop=loop, g1=g1, g2=g2, end=end, guarded=guarded + 4)


def words_of(insns):
    return b"".join(kp.enc_bytes(i) for i in insns)


# ---- 1. find_pcrel ----------------------------------------------------------------------

A, L = kernel_a()
idx = {i.addr: k for k, i in enumerate(A)}
p1 = kp.find_pcrel(A, idx[L["g1"]])
check("pcrel backward abs/sub", p1.target == L["loop"] and not p1.deferred,
      "-> 0x%X" % p1.target)
p2 = kp.find_pcrel(A, idx[L["g2"]])
check("pcrel run-time direction, forward literal", p2.target == L["end"] and p2.deferred,
      "-> 0x%X" % p2.target)
# the same shape with a negative literal resolves backwards
neg = list(A)
k = idx[L["g2"]] + 1
lit = (L["loop"] - (L["g2"] + 4) - 4) & 0xFFFFFFFF
neg[k] = insn(A[k].addr, "s_add_i32 s6, 0x%x, 4" % lit, 0x810684FF, lit)
check("pcrel run-time direction, backward literal",
      kp.find_pcrel(neg, idx[L["g2"]]).target == L["loop"])

# ---- 2. relocate_region with prefixes ----------------------------------------------------

bar = struct.pack("<I", BARRIER)
start, stop = A[0].addr, 0x1700                            # 256 bytes of padding
code_end = A[-1].addr + 4
tail = b"\0" * (stop - code_end)
pre = {idx[L["g1"] - 4]: bar, idx[L["g1"]]: bar}           # the back edge and the long jump
blob, new_addr = kp.relocate_region(A, start, stop, tail, {}, "gfx950", grow_ok=True,
                                    prefixes=pre)
check("prefix relocation keeps the padding budget", len(blob) == stop - start,
      "%d bytes" % len(blob))
# decode the moved back edge: it sits 4 bytes after its prefix
be_new = new_addr[L["g1"] - 4] + 4
w = struct.unpack_from("<I", blob, be_new - start)[0]
check("prefixed back edge still lands on the loop head",
      be_new + 4 + 4 * kp._s16(w & 0xFFFF) == new_addr[L["loop"]])
check("prefix bytes in front of the back edge", blob[be_new - 4 - start:be_new - start] == bar)
g_new = new_addr[L["g1"]] + 4
litw = kp._s32(struct.unpack_from("<I", blob, g_new + 4 - start + 4)[0])
check("prefixed s_getpc_b64 sequence still lands on the loop head",
      (g_new + 4) - abs(litw + 4) == new_addr[L["loop"]])
check("a jump to a prefixed instruction lands on its prefix",
      new_addr[L["g1"]] == be_new + 4 and blob[g_new - 4 - start:g_new - start] == bar)
# growth past the padding: returned longer, and refused without grow_ok
small_tail = b""
A2, L2 = kernel_a(nops=0)
stop2 = A2[-1].addr + 4
idx2 = {i.addr: k for k, i in enumerate(A2)}
pre2 = {idx2[L2["g1"] - 4]: bar}
check("growth past the padding refused without grow_ok",
      raises(lambda: kp.relocate_region(A2, A2[0].addr, stop2, small_tail, {}, "gfx950",
                                        prefixes=pre2)) is not None)
g2blob, g2map = kp.relocate_region(A2, A2[0].addr, stop2, small_tail, {}, "gfx950",
                                   grow_ok=True, prefixes=pre2)
check("growth with grow_ok comes back longer", len(g2blob) == stop2 - A2[0].addr + 4)

# ---- 3. select_back_jump ------------------------------------------------------------------

sites = kp.select_back_jump(A, "gfx950", {})
got = [s.addr for s in sites]
check("back_jump sites: back edge + backward long jump, guarded one skipped",
      got == [L["g1"] - 4, L["g1"]], " ".join("0x%X" % a for a in got))
check("back_jump skips a forward run-time-direction jump", L["g2"] not in got)

# ---- 4. relocate_out_of_line on a synthetic two-kernel ELF --------------------------------

SYM = struct.Struct("<IBBHQQ")


def build_elf(a_insns, a_stop, b_words, relocs=False, bad_kd=False):
    """ELF64 like a Tensile library slice: R segment (.dynsym .dynstr .rodata), RX
    (.text: kernel A then kernel B), RW (.dynamic), then .symtab .strtab .shstrtab."""
    shstr = b"\0.dynsym\0.dynstr\0.rodata\0.text\0.dynamic\0.symtab\0.strtab\0.shstrtab\0.rela.dyn\0"
    def sh(n):
        return shstr.index(n.encode() + b"\0")
    dynstr = b"\0kernA\0kernA.kd\0kernB\0kernB.kd\0"
    strtab = dynstr + b"labA\0labB\0_DYNAMIC\0BufferLimit\0"
    def st(n, tab):
        return tab.index(n.encode() + b"\0")
    a_base, b_base = a_insns[0].addr, a_stop
    a_code = words_of(a_insns)
    text = a_code + struct.pack("<I", NOP) * ((a_stop - a_base - len(a_code)) // 4) \
        + b"".join(struct.pack("<I", w) for w in b_words)
    t_off, t_addr = a_base - 0x1000, a_base
    rod_off = 0x400
    kd = bytearray(128)
    struct.pack_into("<q", kd, 16, a_base - rod_off + (8 if bad_kd else 0))
    struct.pack_into("<q", kd, 64 + 16, b_base - (rod_off + 64))
    dyn_off = t_off + len(text)
    dyn_off = (dyn_off + 7) // 8 * 8
    dyn_addr = dyn_off + 0x2000                     # next page, congruent
    dynsym_off = 0x200
    dsyms = [SYM.pack(0, 0, 0, 0, 0, 0),
             SYM.pack(st("kernA", dynstr), 0x12, 3, 4, a_base, 0),
             SYM.pack(st("kernA.kd", dynstr), 0x11, 3, 3, rod_off, 64),
             SYM.pack(st("kernB", dynstr), 0x12, 3, 4, b_base, 0),
             SYM.pack(st("kernB.kd", dynstr), 0x11, 3, 3, rod_off + 64, 64)]
    dynsym = b"".join(dsyms)
    dynstr_off = dynsym_off + len(dynsym)
    dynamic = struct.pack("<qQqQqQ", 6, dynsym_off, 5, dynstr_off, 0, 0)
    after = dyn_off + len(dynamic)
    syms = [SYM.pack(0, 0, 0, 0, 0, 0),
            SYM.pack(st("labA", strtab), 0, 0, 4, a_base + 8, 0),
            SYM.pack(st("labB", strtab), 0, 0, 4, b_base + 4, 0),
            SYM.pack(st("_DYNAMIC", strtab), 0, 0, 5, dyn_addr, 0),
            SYM.pack(st("BufferLimit", strtab), 0, 0, 0xFFF1, 0xFFFFFFFF, 0)] + dsyms[1:]
    symtab = b"".join(syms)
    rela = struct.pack("<QQq", 0, 0, 0) if relocs else b""
    symtab_off = after
    strtab_off = symtab_off + len(symtab)
    rela_off = strtab_off + len(strtab)
    shstr_off = rela_off + len(rela)
    shoff = (shstr_off + len(shstr) + 7) // 8 * 8
    secs = [(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (sh(".dynsym"), 11, 2, dynsym_off, dynsym_off, len(dynsym), 2, 1, 8, 24),
            (sh(".dynstr"), 3, 2, dynstr_off, dynstr_off, len(dynstr), 0, 0, 1, 0),
            (sh(".rodata"), 1, 2, rod_off, rod_off, len(kd), 0, 0, 64, 0),
            (sh(".text"), 1, 6, t_addr, t_off, len(text), 0, 0, 256, 0),
            (sh(".dynamic"), 6, 3, dyn_addr, dyn_off, len(dynamic), 2, 0, 8, 16),
            (sh(".symtab"), 2, 0, 0, symtab_off, len(symtab), 7, 1, 8, 24),
            (sh(".strtab"), 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0),
            (sh(".rela.dyn"), 4, 2, 0, rela_off, len(rela), 1, 0, 8, 24),
            (sh(".shstrtab"), 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)]
    ph = [(1, 4, 0, 0, rod_off + len(kd), 0x1000),
          (1, 5, t_off, t_addr, len(text), 0x1000),
          (1, 6, dyn_off, dyn_addr, len(dynamic), 0x1000),
          (2, 6, dyn_off, dyn_addr, len(dynamic), 8)]
    eh = bytearray(64)
    eh[:4] = b"\x7fELF"
    eh[4], eh[5], eh[6] = 2, 1, 1
    struct.pack_into("<HHIQQQIHHHHHH", eh, 16, 3, 224, 1, 0, 64, shoff, 0, 64, 56,
                     len(ph), 64, len(secs), len(secs) - 1)
    out = bytearray(shoff + 64 * len(secs))
    out[:64] = eh
    for k, (typ, flags, off, va, sz, al) in enumerate(ph):
        struct.pack_into("<IIQQQQQQ", out, 64 + 56 * k, typ, flags, off, va, va, sz, sz, al)
    for off, data in ((dynsym_off, dynsym), (dynstr_off, dynstr), (rod_off, kd),
                      (t_off, text), (dyn_off, dynamic), (symtab_off, symtab),
                      (strtab_off, strtab), (rela_off, rela), (shstr_off, shstr)):
        out[off:off + len(data)] = data
    for k, s in enumerate(secs):
        struct.pack_into("<IIQQQQIIQQ", out, shoff + 64 * k, *s)
    return bytes(out), text


def symbols(blob):
    secs = kp._elf64_shdrs(blob)
    out = {}
    for s in secs:
        if s["type"] not in (2, 11):
            continue
        strtab = secs[s["link"]]
        for k in range(s["size"] // 24):
            nm, _i, _o, shndx, val, _sz = SYM.unpack_from(blob, s["off"] + 24 * k)
            if nm:
                out[(s.get("name"), kp._sym_name(blob, strtab, nm).decode())] = val
    return out


B_WORDS = [NOP, sopp_branch(4, 0x1604, 0x1600), ENDPGM] + [NOP] * 5
A3, L3 = kernel_a(nops=37)                         # code ends 4 bytes before 0x1600
a_stop = 0x1600
elf, text = build_elf(A3, a_stop, B_WORDS)
idx3 = {i.addr: k for k, i in enumerate(A3)}
code_end3 = A3[-1].addr + 4
pre3 = {idx3[s.addr]: bar for s in kp.select_back_jump(A3, "gfx950", {})}
region, nmap = kp.relocate_region(A3, A3[0].addr, a_stop, elf[a_stop - 0x1000 - (a_stop - code_end3):
                                                             a_stop - 0x1000],
                                  {}, "gfx950", grow_ok=True, prefixes=pre3)
check("synthetic kernel A grows past its padding", len(region) > a_stop - A3[0].addr,
      "%d > %d" % (len(region), a_stop - A3[0].addr))
out, lo = kp.relocate_out_of_line(elf, "kernA", A3[0].addr, a_stop, code_end3, region, nmap)
before, after = symbols(elf), symbols(out)
t_end = A3[0].addr + len(text)
check("moved kernel placed 256-aligned after the last kernel", lo % 256 == 0 and lo >= t_end,
      "0x%X" % lo)
secs = kp._elf64_shdrs(out)
tx = secs[4]
check("moved kernel bytes at its new address",
      out[lo - tx["addr"] + tx["off"]:lo - tx["addr"] + tx["off"] + len(region)] == region)
kd_a = struct.unpack_from("<q", out, 0x400 + 16)[0] + 0x400
kd_b = struct.unpack_from("<q", out, 0x440 + 16)[0] + 0x440
check("kernel A descriptor names the moved copy", kd_a == lo)
check("kernel B descriptor untouched", kd_b == a_stop and out[0x440:0x480] == elf[0x440:0x480])
b_off = a_stop - 0x1000
check("kernel B bytes identical at the same address",
      out[b_off:b_off + 4 * len(B_WORDS)] == elf[b_off:b_off + 4 * len(B_WORDS)])
check("kernel A FUNC moved in .symtab and .dynsym",
      after[(".symtab", "kernA")] == lo and after[(".dynsym", "kernA")] == lo)
check("kernel A label moved with its code",
      after[(".symtab", "labA")] == lo + nmap[A3[0].addr + 8] - A3[0].addr)
check("kernel B symbols unchanged",
      all(after[k] == before[k] for k in before if k[1] in ("kernB", "labB", "kernB.kd")))
shift = after[(".symtab", "_DYNAMIC")] - before[(".symtab", "_DYNAMIC")]
check("_DYNAMIC slid by a page multiple", shift > 0 and shift % 0x1000 == 0, "%#x" % shift)
check("ABS symbol untouched", after[(".symtab", "BufferLimit")] == 0xFFFFFFFF)
dyn = secs[5]
check(".dynamic moved, its pointers (before .text) unchanged",
      dyn["addr"] == before[(".symtab", "_DYNAMIC")] + shift
      and out[dyn["off"]:dyn["off"] + dyn["size"]] == elf[kp._elf64_shdrs(elf)[5]["off"]:
                                                          kp._elf64_shdrs(elf)[5]["off"] + dyn["size"]])
ph = kp._elf64_phdrs(out)
check("PT_LOAD/PT_DYNAMIC follow .dynamic, congruent",
      ph[2][3] == dyn["addr"] and ph[2][2] == dyn["off"] and ph[3][3] == dyn["addr"]
      and (ph[2][3] - ph[2][2]) % 0x1000 == 0)
check(".text PT_LOAD covers the moved kernel",
      ph[1][3] + ph[1][4] == lo + len(region) == tx["addr"] + tx["size"])
o0 = A3[0].addr - 0x1000
check("old body is s_trap", set(struct.unpack_from("<%dI" % ((code_end3 - A3[0].addr) // 4),
                                                    out, o0)) == {0xBF920002})
# the moved copy's back edge, decoded at its NEW address, lands inside the copy
be = lo + nmap[L3["g1"] - 4] - A3[0].addr + 4
w = struct.unpack_from("<I", out, be - tx["addr"] + tx["off"])[0]
check("moved copy's back edge lands on the moved loop head",
      be + 4 + 4 * kp._s16(w & 0xFFFF) == lo + nmap[L3["loop"]] - A3[0].addr)
check("refuses an object with relocations",
      raises(lambda: kp.relocate_out_of_line(build_elf(A3, a_stop, B_WORDS, relocs=True)[0],
                                             "kernA", A3[0].addr, a_stop, code_end3,
                                             region, nmap)) is not None)
check("refuses a descriptor that does not name the kernel",
      raises(lambda: kp.relocate_out_of_line(build_elf(A3, a_stop, B_WORDS, bad_kd=True)[0],
                                             "kernA", A3[0].addr, a_stop, code_end3,
                                             region, nmap)) is not None)

# ---- 5. a real Tensile library (optional) ---------------------------------------------------

real = sorted(glob.glob(os.path.join(ROOT, "*conv-growth*", "extract")))
tools = real and os.path.isdir(os.path.join(real[-1], "llvm"))
if not real or not tools:
    print("SKIP  real Tensile library  (no <artifacts>/*conv-growth*/extract with llvm/)")
    SKIP[0] += 1
else:
    ex = real[-1]
    os.environ["PATH"] = os.path.join(ex, "llvm") + os.pathsep + os.environ.get("PATH", "")
    os.environ["LD_LIBRARY_PATH"] = os.path.join(ex, "llvm") + os.pathsep + \
        os.environ.get("LD_LIBRARY_PATH", "")
    names = dict(l.split()[1:3] for l in open(os.path.join(ex, "names.txt"))
                 if l.startswith("SOL ") and "ERR" not in l)
    import kernel_mutations as km
    work = tempfile.mkdtemp(prefix="growth_test_", dir=ex)     # ~1 GB of copies: not /tmp
    t = kp.PatchTarget(names["11905"], os.path.join(ex, "lib"), "gfx950", work)
    cache = kp.OverlayCache(t, os.path.join(work, "ov"))
    m = km.kernel_mutations(km.MutationSpec.from_target(t), only=["sbarrier_backjump"])[0]
    s7 = t.select(m.selector, m.opts)
    patch = t.offsets_for(s7, m.payload)
    check("real: sbarrier_backjump is a GrowthPatch", isinstance(patch, kp.GrowthPatch),
          "%d sites" % len(s7))
    cache.apply(patch)
    back = cache.disassemble()
    want = []
    pre_i = {s.index for s in s7}
    for k, x in enumerate(t.insns):
        if k in pre_i:
            want.append("s_barrier")
        want.append(x.mnemonic)
    check("real: read-back = original stream + the barriers",
          [x.mnemonic for x in back] == want, "%d -> %d instructions" % (len(t.insns), len(back)))
    elf2, _d, _ts = rnan.unbundle_device(cache.dst, "gfx950", tempfile.mkdtemp(dir=work))
    a_ = open(t.elf, "rb").read()
    b_ = open(elf2, "rb").read()
    so = t.file_offset(t.start)
    eo = t.file_offset(t.insns[-1].addr + t.insns[-1].size)
    tsec = [s for s in kp._elf64_shdrs(a_) if s.get("name") == ".text"][0]
    tend = tsec["off"] + tsec["size"]
    # every byte up to the end of the original .text, outside the moved kernel, is the
    # same except: e_shoff, program header fields, the moved FUNC in .dynsym, the
    # descriptor's entry offset
    diff, k = [], 0
    step = 1 << 20
    for o in range(0, tend, step):
        if a_[o:o + step] != b_[o:o + step]:
            for j in range(o, min(o + step, tend)):
                if (j < so or j >= eo) and a_[j] != b_[j]:
                    diff.append(j)
    groups = []
    for j in diff:
        if groups and j - groups[-1][1] <= 8:
            groups[-1][1] = j
        else:
            groups.append([j, j])
    phend = 64 + 56 * struct.unpack_from("<H", a_, 0x38)[0]
    outside = [g for g in groups if not (g[1] < phend)]
    check("real: outside the headers only 2 small edits (moved FUNC, descriptor)",
          len(outside) == 2 and all(g[1] - g[0] < 8 for g in outside),
          " ".join("%#x-%#x" % tuple(g) for g in groups))
    import shutil
    shutil.rmtree(work, ignore_errors=True)

print("GROWTH_TESTS=%s %d %d skipped=%d" % ("PASS" if not FAILS else "FAIL", N[0], len(FAILS),
                                            SKIP[0]))
sys.exit(1 if FAILS else 0)
