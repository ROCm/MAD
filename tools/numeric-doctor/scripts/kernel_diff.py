#!/usr/bin/env python3
"""Instruction-level diff of a module's GPU kernels between a bad and a fixing configuration (debug-numeric step 7).

    python3 scripts/kernel_diff.py <modcheck_<m>.pt> --a '<VAR=V ...: the bad config>' --b '<VAR=V ...: the good one>'
            [--a-set 'NAME=<python expr>'] [--b-set 'NAME=<python expr>'] [--dynamic] [--iters 3] [--out DIR]
    python3 scripts/kernel_diff.py --analyze <out>/a <out>/b      # re-read two dumps (no GPU; llvm tools for .hsaco)

A module capsule (the module probe's `modcheck_<m>.pt`) computes wrong in one configuration and right in another
(an environment variable, a compiler option, a hipBLASLt / TunableOp pin, a kernel option the model's code passes).
Which code did the fix change? This runs the capsule's call (forward + backward, through modcheck_replay's loading
path: model_src/, the run's argv, --dynamic) once per configuration, each in its own process with its own fresh
TRITON_CACHE_DIR and TORCHINDUCTOR_CACHE_DIR (every compiled kernel is built under that configuration and lands
there: .amdgcn, .hsaco, .json, the Inductor python), under torch.profiler (the kernel names launched, grid, block,
LDS bytes, the ATen op each library kernel ran for). Library kernels (hipBLASLt / Tensile) whose name changes between
the two are found in the library's code objects (gpu_objects.py) and disassembled by address range.

Kernels are paired across the two runs: compiled kernels by name (several of one name: the closest histograms),
library kernels by the op and shapes that launched them (a same-named pair is the same code object: not diffed).
Each pair is disassembled and its instructions classed: mnemonic + the modifiers that change semantics (op_sel /
op_sel_hi / neg, dpp / sdwa, cache bits, offen / idxen, the offset's width on memory ops, waitcnt's counters and
whether they wait for 0). Then per pair:

    KERNEL_DIFF pair=<a>|<b> only_a=<class:+n,...> only_b=<class:+n,...> config=<key:a->b,...> src_diff=<n lines>
    KERNEL_DIFF_CAT pair=<a> <category>=<a>-><b> ...      (the coarse classes that differ: packed fp32 VALU, MFMA,
                                                          LDS loads / stores, barriers, waits, buffer stores ...)
    KERNEL_DIFF_CTX side=a kernel=<a> class=<c> | <3 lines before> >> <the instruction> << <3 lines after>
    KERNEL_DIFF_SAME pair=<a>|<b> ...                     (the same instructions: the fix changed something else)
    KERNEL_DIFF_ONLY side=<a|b> kernel=<k> ...            (launched in one configuration only: no partner)
and per configuration `KERNEL_DIFF_SIDE side=<a|b> env=<..> verdict=<WRONG|CLEAN> worst=<rel> result=<r>
kernels=<n launched> compiled=<n>` (the capsule's own judge on --iters calls: the bad side should say WRONG).
Last line:
    KERNEL_DIFF_RESULT=DIFFERS kernel=<a> lead=<class> pairs_differ=<k>/<n> (heuristic)  |  SAME_CODE pairs=<n>
                       |  NO_KERNELS (nothing captured: see the side lines)

`only_a` = instruction classes more frequent in the bad build (`+n` = how many more; `!` marks a class the good
build never uses). `lead` is a HEURISTIC, not a proof: the class most specific to the bad side -- a class absent
from the good build, weighted toward arithmetic, memory, LDS, barrier and wait classes over scalar bookkeeping; a
barrier / wait class present only in the GOOD build is named as `lead=missing:<class>`. Read the KERNEL_DIFF_CTX
lines of the lead (what it computes, which registers feed the accumulator), then confirm it causally: the bad
kernel with that one instruction class rewritten (or the compiler option that removes it) on the capsule.
Every class change between two builds is listed; most are a consequence of the fix (register allocation,
scheduling), not the cause -- a lone class absent from one side is the strongest lead.

Files under --out (default <capsule dir>/kernel_diff): a/ and b/ (each side's caches, trace.json, side.json),
pair_<n>/<side>.s (each pair's disassembly), pair_<n>/ops.diff (the opcode-sequence diff), pair_<n>/<side>.py
(an Inductor kernel's source). Run in the model's image on one GPU: `nd submit --name kdiff --gpus 1 -- exec.sh --
'python3 $ND_REPO/scripts/kernel_diff.py <capsule> --a "" --b "VAR=1" --out $ND_ART/kdiff'`.
"""
import argparse
import collections
import difflib
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---- instruction classes --------------------------------------------------------------------------------------

_COMMENT = re.compile(r"\s*(//|;).*$")
_MOD_VAL = re.compile(r"\b(op_sel|op_sel_hi|neg_lo|neg_hi|byte_sel|dst_sel|src0_sel|src1_sel|dst_unused)\s*:\s*"
                      r"(\[[^\]]*\]|\w+)")
_DPP = re.compile(r"\b(quad_perm|row_shl|row_shr|row_ror|row_mirror|row_half_mirror|row_bcast|row_share|row_xmask|"
                  r"wave_shl|wave_shr|wave_rol|wave_ror|row_newbcast)\b")
_FLAGS = ("glc", "slc", "dlc", "nt", "sc0", "sc1", "offen", "idxen", "lds", "clamp", "addtid", "gds")
_OFFSET = re.compile(r"\boffset\s*:\s*(-?(?:0x[0-9a-fA-F]+|\d+))")
_WAIT = re.compile(r"\b(vmcnt|lgkmcnt|expcnt|vscnt)\s*\(\s*(\d+)\s*\)")
_MNEM = re.compile(r"^([a-z][a-z0-9_.]*)(?:\s|$)")

# coarse categories, first match wins
_CATS = [
    ("mfma", re.compile(r"^v_(mfma|smfmac|wmma|swmmac)")),
    ("valu_packed_f32", re.compile(r"^v_pk_\w*_f32")),
    ("valu_packed_16", re.compile(r"^v_pk_")),
    ("valu_dot", re.compile(r"^v_dot")),
    ("valu_trans", re.compile(r"^v_(exp|log|rcp|rsq|sqrt|sin|cos)_")),
    ("valu_cvt", re.compile(r"^v_cvt")),
    ("valu_lane_move", re.compile(r"^(v_readlane|v_writelane|v_readfirstlane)")),     # VGPR <-> SGPR bookkeeping
    ("valu_cross_lane", re.compile(r"^(v_permlane|ds_bpermute|ds_permute|ds_swizzle|v_mov_b32_dpp)")),
    ("valu_f32", re.compile(r"^v_\w*_f32")),
    ("valu_f16", re.compile(r"^v_\w*_(f16|bf16)")),
    ("valu_f64", re.compile(r"^v_\w*_f64")),
    ("valu_int", re.compile(r"^v_")),
    ("lds_load", re.compile(r"^ds_(read|load)")),
    ("lds_store", re.compile(r"^ds_(write|store)")),
    ("lds_other", re.compile(r"^ds_")),
    ("lds_dma", re.compile(r"^(buffer|global)_load\S*\+.*\blds\b")),                # global memory -> LDS directly
    ("buffer_load", re.compile(r"^buffer_(load|atomic)")),
    ("buffer_store", re.compile(r"^buffer_store")),
    ("buffer_other", re.compile(r"^buffer_")),
    ("global_load", re.compile(r"^(global|flat|scratch)_(load|atomic)")),
    ("global_store", re.compile(r"^(global|flat|scratch)_store")),
    ("smem", re.compile(r"^s_(load|buffer_load|store|dcache|scratch)")),
    ("barrier", re.compile(r"^s_barrier")),
    ("wait", re.compile(r"^s_wait")),
    ("branch", re.compile(r"^s_(cbranch|branch|setpc|swappc|getpc|endpgm)")),
    ("salu", re.compile(r"^s_")),
]
# how much a class of each category says about a numeric difference (the lead's weighting; a heuristic)
_WEIGHT = {"mfma": 3, "valu_packed_f32": 3, "valu_packed_16": 3, "valu_dot": 3, "valu_trans": 3, "valu_cvt": 2.5,
           "valu_cross_lane": 2.5, "valu_lane_move": 1, "valu_f32": 2, "valu_f16": 2, "valu_f64": 2, "valu_int": 1,
           "lds_dma": 3, "lds_load": 2.5, "lds_store": 2.5, "lds_other": 2, "buffer_load": 2, "buffer_store": 2.5,
           "buffer_other": 2, "global_load": 2, "global_store": 2.5, "smem": 1, "barrier": 3, "wait": 2.5,
           "branch": 0.5, "salu": 0.5, "other": 0.5}
_MISSING_LEADS = ("barrier", "wait")    # a class only the GOOD build has can be the bad one's defect


def _width(v):
    v = int(v, 0)
    if v == 0:
        return "0"
    if v < 0:
        return "neg"
    b = v.bit_length()
    return "<=8b" if b <= 8 else "<=12b" if b <= 12 else "<=13b" if b <= 13 else ">13b"


def parse_insn(line):
    """One disassembly / assembly line -> its instruction text without address / encoding / comment, or None for a
    label, a directive, a blank or a header line."""
    s = line.strip()
    if not s:
        return None
    if "//" in s and re.search(r"//\s*[0-9A-Fa-f]{6,}:", s):        # llvm-objdump: `insn ... // 0000ADDR: ENC`
        s = s[:s.index("//")]
    s = _COMMENT.sub("", s).strip()
    if not s or s.startswith(".") or s.endswith(":") or s.startswith("Disassembly") or "file format" in s:
        return None
    if re.match(r"^[0-9a-f]+ <", s):                                # objdump symbol header `0000 <name>:`
        return None
    if not _MNEM.match(s):
        return None
    return s


def insn_class(insn):
    """The instruction's class: mnemonic + the modifiers that change what it does (registers, constants dropped)."""
    m = _MNEM.match(insn)
    mn = m.group(1) if m else insn.split()[0]
    rest = insn[len(mn):]
    mods = []
    if mn.startswith("s_waitcnt") or mn.startswith("s_wait_"):
        ws = _WAIT.findall(rest)
        mods += ["%s(%s)" % (c, "0" if n == "0" else "n") for c, n in ws]
        if not ws and re.search(r"\b0\b", rest) and mn == "s_waitcnt":
            mods.append("all(0)")
        return mn + ("+" + "+".join(mods) if mods else "")
    for k, v in _MOD_VAL.findall(rest):
        mods.append("%s:%s" % (k, v.replace(" ", "")))
    if _DPP.search(rest):
        mods.append("dpp")
    for f in _FLAGS:
        if re.search(r"(?<![\w:])%s(?![\w:])" % f, rest):
            mods.append(f)
    if mn.startswith(("buffer_", "global_", "flat_", "scratch_", "ds_")):
        om = _OFFSET.search(rest)
        mods.append("off" + _width(om.group(1)) if om else "off0")
    return mn + ("+" + "+".join(mods) if mods else "")


def category(cls):
    mn = cls.split("+", 1)[0]
    for name, rx in _CATS:
        if rx.search(cls if name == "lds_dma" else mn):
            return name
    return "other"


def instructions(lines):
    """[(line index, instruction text)] of a listing (assembler source or llvm-objdump)."""
    out = []
    for i, ln in enumerate(lines):
        s = parse_insn(ln)
        if s is not None:
            out.append((i, s))
    return out


def histogram(insns):
    return collections.Counter(insn_class(s) for _, s in insns)


def cat_histogram(hist):
    c = collections.Counter()
    for k, v in hist.items():
        c[category(k)] += v
    return c


_SEMANTIC = ("op_sel", "neg_", "dpp", "lds", "dst_sel", "src0_sel", "src1_sel", "byte_sel", "dst_unused", "gds",
             "addtid", "clamp")


def sem_key(cls):
    """The class without its minor modifiers (cache hints, offen / idxen, offset width, waitcnt counters): what the
    instruction computes or where it moves data."""
    parts = cls.split("+")
    if category(cls) == "wait":
        return parts[0]
    return "+".join([parts[0]] + [m for m in parts[1:] if m.startswith(_SEMANTIC)])


def _specificity(k, x, y):
    """3: the class's semantic form never occurs on the other side (a new operation / data path); 0.75: only its
    minor modifiers are new (a cache hint, an offset width); 0: the other side has it too."""
    if y.get(k, 0):
        return 0.0
    sk = sem_key(k)
    return 0.75 if any(sem_key(o) == sk for o in y) else 3.0


def _score(k, n, x, y):
    return _specificity(k, x, y) + _WEIGHT.get(category(k), 1) + min(n / (y.get(k, 0) + 1.0), 50) / 50.0


def diff_hist(ha, hb):
    """-> (only_a, only_b): [(class, excess, absent_on_other_side)], the most specific first (_score)."""
    def side(x, y):
        rows = [(k, x[k] - y.get(k, 0), y.get(k, 0) == 0) for k in x if x[k] > y.get(k, 0)]
        rows.sort(key=lambda r: (-_score(r[0], r[1], x, y), -r[1], r[0]))
        return rows
    return side(ha, hb), side(hb, ha)


def lead(only_a, only_b, ha, hb):
    """The class most specific to the bad side (a heuristic: see the module doc) -> (class, why, score) or
    (None, '', 0)."""
    best_a = max(only_a, key=lambda r: _score(r[0], r[1], ha, hb), default=None)
    best_b = max((r for r in only_b if category(r[0]) in _MISSING_LEADS and _specificity(r[0], hb, ha) >= 3),
                 key=lambda r: _score(r[0], r[1], hb, ha), default=None)
    sa = _score(best_a[0], best_a[1], ha, hb) if best_a else -1
    sb = _score(best_b[0], best_b[1], hb, ha) if best_b else -1
    if best_b is not None and sb > sa:
        return "missing:" + best_b[0], "only the good build has it", sb
    if best_a is not None:
        sp = _specificity(best_a[0], ha, hb)
        return best_a[0], ("its operation never occurs in the good build" if sp >= 3 else
                           "absent from the good build only by a minor modifier" if sp else
                           "more frequent in the bad build"), sa
    return None, "", 0


def fmt_rows(rows, top=6):
    return ",".join("%s:%s+%d" % (k, "!" if absent else "", n) for k, n, absent in rows[:top]) or "-"


def contexts(lines, insns, cls, n=2, around=3):
    """The first n occurrences of class cls with `around` instructions either side: [(line no, before, it, after)]."""
    out = []
    for j, (i, s) in enumerate(insns):
        if insn_class(s) == cls:
            before = [x for _, x in insns[max(0, j - around):j]]
            after = [x for _, x in insns[j + 1:j + 1 + around]]
            out.append((i + 1, before, s, after))
            if len(out) >= n:
                break
    return out


def op_sequence(insns):
    """The listing reduced to classes (registers and constants dropped), for a sequence diff."""
    return [insn_class(s) for _, s in insns]


def seq_diff(insns_a, insns_b, path=None, max_lines=4000):
    """Unified diff of the two class sequences -> number of differing hunks (written to path)."""
    sa, sb = op_sequence(insns_a), op_sequence(insns_b)
    d = list(difflib.unified_diff(sa, sb, "a", "b", n=2, lineterm=""))
    if path:
        with open(path, "w") as f:
            f.write("\n".join(d[:max_lines]) + "\n")
    return sum(1 for x in d if x.startswith("@@"))


# ---- kernel records -------------------------------------------------------------------------------------------

_HSA = re.compile(r"^\s*\.(amdhsa_group_segment_fixed_size|amdhsa_private_segment_fixed_size|amdhsa_next_free_vgpr|"
                  r"amdhsa_next_free_sgpr|amdhsa_accum_offset|amdhsa_float_denorm_mode_32|"
                  r"amdhsa_float_denorm_mode_16_64|amdhsa_dx10_clamp|amdhsa_ieee_mode)\s+(\S+)", re.M)
_META_KEYS = ("num_warps", "num_stages", "num_ctas", "shared", "waves_per_eu", "matrix_instr_nonkdim", "kpack",
              "warp_size", "arch", "target")
_CONSTEXPR = re.compile(r"^\s*(\w+)\s*:\s*tl\.constexpr\s*=\s*(.+?)\s*$", re.M)


def asm_config(text):
    return {k.replace("amdhsa_", ""): v for k, v in _HSA.findall(text)}


def triton_kernels(cache_dir):
    """{name: [record]} of every kernel compiled into a Triton cache dir."""
    out = collections.defaultdict(list)
    for meta in sorted(glob.glob(os.path.join(cache_dir, "**", "*.json"), recursive=True)):
        base = os.path.basename(meta)
        if base.startswith("__grp__"):
            continue
        stem = meta[:-5]
        asm = stem + ".amdgcn"
        hsaco = stem + ".hsaco"
        if not (os.path.exists(asm) or os.path.exists(hsaco)):
            continue
        try:
            md = json.load(open(meta))
        except (OSError, ValueError):
            md = {}
        name = md.get("name") or os.path.basename(stem)
        cfg = {}
        for k in _META_KEYS:
            if k in md:
                v = md[k]
                cfg[k] = v.get("arch") if isinstance(v, dict) and "arch" in v else v
        out[name].append({"name": name, "kind": "compiled", "asm": asm if os.path.exists(asm) else None,
                          "hsaco": hsaco if os.path.exists(hsaco) else None, "meta": meta, "config": cfg,
                          "dir": os.path.dirname(meta)})
    return out


def inductor_source(cache_dir, name):
    """(path, the kernel's source) of an Inductor-generated Triton kernel named `name`, or (None, None)."""
    pat = re.compile(r"^def %s\(" % re.escape(name), re.M)
    best = (None, None)
    for f in sorted(glob.glob(os.path.join(cache_dir, "**", "*.py"), recursive=True)):
        try:
            src = open(f, errors="replace").read()
        except OSError:
            continue
        m = pat.search(src)
        if not m:
            continue
        # the kernel with its decorators: from the first `@` line of the decorator block right above the def
        start = m.start()
        while True:
            at = src.rfind("\n@", 0, start)
            gap = src[at + 1:start]
            if at < 0 or "\ndef " in gap or "\'\'\'" in gap or "\n\n" in gap:
                break
            start = at + 1
        end_m = re.compile(r"^(def |''')", re.M).search(src, m.end())
        body = src[start:end_m.start() if end_m else len(src)]
        if best[1] is None or len(body) < len(best[1]):          # the kernel's own file beats the graph's
            best = (f, body)
    return best


def constexprs(src):
    return {k: v for k, v in _CONSTEXPR.findall(src or "")}


# ---- the profiler trace ---------------------------------------------------------------------------------------

def trace_kernels(trace):
    """[{name, grid, block, smem, op, dims}] in launch order from a torch.profiler chrome trace (dict)."""
    evs = trace.get("traceEvents", []) if isinstance(trace, dict) else trace
    ops = {}
    for e in evs:
        if e.get("cat") in ("cpu_op", "user_annotation") and isinstance(e.get("args"), dict):
            ext = e["args"].get("External id")
            if ext is not None and (ext not in ops or e.get("cat") == "cpu_op"):
                ops[ext] = (e.get("name"), json.dumps(e["args"].get("Input Dims", ""))[:200])
    out = []
    for e in sorted((e for e in evs if e.get("cat") == "kernel"), key=lambda e: e.get("ts", 0)):
        a = e.get("args", {}) or {}
        op = ops.get(a.get("External id"), (None, ""))
        name = e.get("name", "?")
        if name.endswith(".kd"):                    # a code object's kernel descriptor symbol (Triton on ROCm)
            name = name[:-3]
        out.append({"name": name, "grid": a.get("grid"), "block": a.get("block"),
                    "smem": a.get("shared memory"), "regs": a.get("registers per thread"),
                    "op": op[0], "dims": op[1]})
    return out


def is_compiled_name(name, compiled):
    return name in compiled or name.startswith(("triton_", "triton"))


# ---- pairing --------------------------------------------------------------------------------------------------

def l1(ha, hb):
    return sum(abs(ha.get(k, 0) - hb.get(k, 0)) for k in set(ha) | set(hb))


def pair_by_distance(ra, rb, hist):
    """Greedy pairing of two lists of same-named records by histogram distance -> [(a, b)], unpaired a, unpaired b."""
    cand = sorted(((l1(hist(x), hist(y)), i, j) for i, x in enumerate(ra) for j, y in enumerate(rb)))
    ua, ub, pairs = set(range(len(ra))), set(range(len(rb))), []
    for _, i, j in cand:
        if i in ua and j in ub:
            pairs.append((ra[i], rb[j]))
            ua.discard(i)
            ub.discard(j)
    return pairs, [ra[i] for i in sorted(ua)], [rb[j] for j in sorted(ub)]


def pair_library(la, lb):
    """Library launches of both sides -> [(a launch, b launch)] that differ in kernel, paired by (op, dims,
    occurrence); same-named pairs are dropped (one code object). Unkeyed leftovers pair in launch order."""
    def keyed(launches):
        seen, out = collections.Counter(), collections.OrderedDict()
        for k in launches:
            key = (k.get("op"), k.get("dims"))
            out[key + (seen[key],)] = k
            seen[key] += 1
        return out
    ka, kb = keyed(la), keyed(lb)
    pairs, rest_a, rest_b = [], [], []
    for key, x in ka.items():
        y = kb.pop(key, None)
        if y is None:
            rest_a.append(x)
        elif x["name"] != y["name"]:
            pairs.append((x, y))
    rest_b = list(kb.values())
    ra = [x for x in rest_a if x["name"] not in {y["name"] for y in lb}]
    rb = [y for y in rest_b if y["name"] not in {x["name"] for x in la}]
    pairs += list(zip(ra, rb))
    seen, uniq = set(), []
    for x, y in pairs:                                # one pair per distinct kernel pair
        if (x["name"], y["name"]) not in seen:
            seen.add((x["name"], y["name"]))
            uniq.append((x, y))
    return uniq, ra[len(rb):], rb[len(ra):]


def name_tokens_diff(a, b):
    """Tensile-style kernel names: the parameter tokens that differ (`-MT256x64x32,+MT64x64x256`)."""
    ta, tb = a.split("_"), b.split("_")
    sa, sb = set(ta), set(tb)
    return ",".join(["-" + t for t in ta if t not in sb][:8] + ["+" + t for t in tb if t not in sa][:8])


def config_diff(ca, cb):
    keys = sorted(set(ca) | set(cb))
    def v(x):
        return str(x).replace(" ", "")
    return ",".join("%s:%s->%s" % (k, v(ca.get(k, "-")), v(cb.get(k, "-"))) for k in keys
                    if str(ca.get(k)) != str(cb.get(k))) or "same"


# ---- disassembly ----------------------------------------------------------------------------------------------

def _hb():
    import replay_hipblaslt_log_with_nan as hb
    return hb


def disasm_hsaco(hsaco, arch):
    r = subprocess.run([_hb().tool("llvm-objdump"), "-d", "--mcpu=%s" % arch, hsaco], capture_output=True,
                       text=True)
    return r.stdout.splitlines()


def library_dirs():
    """hipBLASLt / Tensile kernel library dirs in this image."""
    pats = []
    try:
        import torch
        tl = os.path.join(os.path.dirname(torch.__file__), "lib")
        pats += [os.path.join(tl, "hipblaslt", "library"), os.path.join(tl, "rocblas", "library")]
    except Exception:                                               # noqa: BLE001
        pass
    roots = [os.environ.get("ROCM_PATH", ""), "/opt/rocm"] + glob.glob("/opt/rocm-*")
    for r in roots:
        if r:
            pats += [os.path.join(r, "lib", "hipblaslt", "library"), os.path.join(r, "lib", "rocblas", "library")]
    pats += glob.glob(os.path.join(sys.prefix, "lib", "python3*", "*-packages", "_rocm_sdk_*", "lib", "hipblaslt",
                                   "library"))
    pats += glob.glob("/opt/*/lib/python3*/*-packages/_rocm_sdk_*/lib/hipblaslt/library")
    out = []
    for p in pats:
        rp = os.path.realpath(p)
        if os.path.isdir(rp) and rp not in out:
            out.append(rp)
    return out


def short(name, n=60):
    """A kernel name short enough for a result line: a library kernel's (Tensile: hundreds of characters) first
    tokens and its tile / instruction / stream-K tokens, plus a hash of the whole name."""
    if len(name) <= n:
        return name
    import zlib
    t = name.split("_")
    keep = t[:3] + [x for x in t[3:] if re.match(r"^(MT|MI|SK|GSU|WG|DTL[AB]|LDSB|SS)\w*\d", x)][:7]
    return "%s~%08x" % ("_".join(keep), zlib.crc32(name.encode()))


def library_disasm(name, arch, work, cache=None):
    """(the disassembly lines of library kernel `name`, the file it came from), found in the library dirs' code
    objects -- or (None, None). With cache (a side dir), the listing is kept there and re-read by --analyze."""
    import zlib
    cf = os.path.join(cache, "libasm", "%08x.s" % zlib.crc32(name.encode())) if cache else None
    if cf and os.path.exists(cf):
        return open(cf, errors="replace").read().splitlines(), cf
    import contextlib
    import gpu_objects as go
    kre = re.compile(re.escape(name))
    found = (None, None)
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn), contextlib.redirect_stderr(dn):
        for d in library_dirs():
            for src, label, elf, sub in go.objects(d, work, {arch} if arch else None, kre):
                funcs = go.symbols(elf)[1]
                st = next((ad for ad, n in funcs if n == name), None)
                if st is None:
                    continue
                sp = next((ad for ad, _ in funcs if ad > st), None)
                cmd = [_hb().tool("llvm-objdump"), "-d", "--mcpu=%s" % (go.elf_arch(elf) or arch),
                       "--start-address=0x%X" % st] + (["--stop-address=0x%X" % sp] if sp else []) + [elf]
                r = subprocess.run(cmd, capture_output=True, text=True)
                found = (r.stdout.splitlines(), src)
                break
            if found[0]:
                break
    if found[0] and cf:
        os.makedirs(os.path.dirname(cf), exist_ok=True)
        with open(cf, "w") as f:
            f.write("// %s\n// from %s\n" % (name, found[1]) + "\n".join(found[0]) + "\n")
    return found


# ---- one side (child process) ---------------------------------------------------------------------------------

def side_main(a):
    """Run the capsule's call in this process's configuration; write <dir>/side.json and trace.json."""
    import torch
    import modcheck_replay as mr
    if a.dynamic:
        import torch._dynamo
        torch._dynamo.config.assume_static_by_default = False
        torch._dynamo.config.automatic_dynamic_shapes = True
    mr._model_src(a.capsule)
    for s in a.set or []:
        _apply_set(s)
    rec = torch.load(a.capsule, map_location="cpu", weights_only=False)  # nosec B614 # our capsule: a module
    applied, na = mr.switches()
    mr.apply_switches(torch, rec, applied)
    dev = "cuda"
    prep = mr.prepare(torch, rec, dev)
    t0 = time.time()
    mr.run(torch, rec, dev, prep)                    # compile + warm-up
    torch.cuda.synchronize()
    tc = time.time() - t0
    enabled, adt = rec["autocast"][:2]
    floor = mr.floor_of(str(adt).replace("torch.", ""), enabled)
    worst, worst_k, rels = 0.0, "-", collections.defaultdict(list)
    from torch.profiler import ProfilerActivity, profile
    trace = os.path.join(a.side, "trace.json")
    prof_err = None
    for it in range(max(1, a.iters)):
        try:
            if it == 0:
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                    res = mr.run(torch, rec, dev, prep)
                    torch.cuda.synchronize()
                prof.export_chrome_trace(trace)
            else:
                res = mr.run(torch, rec, dev, prep)
        except Exception as e:                                     # noqa: BLE001 -- the profiler on this stack
            if it != 0:
                raise
            prof_err = repr(e)[:300]
            res = mr.run(torch, rec, dev, prep)
        for k, ref in rec["ref64"].items():
            if k in res:
                r64 = ref.to(dev, torch.float64)
                rel = ((res[k].double() - r64).norm() / (r64.norm() + 1e-30)).item()
                rels[k].append(rel)
                if rel > worst or rel != rel:
                    worst, worst_k = rel, k
        del res
    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    except Exception:                                               # noqa: BLE001
        arch = None
    launched = []
    if os.path.exists(trace):
        try:
            launched = trace_kernels(json.load(open(trace)))
        except (OSError, ValueError) as e:
            prof_err = repr(e)[:300]
    out = {"capsule": a.capsule, "env": a.env_label, "set": a.set or [], "dynamic": a.dynamic, "arch": arch,
           "module": rec.get("module_name"), "floor": floor, "worst": worst, "worst_result": worst_k,
           "rels": {k: max(v) for k, v in rels.items()}, "verdict": "WRONG" if worst > floor or worst != worst
           else "CLEAN", "compile_s": round(tc, 1), "launched": launched, "profiler_error": prof_err,
           "switches_not_applicable": na}
    json.dump(out, open(os.path.join(a.side, "side.json"), "w"), indent=1)
    print("KERNEL_DIFF_CHILD side=%s verdict=%s worst=%.4g result=%s launches=%d" % (
        os.path.basename(a.side), out["verdict"], worst, worst_k, len(launched)))
    return 0


def _apply_set(s):
    """NAME=<python expr>: a global of the model's source replaced before the capsule loads (a kernel option dict
    the model passes, a flag its forward reads) -- in __main__ and in every model_src module that defines it."""
    import __main__
    name, _, expr = s.partition("=")
    name = name.strip()
    val = eval(expr, dict(vars(__main__)))                          # nosec B307 -- the user's own option value
    hit = 0
    for mn, mod in list(sys.modules.items()):
        if mn.startswith("nd_model_src_") and hasattr(mod, name):
            setattr(mod, name, val)
            hit += 1
    setattr(__main__, name, val)
    print("KERNEL_DIFF_SET %s=%r (model_src modules: %d)" % (name, val, hit))


def parse_env(s):
    env = {}
    for tok in shlex.split(s or ""):
        if "=" not in tok:
            raise SystemExit("kernel_diff: %r is not VAR=VALUE" % tok)
        k, v = tok.split("=", 1)
        env[k] = v
    return env


def run_side(a, side, env_s, sets):
    d = os.path.join(a.out, side)
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ)
    env.update(parse_env(env_s))
    env["TRITON_CACHE_DIR"] = os.path.join(d, "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(d, "inductor")
    env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
    env.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
    for sub in ("triton", "inductor"):
        p = os.path.join(d, sub)
        if os.path.isdir(p) and os.listdir(p):
            import shutil
            shutil.rmtree(p)                       # a fresh cache: every kernel compiles under this configuration
    cmd = [sys.executable, os.path.abspath(__file__), a.capsule, "--_side", d, "--_env-label", env_s or "-",
           "--iters", str(a.iters)] + (["--dynamic"] if a.dynamic else [])
    for s in sets or []:
        cmd += ["--_set", s]
    t0 = time.time()
    with open(os.path.join(d, "side.log"), "w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    print("KERNEL_DIFF_RUN side=%s rc=%d time=%.0fs log=%s" % (side, r.returncode, time.time() - t0,
                                                                 os.path.join(d, "side.log")), flush=True)
    if r.returncode:
        tail = open(os.path.join(d, "side.log"), errors="replace").read().splitlines()[-15:]
        for ln in tail:
            print("  | " + ln)
    return r.returncode


# ---- analysis -------------------------------------------------------------------------------------------------

def load_side(d):
    try:
        s = json.load(open(os.path.join(d, "side.json")))
    except (OSError, ValueError):
        s = {"launched": [], "verdict": "?", "worst": float("nan"), "worst_result": "-", "env": "?", "arch": None}
    for k in s["launched"]:
        if k["name"].endswith(".kd"):
            k["name"] = k["name"][:-3]
    s["dir"] = d
    s["compiled"] = triton_kernels(os.path.join(d, "triton"))
    return s


def listing(rec, arch):
    if rec.get("lines") is not None:
        return rec["lines"]
    if rec.get("asm"):
        rec["lines"] = open(rec["asm"], errors="replace").read().splitlines()
    elif rec.get("hsaco"):
        rec["lines"] = disasm_hsaco(rec["hsaco"], arch)
    else:
        rec["lines"] = []
    return rec["lines"]


def analyze(da, db, out=None, ctx=2, top=6):
    A, B = load_side(da), load_side(db)
    out = out or os.path.dirname(os.path.abspath(da))
    arch = A.get("arch") or B.get("arch")
    for tag, S in (("a", A), ("b", B)):
        ncomp = sum(len(v) for v in S["compiled"].values())
        print("KERNEL_DIFF_SIDE side=%s env=%s%s verdict=%s worst=%.4g result=%s kernels=%d compiled=%d%s" % (
            tag, S.get("env") or "-", "".join(" set=%s" % x for x in S.get("set") or []), S.get("verdict"),
            S.get("worst", float("nan")), S.get("worst_result"), len({k["name"] for k in S["launched"]}), ncomp,
            " profiler_error=%s" % S["profiler_error"] if S.get("profiler_error") else ""))
    if A.get("verdict") == "CLEAN" and B.get("verdict") == "WRONG":
        print("KERNEL_DIFF_WARN side a is CLEAN and b WRONG: --a must be the BAD configuration (only_a and the lead "
              "read side a as the bad build) -- swap them")
    elif A.get("verdict") == "CLEAN":
        print("KERNEL_DIFF_WARN side a judged CLEAN on its few calls (a race or a rare fault need many calls / "
              "contention to show): the diff still compares the code each configuration runs")
    if not A["launched"] or not B["launched"]:
        print("KERNEL_DIFF_WARN no profiler launches on side %s: every compiled kernel in its cache is compared, "
              "library kernels are not" % ("a" if not A["launched"] else "b"))

    def ran(S):                     # compiled kernels that ran (all compiled ones when the profiler saw none)
        names = {k["name"] for k in S["launched"]}
        return dict(S["compiled"]) if not names else {n: v for n, v in S["compiled"].items() if n in names}
    ca, cb = ran(A), ran(B)
    hist_cache = {}

    def hist(r):
        if id(r) not in hist_cache:
            r["insns"] = instructions(listing(r, arch))
            hist_cache[id(r)] = histogram(r["insns"])
        return hist_cache[id(r)]
    pairs = []
    for n in sorted(set(ca) | set(cb)):
        if n in ca and n in cb:
            p, ua, ub = pair_by_distance(ca[n], cb[n], hist)
            pairs += p
        else:
            ua, ub = ca.get(n, []), cb.get(n, [])
        for side, rs in (("a", ua), ("b", ub)):
            for r in rs:
                print("KERNEL_DIFF_ONLY side=%s kernel=%s kind=compiled instructions=%d" % (
                    side, r["name"], len(instructions(listing(r, arch)))))
    # library kernels: a pair that changed kernel name between the configurations
    comp_names = set(ca) | set(cb) | set(A["compiled"]) | set(B["compiled"])
    la = [k for k in A["launched"] if not is_compiled_name(k["name"], comp_names)]
    lb = [k for k in B["launched"] if not is_compiled_name(k["name"], comp_names)]
    lpairs, lua, lub = pair_library(la, lb)
    work = os.path.join(out, "libobj")
    for x, y in lpairs:
        recs = []
        for k, S in ((x, A), (y, B)):
            os.makedirs(work, exist_ok=True)
            lines, src = library_disasm(k["name"], arch, work, S["dir"])
            recs.append({"name": k["name"], "kind": "library", "lines": lines or [], "config": {
                "grid": k.get("grid"), "block": k.get("block"), "lds_dyn": k.get("smem")},
                "op": "%s %s" % (k.get("op"), k.get("dims")), "src": src})
            if not lines:
                print("KERNEL_DIFF_NOCODE kernel=%s: no code object found in %s" % (
                    short(k["name"]), ",".join(library_dirs()) or "no library dir of this image"))
        pairs.append(tuple(recs))
    for side, rs in (("a", lua), ("b", lub)):
        for r in rs:
            print("KERNEL_DIFF_ONLY side=%s kernel=%s kind=library op=%s" % (side, short(r["name"]), r.get("op")))
    if os.path.isdir(work):
        import shutil
        shutil.rmtree(work, ignore_errors=True)

    def launch_cfg(S, name):
        for k in S["launched"]:
            if k["name"] == name:
                return {"grid": k.get("grid"), "block": k.get("block"), "lds_dyn": k.get("smem")}
        return {}
    best, n_diff, n_nocode, same = None, 0, 0, collections.OrderedDict()
    names = []
    for i, (x, y) in enumerate(pairs):
        pd = os.path.join(out, "pair_%d" % i)
        os.makedirs(pd, exist_ok=True)
        ha, hb = hist(x), hist(y)
        if not x["insns"] or not y["insns"]:
            print("KERNEL_DIFF_NOCODE pair=%s|%s instructions=%d->%d: no listing for one side -- not compared" % (
                short(x["name"]), short(y["name"]), len(x["insns"]), len(y["insns"])))
            n_nocode += 1
            continue
        ia, ib = x["insns"], y["insns"]
        for tag, r in (("a", x), ("b", y)):
            with open(os.path.join(pd, "%s.s" % tag), "w") as f:
                f.write("\n".join(listing(r, arch)) + "\n")
        names.append("pair_%d a=%s b=%s" % (i, x["name"], y["name"]))
        cfg_a, cfg_b = dict(x.get("config") or {}), dict(y.get("config") or {})
        src_diff = "-"
        if x.get("kind") == "compiled":
            cfg_a.update(asm_config("\n".join(listing(x, arch))))
            cfg_b.update(asm_config("\n".join(listing(y, arch))))
            cfg_a.update(launch_cfg(A, x["name"]))
            cfg_b.update(launch_cfg(B, y["name"]))
            pa, sa = inductor_source(os.path.join(A["dir"], "inductor"), x["name"])
            pb, sb = inductor_source(os.path.join(B["dir"], "inductor"), y["name"])
            if sa or sb:
                cfg_a.update(constexprs(sa))
                cfg_b.update(constexprs(sb))
                for tag, src in (("a", sa), ("b", sb)):
                    if src:
                        open(os.path.join(pd, "%s.py" % tag), "w").write(src)
                d = list(difflib.unified_diff((sa or "").splitlines(), (sb or "").splitlines(), lineterm="", n=0))
                src_diff = str(sum(1 for ln in d if ln[:1] in "+-" and not ln.startswith(("+++", "---"))))
            cfg = config_diff(cfg_a, cfg_b)
        else:
            cfg = "name:%s;%s" % (name_tokens_diff(x["name"], y["name"]) or "same", config_diff(cfg_a, cfg_b))
        only_a, only_b = diff_hist(ha, hb)
        label = "%s|%s" % (short(x["name"]), short(y["name"]))
        if not only_a and not only_b:
            same_seq = op_sequence(ia) == op_sequence(ib)
            if not same_seq:
                seq_diff(ia, ib, os.path.join(pd, "ops.diff"))
            g = same.setdefault(label, {"n": 0, "insns": [], "order": set(), "cfg": set(), "src": set()})
            g["n"] += 1
            g["insns"].append(len(ia))
            g["order"].add("same" if same_seq else "reordered")
            g["cfg"].add(cfg)
            g["src"].add(src_diff)
            continue
        n_diff += 1
        hunks = seq_diff(ia, ib, os.path.join(pd, "ops.diff"))
        moved = sum(abs(ha.get(k, 0) - hb.get(k, 0)) for k in set(ha) | set(hb))
        spread = moved / float(max(1, len(ia) + len(ib)))
        print("KERNEL_DIFF pair=%s only_a=%s only_b=%s config=%s src_diff=%s instructions=%d->%d hunks=%d "
              "spread=%.3f dir=%s" % (label, fmt_rows(only_a, top), fmt_rows(only_b, top), cfg, src_diff, len(ia),
                                      len(ib), hunks, spread, pd))
        cha, chb = cat_histogram(ha), cat_histogram(hb)
        cats = ["%s=%d->%d" % (c, cha.get(c, 0), chb.get(c, 0)) for c in sorted(set(cha) | set(chb))
                if cha.get(c, 0) != chb.get(c, 0)]
        print("KERNEL_DIFF_CAT pair=%s %s" % (short(x["name"]), " ".join(cats) or "same-categories"))
        lc, why, sc = lead(only_a, only_b, ha, hb)
        show = []
        if lc and lc.startswith("missing:"):
            show.append((lc[8:], "b", y, ib, ctx))
        elif lc:
            show.append((lc, "a", x, ia, ctx))
        show += [(r[0], "a", x, ia, 1) for r in only_a if r[2] and r[0] != lc][:2]
        for cls, tag, r, ins, nctx in show:
            for ln, before, it, after in contexts(listing(r, arch), ins, cls, n=nctx):
                print("KERNEL_DIFF_CTX side=%s kernel=%s class=%s line=%d | %s >> %s << %s" % (
                    tag, short(r["name"]), cls, ln, " ; ".join(before), it, " ; ".join(after)))
        if lc and (best is None or sc > best[0]):
            best = (sc, short(x["name"]), lc, why, spread)
    for label, g in same.items():
        print("KERNEL_DIFF_SAME pair=%s pairs=%d instructions=%s order=%s config=%s src_diff=%s" % (
            label, g["n"], ",".join(map(str, g["insns"][:8])), "/".join(sorted(g["order"])),
            "/".join(sorted(g["cfg"])), "/".join(sorted(g["src"]))))
    if names:
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, "pairs.txt"), "w").write("\n".join(names) + "\n")
    if not pairs or n_nocode == len(pairs):
        print("KERNEL_DIFF_RESULT=NO_KERNELS pairs=0 (no kernel ran in both configurations with a different code "
              "object: read the KERNEL_DIFF_SIDE / KERNEL_DIFF_ONLY lines and a/side.log, b/side.log)")
        return 0
    if best is None:
        print("KERNEL_DIFF_RESULT=SAME_CODE pairs=%d%s (both configurations ran the same instructions: the fix acts "
              "outside these kernels' code -- launch config, grid, workspace, another kernel)" % (
            len(pairs) - n_nocode, " nocode=%d" % n_nocode if n_nocode else ""))
        return 0
    print("KERNEL_DIFF_RESULT=DIFFERS kernel=%s lead=%s pairs_differ=%d/%d spread=%.3f (heuristic: %s; %s -- "
          "confirm it causally)" % (best[1], best[2], n_diff, len(pairs), best[4], best[3],
                                    "a broad rebuild (spread > 0.2): the lead is weak, read the CAT line"
                                    if best[4] > 0.2 else "a narrow change"))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("capsule", nargs="?")
    p.add_argument("--a", default="", help="environment of the BAD configuration: 'VAR=V VAR2=V2' ('' = as is)")
    p.add_argument("--b", default="", help="environment of the GOOD (fixing) configuration")
    p.add_argument("--a-set", action="append", default=[], metavar="NAME=EXPR",
                   help="a global of the model's source (model_src/) replaced in the bad run (a kernel option dict)")
    p.add_argument("--b-set", action="append", default=[], metavar="NAME=EXPR", help="the same for the good run")
    p.add_argument("--dynamic", action="store_true", help="torch.compile with dynamic shapes (modcheck_replay's)")
    p.add_argument("--iters", type=int, default=3, help="calls judged per side (the first one profiled)")
    p.add_argument("--out", help="output dir (default <capsule dir>/kernel_diff)")
    p.add_argument("--context", type=int, default=2, help="KERNEL_DIFF_CTX occurrences per class")
    p.add_argument("--analyze", nargs=2, metavar=("A_DIR", "B_DIR"), help="re-read two side dirs, no GPU")
    p.add_argument("--_side", help=argparse.SUPPRESS)
    p.add_argument("--_env-label", dest="env_label", default="-", help=argparse.SUPPRESS)
    p.add_argument("--_set", dest="set", action="append", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.analyze:
        return analyze(a.analyze[0], a.analyze[1], a.out, ctx=a.context)
    if not a.capsule:
        p.error("the capsule is required")
    a.capsule = os.path.abspath(a.capsule)
    if a._side:
        a.side = a._side
        return side_main(a)
    a.out = os.path.abspath(a.out or os.path.join(os.path.dirname(a.capsule), "kernel_diff"))
    os.makedirs(a.out, exist_ok=True)
    print("KERNEL_DIFF capsule=%s a=%r%s b=%r%s dynamic=%s out=%s" % (
        a.capsule, a.a, "".join(" a_set=%r" % s for s in a.a_set), a.b, "".join(" b_set=%r" % s for s in a.b_set),
        a.dynamic, a.out), flush=True)
    if a.a == a.b and a.a_set == a.b_set:
        print("KERNEL_DIFF_WARN --a and --b are the same configuration")
    rc = [run_side(a, "a", a.a, a.a_set), run_side(a, "b", a.b, a.b_set)]
    analyze(os.path.join(a.out, "a"), os.path.join(a.out, "b"), a.out, ctx=a.context)
    return 1 if all(rc) else 0


if __name__ == "__main__":
    sys.exit(main())
