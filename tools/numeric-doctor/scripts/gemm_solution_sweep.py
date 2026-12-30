#!/usr/bin/env python3
"""Which hipBLASLt solutions of a module's GEMMs compute wrong, and what do the wrong ones share? -- one GPU job.

    python3 scripts/gemm_solution_sweep.py <modcheck_<module>.pt> [--contend side-stream|process|none]
            [--iters 300] [--max-per-key 40] [--keys REGEX] [--budget-min 60] [--out DIR] [--gpus all|0,1,..]
            [--replay-args '<more modcheck_replay.py flags>'] [--ordinals 8]

Run it in the model's image on a whole node (`nd submit --name solsweep -- exec.sh -- 'python3
$ND_REPO/scripts/gemm_solution_sweep.py <capsule> --contend side-stream'`): candidates run one process per GPU,
all GPUs at once. Takes a module-check capsule (scripts/diff_tap/nd_lockstep.py; replayed by
scripts/modcheck_replay.py, whose --contend / --iters / judge it uses unchanged). An op capsule
(opcheck_<op>_<i>.pt: one GEMM-family call outside every module, scripts/diff_tap/nd_opcheck.py) is taken the same
way: its one key, judged by scripts/op_replay.py on the op check's float64 rows.

1. RECORD: one call of the module under PyTorch TunableOp (PYTORCH_TUNABLEOP_ENABLED=1, TUNING=0,
   RECORD_UNTUNED=1): its GEMM keys as TunableOp names them (`GemmTunableOp_BFloat16_NT,nt_<m>_<n>_<k>_ld_...`),
   and the solution the default heuristic dispatches for each (HIPBLASLT_LOG_MASK=64: solution_index per problem).
2. ENUMERATE: per key, TunableOp's own candidate list (one tuning pass, the other keys held at Default, verbose):
   the hipBLASLt solutions that support the problem; kernel names from the library's *.dat catalog.
3. SELECT up to --max-per-key per key: the default, its siblings (same macro tile MT<..>) and nearest relatives
   (fewest differing kernel parameters) up to half, then a spread over the rest (greedy: tile, MI, load path,
   GSU, WG, vector widths ... not yet covered).
4. REPLAY: the stock call (TunableOp on, no pin) twice, then every candidate pinned alone through a TunableOp
   results file (one process each; torch inserts the device ordinal into the file name: <f>.csv -> <f>0.csv), the
   pin confirmed in that process's hipBLASLt log (else UNVERIFIED), modcheck_replay.py --contend --iters.
   A candidate is judged only on the results its key computes (the results whose bits differ from stock's when
   that key alone is re-pinned: a Linear's weight-gradient GEMM -> grad.weight), so a wrong default of ANOTHER key
   does not make every candidate of this one WRONG.
5. GROUP and PIN: features (kernel-name tokens) shared by every WRONG solution and by no CLEAN one -- the smallest
   conjunctions, most weighted parameters first; when none covers them all, a greedy cover (families: two tiles of
   one option ...); the enriched tokens (every WRONG has them, at most half the CLEAN do). The pin per key: CLEAN,
   bit-identical, not a near twin of a failing kernel, the fewest major enriched tokens (keys with a failing
   candidate), most accurate, then the kernel closest to the default (the least change). A TunableOp results
   file pins every key (written for device ordinals 0..--ordinals-1) and is checked as shipped (2 x --iters,
   contended, twice) beside the stock call again (the node still reproduces). A pin WRONG in its check was CLEAN
   only by chance in the sweep (a rare fault): it joins the WRONG set and the next CLEAN candidate is checked
   (--pin-rounds).
6. ISOLATE (once the pins check CLEAN): every WRONG / NONDET candidate again (2 x --iters) with the other keys on
   their pins instead of their defaults. Still WRONG: its own fault. CLEAN now: BESIDE -- it failed only next to
   another key's default (a victim of that kernel, or an interaction between the two); BESIDE ones are left out of
   the grouping. The CLEAN near twins of the failing ones (a load hint apart) are re-tested the same way: a rare
   fault's twin CLEAN by chance would split its family.

Output (stdout; everything also under --out):
  SOLSWEEP_STOCK run=<n> bad=<k>/<N> per_key=<tag>:<k> ...           the default, unpinned
  SOLSWEEP key=<op>,<params> sol=<idx> bad=<k>/<N> nondet=<n> rel=<median> verdict=<V> [default] kernel=<name>
      V: WRONG (an iteration off the float64 reference), NONDET (no wrong iteration, but not bit-identical across
      iterations: a deterministic GEMM racing below the judge's floor), CLEAN, UNVERIFIED (the log did not show
      the pinned solution: the pin did not take, not a result), ERROR (the replay failed)
  SOLSWEEP_ISOLATED key=.. sol=.. bad=<k>/<N> nondet=<n> verdict=WRONG|NONDET|BESIDE|CLEAN (other keys pinned)
  SOLSWEEP_RESULT=WRONG_SET n=<n> sols=<idx,..> nondet=<idx,..> beside=<idx,..> common=<f&f>|<f&f>
      families=<f&f>(<n covered>)/.. shared=<enriched tokens>
      clean_pin=<tag>:<idx>,.. power=<tag>:<P(a CLEAN of --iters shows a fault at the key's stock rate)>,..
      stock=<k>/<N> skipped=<candidates the budget cut> pin_file=<path>
  (or SOLSWEEP_RESULT=ALL_CLEAN / ALL_WRONG / ERROR <why>)
  SOLSWEEP_PIN_ROUND <r> pins=<tag>:<idx>,.. check=<..> bad=<k>/<N> [failing=<tag>]   one line per pin check
  SOLSWEEP_PIN_CHECK=CLEAN|WRONG|UNVERIFIED bad=<k>/<N> rounds=<r> stock_again=<k>/<N> files=<pin files>
  SOLSWEEP_WORKAROUND PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=<pin_file>

Reading: common= is what to name (and to look for in the library's source / the other shapes); `power` < 0.95
means a CLEAN could be a fault too rare to show in --iters at the stock rate: raise --iters. ALL_WRONG: every
candidate of a key fails -- the fault is not in the solution choice (operands, the library's common path, a
switch). The pin file is step 8's targeted workaround: it pins only the keys of this module's shapes; GEMMs of
other shapes keep the default heuristic (`PYTORCH_TUNABLEOP_TUNING=0` keeps TunableOp from tuning them).

--help needs no torch (login node). CPU tests: tests/converge/test_gemm_solution_sweep.py.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- TunableOp files -----------------------------------------------------------------------------------------


def ordinal_file(path, ordinal):
    """The file TunableOp reads on device <ordinal> for PYTORCH_TUNABLEOP_FILENAME=path: the ordinal goes before
    the extension (pins.csv -> pins0.csv), or at the end without one."""
    d, b = os.path.split(path)
    i = b.rfind(".")
    b = (b[:i] + str(ordinal) + b[i:]) if i > 0 else b + str(ordinal)
    return os.path.join(d, b)


def results_text(validators, pins):
    """A TunableOp results file: Validator lines, then <op>,<params>,<solution>,<time> per pinned key."""
    lines = ["Validator,%s,%s" % (k, v) for k, v in validators]
    lines += ["%s,%s,%s,0" % (op, params, sol) for (op, params), sol in pins]
    return "\n".join(lines) + "\n"


def write_results(path, validators, pins, ordinals=1, base=False):
    """Write the results file for device ordinals 0..ordinals-1 (and the base name too if base); -> files."""
    txt = results_text(validators, pins)
    out = [ordinal_file(path, o) for o in range(ordinals)] + ([path] if base else [])
    for f in out:
        with open(f, "w") as fh:
            fh.write(txt)
    return out


def read_results(text):
    """-> (validators [(k, v)], rows [(op, params, solution)]) of a results / untuned file."""
    vals, rows = [], []
    for ln in text.splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 3 and p[0] == "Validator":
            vals.append((p[1], ",".join(p[2:])))
        elif len(p) >= 2 and p[0] and not p[0].startswith("#"):
            rows.append((p[0], p[1], p[2] if len(p) > 2 else None))
    return vals, rows


def sol_name(idx):
    return "Gemm_Hipblaslt_%d" % idx


ENUM_RE = re.compile(r"id=(\d+), (\w+)\(([^()\s]+)\) (\S+)\s*$")


def parse_enum(text):
    """TunableOp verbose (PYTORCH_TUNABLEOP_VERBOSE=3) tuning output -> {(op, params): {"supported": [idx, ..],
    "unsupported": n, "total": n}}; only hipBLASLt candidates (Gemm_Hipblaslt_<idx>) are listed."""
    out = {}
    for ln in text.splitlines():
        m = ENUM_RE.search(ln)
        if not m:
            continue
        key = (m.group(2), m.group(3))
        e = out.setdefault(key, {"supported": [], "unsupported": 0, "_seen": set()})
        sm = re.fullmatch(r"Gemm_Hipblaslt_(\d+)", m.group(4))
        if not sm:
            continue
        idx = int(sm.group(1))
        if idx in e["_seen"]:
            continue
        e["_seen"].add(idx)
        if "unsupported" in ln:
            e["unsupported"] += 1
        else:
            e["supported"].append(idx)
    for e in out.values():
        e["total"] = len(e.pop("_seen"))
        e["supported"].sort()
    return out


def key_problem(params):
    """TunableOp params 'nt_4096_512_1024_ld_...' -> (transA, transB, m, n, k) as hipBLASLt's log names them."""
    m = re.match(r"([nt])([nt])_(\d+)_(\d+)_(\d+)", params)
    if not m:
        return None
    return m.group(1).upper(), m.group(2).upper(), int(m.group(3)), int(m.group(4)), int(m.group(5))


def key_tag(op, params):
    """A short label: NT:4096x512x1024 (+bias / batched marks)."""
    p = key_problem(params)
    t = re.sub(r"^Gemm", "", op.split("TunableOp")[0]) or "Gemm"
    s = "%s%s:%dx%dx%d" % (p[0], p[1], p[2], p[3], p[4]) if p else params[:24]
    return s + ("+%s" % t if t not in ("", "Gemm") else "")


def _coerce(v):
    v = v.strip()
    return int(v) if re.fullmatch(r"-?\d+", v) else v


def parse_prof(text):
    """HIPBLASLT_LOG_MASK=64 profile log -> [{field: value}] (one line per problem: solution_index, M, N, K, ...)."""
    rows = []
    for ln in text.splitlines():
        if "function:" not in ln:
            continue
        s = ln.strip().lstrip("-").strip().strip("{}")
        f = {}
        for kv in s.split(", "):
            if ":" in kv:
                k, v = kv.split(":", 1)
                f[k.strip()] = _coerce(v)
        rows.append(f)
    return rows


def solutions_for(prof, params):
    """The solution indices the log shows for a key's problem (transposes, M, N, K)."""
    p = key_problem(params)
    if not p:
        return set()
    return {r.get("solution_index") for r in prof
            if (r.get("transA"), r.get("transB"), r.get("M"), r.get("N"), r.get("K")) == p}


# ---- kernel names ---------------------------------------------------------------------------------------------

# kernel-name parameters worth more when spreading a selection (and listed first in a common= answer)
WEIGHT = {"MT": 8, "MI": 6, "DTLA": 6, "DTLB": 6, "DTVA": 4, "DTVB": 4, "SK": 4, "GSU": 3, "WG": 3, "LDSB": 3,
          "GRVWA": 2, "GRVWB": 2, "VWA": 2, "VWB": 2, "TLDS": 2, "DPLB": 2, "PGR": 2, "PLR": 2, "WGM": 2, "1LDSB": 2}
TWIN_DIST = 2.0          # kernels this close (weighted differing tokens) count as twins when choosing a pin
TOKEN_RE = re.compile(r"^([A-Za-z]+?)(n?\d[\dxn_]*)$")


def kernel_tokens(name):
    """Tensile kernel name -> its parameter tokens, in order ('MT128x128x64', 'GRVWA8', 'WG16_16_1', 'Bias', ...)."""
    toks = []
    for t in (name or "").split("_"):
        if not t:
            continue
        if toks and re.fullmatch(r"\d+", t):       # WG32_8_1, MIWT8_2, CD1_1: a value continued
            toks[-1] += "_" + t
        else:
            toks.append(t)
    return toks


def token_key(tok):
    m = TOKEN_RE.match(tok)
    return m.group(1) if m else tok


def macro_tile(name):
    return next((t for t in kernel_tokens(name) if token_key(t) == "MT"), None)


def _dist(a, b):
    """Weighted count of the tokens two kernels do not share (a pair of differing values counts once)."""
    return sum(WEIGHT.get(token_key(t), 1) for t in a ^ b) / 2.0


def select(default, supported, names, max_n):
    """-> up to max_n indices: the default; its siblings (same macro tile, closest first) up to a quarter; its
    nearest relatives (fewest weighted differing tokens: a neighbouring tile with the same options, the same tile
    without one option) up to half; then a greedy spread over the rest (each pick adds the most not-yet-covered
    weighted tokens)."""
    sup = [i for i in supported if i != default]
    pick = [default] if default is not None else []
    if max_n <= len(pick):
        return pick[:max_n]
    toks = {i: set(kernel_tokens(names.get(i))) for i in sup}
    dt = set(kernel_tokens(names.get(default))) if default is not None else set()
    if dt:
        near = sorted(sup, key=lambda i: (_dist(toks[i], dt), i))
        mt = macro_tile(names.get(default))
        sib = [i for i in near if mt and mt in toks[i]]
        pick += sib[:max(0, max_n // 4 - len(pick))]
        pick += [i for i in near if i not in pick][:max(0, max_n // 2 - len(pick))]
    covered = set(dt)
    for i in pick:
        covered |= toks.get(i, set())
    rest = [i for i in sup if i not in pick]
    while len(pick) < max_n and rest:
        best = max(rest, key=lambda i: (sum(WEIGHT.get(token_key(t), 1) for t in toks[i] - covered), -i))
        pick.append(best)
        covered |= toks[best]
        rest.remove(best)
    return pick


def _rank(tok):
    return (-WEIGHT.get(token_key(tok), 1), tok)


def common_features(wrong, clean, max_size=3, top=3):
    """wrong / clean: kernel names. -> (conjunctions, shared): the smallest sets of tokens every WRONG name has and
    no CLEAN name has all of (up to `top`, most weighted first); shared = tokens every WRONG name has that some
    CLEAN or other WRONG-set member does not make universal (the differing ones)."""
    import itertools
    wt = [set(kernel_tokens(n)) for n in wrong if n]
    ct = [set(kernel_tokens(n)) for n in clean if n]
    if not wt:
        return [], []
    inter = set.intersection(*wt)
    universal = set.intersection(*(wt + ct)) if ct else inter
    shared = sorted(inter - universal, key=_rank)
    if not ct:
        return [], shared
    mask = {t: sum(1 << j for j, c in enumerate(ct) if t in c) for t in shared}
    full = (1 << len(ct)) - 1
    for size in range(1, max_size + 1):
        found = []
        for combo in itertools.combinations(shared, size):
            m = full
            for t in combo:
                m &= mask[t]
                if not m:
                    break
            if not m:
                found.append(combo)
        if found:
            found.sort(key=lambda c: (-sum(WEIGHT.get(token_key(t), 1) for t in c),
                                      sum(bin(mask[t]).count("1") for t in c), [_rank(t) for t in c]))
            return ["&".join(c) for c in found[:top]], shared
    return [], shared


def enriched(wrong, clean, frac=0.5):
    """Tokens every WRONG name has and at most `frac` of the CLEAN names have, most weighted first: the WRONG
    set's distinguishing parameters (a pin avoids them)."""
    wt = [set(kernel_tokens(n)) for n in wrong if n]
    ct = [set(kernel_tokens(n)) for n in clean if n]
    if not wt or not ct:
        return []
    inter = set.intersection(*wt)
    return sorted((t for t in inter if sum(t in c for c in ct) <= frac * len(ct)), key=_rank)


def families(wrong, clean, max_size=3, max_fam=4, wide=40):
    """A greedy cover of the WRONG names by conjunctions no CLEAN name has all of -> [(conjunction, n covered)]:
    when no one conjunction covers them all (two tiles of one option ...), the families they fall into."""
    import itertools
    wt = [set(kernel_tokens(n)) for n in wrong if n]
    ct = [set(kernel_tokens(n)) for n in clean if n]
    if not wt or not ct:
        return []
    universal = set.intersection(*(wt + ct))
    cm, wm = {}, {}

    def mask(t):
        if t not in cm:
            cm[t] = sum(1 << j for j, c in enumerate(ct) if t in c)
            wm[t] = sum(1 << j for j, w in enumerate(wt) if t in w)
        return cm[t]
    fullc = (1 << len(ct)) - 1
    left = (1 << len(wt)) - 1
    fams, seen = [], set()
    while left and len(fams) < max_fam:
        best = None
        for j, w in enumerate(wt):
            if not left >> j & 1 or frozenset(w) in seen:
                continue
            seen.add(frozenset(w))
            toks = sorted(w - universal, key=lambda t: (-WEIGHT.get(token_key(t), 1), bin(mask(t)).count("1"), t))
            for size in range(1, max_size + 1):
                for combo in itertools.combinations(toks if size < 3 else toks[:wide], size):
                    m = fullc
                    for t in combo:
                        m &= cm[t]
                        if not m:
                            break
                    if m:
                        continue
                    cov = left
                    for t in combo:
                        cov &= wm[t]
                    sc = (bin(cov).count("1"), -size, sum(WEIGHT.get(token_key(t), 1) for t in combo))
                    if best is None or sc > best[0]:
                        best = (sc, combo, cov)
        seen.clear()
        if best is None:
            break
        fams.append(("&".join(sorted(best[1], key=_rank)), best[0][0]))
        left &= ~best[2]
    return fams


# ---- the library's catalog ------------------------------------------------------------------------------------

def find_libdirs():
    c = [os.environ.get("HIPBLASLT_TENSILE_LIBPATH")]
    for root in [os.environ.get("ROCM_PATH")] + sorted(glob.glob("/opt/rocm*")):
        if root:
            c.append(os.path.join(root, "lib", "hipblaslt", "library"))
    for pre in [sys.prefix, "/opt/venv", "/usr/local", "/usr", "/opt/conda"]:
        for sp in glob.glob(os.path.join(pre, "lib", "python3*", "*-packages")):
            c += sorted(glob.glob(os.path.join(sp, "_rocm_sdk_libraries*", "lib", "hipblaslt", "library")))
            c.append(os.path.join(sp, "torch", "lib", "hipblaslt", "library"))
    seen, out = set(), []
    for d in c:
        if d and os.path.isdir(d) and d not in seen:
            seen.add(d)
            out.append(d)
    return out


def load_catalog(arch, cache=None):
    """{solution index: kernel name} from every *_<arch>.dat(.zlib) of the first library dir that has them."""
    if cache and os.path.isfile(cache):
        with open(cache) as f:
            return {int(k): v for k, v in json.load(f).items()}
    try:
        import msgpack
    except ImportError:
        sys.path.insert(0, HERE)
        import msgpack_lite as msgpack
    names = {}
    for d in find_libdirs():
        dats = [f for ext in (".dat", ".dat.zlib") for f in glob.glob(os.path.join(d, "**", "*_%s%s" % (arch, ext)),
                                                                     recursive=True)]
        for f in sorted(dats):
            if "lazy" in os.path.basename(f):
                continue
            try:
                with open(f, "rb") as fh:
                    b = fh.read()
                if f.endswith(".zlib"):
                    b = zlib.decompress(b)
                blob = msgpack.unpackb(b, raw=False, strict_map_key=False)
            except Exception:                                          # noqa: BLE001 -- one bad file: skip it
                continue
            for s in blob.get("solutions") or [] if isinstance(blob, dict) else []:
                if isinstance(s.get("index"), int):
                    names.setdefault(s["index"], s.get("kernelName") or s.get("name"))
        if names:
            break
    if cache and names:
        with open(cache, "w") as f:
            json.dump(names, f)
    return names


# ---- replay output --------------------------------------------------------------------------------------------

RES_RE = re.compile(r"^MODCHECK_REPLAY result=(\S+) rel=(\S+) min=\S+ max=(\S+) bad=(\d+)/(\d+) identical=(\d+)/(\d+)")


def parse_replay(text):
    """modcheck_replay.py output (+ this script's digest lines) -> dict."""
    r = {"results": {}, "iters": [], "digest": {}, "verdict": None, "bad": None, "n": None, "line": None}
    for ln in text.splitlines():
        m = RES_RE.match(ln)
        if m:
            r["results"][m.group(1)] = {"rel": float(m.group(2)), "max": float(m.group(3)), "bad": int(m.group(4)),
                                        "n": int(m.group(5)), "identical": int(m.group(6))}
            continue
        if ln.startswith("MODCHECK_REPLAY_ITER "):
            r["iters"].append({kv.split("=")[0] for kv in ln.split()[2:] if "=" in kv})
            continue
        m = re.match(r"^SOLSWEEP_DIGEST result=(\S+) sha=(\S+)", ln)
        if m:
            r["digest"][m.group(1)] = m.group(2)
            continue
        m = re.match(r"^MODCHECK_REPLAY_RESULT=(\w+) bad=(\d+)/(\d+)", ln)
        if m:
            r["verdict"], r["bad"], r["n"], r["line"] = m.group(1), int(m.group(2)), int(m.group(3)), ln
    return r


def key_view(rep, results):
    """One replay judged on `results` only -> (bad iterations, N, nondet iterations, median rel)."""
    rs = [k for k in results if k in rep["results"]]
    if not rs:
        return None
    n = max(rep["results"][k]["n"] for k in rs)
    bad = sum(1 for it in rep["iters"] if it & set(rs))
    nondet = max(rep["results"][k]["n"] - rep["results"][k]["identical"] for k in rs)
    rel = max(rep["results"][k]["rel"] for k in rs)
    return bad, n, nondet, rel


def power(stock_bad, stock_n, n):
    """P(at least one bad iteration in n) at the stock rate -- what a CLEAN of n iterations rules out."""
    if not stock_n or not stock_bad:
        return None
    p = stock_bad / float(stock_n)
    return 1.0 - (1.0 - p) ** n


# ---- workers (inside the image, one GPU each) -----------------------------------------------------------------

def _digest_wrap(mr, torch):
    """modcheck_replay.run, printing a digest of every result of the FIRST call (the solo warm-up)."""
    orig, state = mr.run, {"n": 0}

    def run(torch_, rec, dev, prep=None):
        res = orig(torch_, rec, dev, prep)
        if state["n"] == 0:
            for k in sorted(res):
                v = res[k].detach().reshape(-1).contiguous()
                h = hashlib.sha1(v.view(torch.uint8).cpu().numpy().tobytes(), usedforsecurity=False).hexdigest()[:16]
                print("SOLSWEEP_DIGEST result=%s sha=%s" % (k, h), flush=True)
        state["n"] += 1
        return res
    mr.run = run


def worker(argv):
    """--worker once <capsule> <info.json> | --worker replay <modcheck_replay args...>"""
    sys.path.insert(0, HERE)
    import modcheck_replay as mr
    import torch
    if argv[0] == "once":
        cap, info = argv[1], argv[2]
        if not os.path.basename(cap).startswith("opcheck_"):       # an op capsule holds no model class
            mr._model_src(cap)
        rec = torch.load(cap, map_location="cpu", weights_only=False)  # nosec B614 # our capsule: a module
        prep = mr.prepare(torch, rec, "cuda")
        mr.run(torch, rec, "cuda", prep)
        torch.cuda.synchronize()
        try:
            v = torch.cuda.tunable.get_validators()
            v = list(v.items()) if isinstance(v, dict) else [tuple(x) for x in v]
        except Exception:                                              # noqa: BLE001
            v = []
        with open(info, "w") as f:
            json.dump({"validators": v, "arch": torch.cuda.get_device_properties(0).gcnArchName.split(":")[0],
                       "torch": torch.__version__, "module": rec.get("module_name")}, f)
        return 0
    _digest_wrap(mr, torch)
    return mr.main(argv[1:])


# ---- the driver ------------------------------------------------------------------------------------------------

TUNABLE_ENV = ("PYTORCH_TUNABLEOP_", "HIPBLASLT_LOG_")


class Sweep:
    def __init__(self, a):
        self.a = a
        self.out = os.path.abspath(a.out)
        for d in ("runs", "pins", "enum"):
            os.makedirs(os.path.join(self.out, d), exist_ok=True)
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.durations = []
        base = {k: v for k, v in os.environ.items() if not k.startswith(TUNABLE_ENV)}
        self.base_env = base
        self.reserve = 0.0          # seconds kept free at the end of --budget-min

    def log(self, *x):
        print(*x, flush=True)

    def env(self, gpu, **kw):
        e = dict(self.base_env)
        e["HIP_VISIBLE_DEVICES"] = str(gpu)
        e.pop("CUDA_VISIBLE_DEVICES", None)
        e["PYTORCH_TUNABLEOP_ENABLED"] = "1"
        e.update({k: str(v) for k, v in kw.items()})
        return e

    def proc(self, gpu, args, env, logf, timeout):
        t = time.time()
        with open(logf, "w") as fh:
            try:
                p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker"] + args, env=env,
                                   stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        with open(logf, errors="replace") as fh:
            return rc, fh.read(), time.time() - t

    def pool(self, tasks, gpus, fn):
        """Run fn(task, gpu) for every task, one per GPU at a time; a task left when the budget would be passed
        is skipped (fn not called; its result None)."""
        res = [None] * len(tasks)
        nxt = [0]

        def body(g):
            while True:
                with self.lock:
                    if nxt[0] >= len(tasks):
                        return
                    i = nxt[0]
                    nxt[0] += 1
                    est = sorted(self.durations)[len(self.durations) // 2] if self.durations else 60.0
                    if tasks[i].get("budgeted", True) and \
                            time.time() - self.t0 + est > self.a.budget_min * 60 - self.reserve:
                        tasks[i]["skipped"] = True
                        continue
                res[i] = fn(tasks[i], g)
        th = [threading.Thread(target=body, args=(g,)) for g in gpus]
        for t in th:
            t.start()
        for t in th:
            t.join()
        return res

    # -- stages --
    def record(self, gpu):
        info = os.path.join(self.out, "record.json")
        prof = os.path.join(self.out, "record.prof64.log")
        env = self.env(gpu, PYTORCH_TUNABLEOP_TUNING=0, PYTORCH_TUNABLEOP_RECORD_UNTUNED=1,
                       PYTORCH_TUNABLEOP_UNTUNED_FILENAME=os.path.join(self.out, "untuned.csv"),
                       PYTORCH_TUNABLEOP_FILENAME=os.path.join(self.out, "record_none.csv"),
                       HIPBLASLT_LOG_MASK=64, HIPBLASLT_LOG_FILE=prof)
        rc, txt, _ = self.proc(gpu, ["once", self.a.capsule, info], env, os.path.join(self.out, "record.log"), 900)
        if rc != 0 or not os.path.isfile(info):
            return None, "record run failed rc=%s: %s" % (rc, " | ".join(txt.strip().splitlines()[-3:]))
        with open(info) as f:
            meta = json.load(f)
        keys = []
        for uf in sorted(glob.glob(os.path.join(self.out, "untuned*.csv"))):
            with open(uf) as f:
                for op, params, _ in read_results(f.read())[1]:
                    if (op, params) not in keys:
                        keys.append((op, params))
        p = parse_prof(open(prof).read()) if os.path.isfile(prof) else []
        meta["keys"] = keys
        meta["default"] = {}
        for k in keys:
            s = solutions_for(p, k[1])
            meta["default"]["%s,%s" % k] = s.pop() if len(s) == 1 else None
        return meta, None

    def enumerate(self, keys, validators, gpus):
        common = dict(PYTORCH_TUNABLEOP_TUNING=1, PYTORCH_TUNABLEOP_VERBOSE=3, PYTORCH_TUNABLEOP_ROCBLAS_ENABLED=0,
                      PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS=1, PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS=1,
                      PYTORCH_TUNABLEOP_MAX_WARMUP_DURATION_MS=0, PYTORCH_TUNABLEOP_MAX_WARMUP_ITERATIONS=0,
                      PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE=0, PYTORCH_TUNABLEOP_ICACHE_FLUSH_ENABLED=0)
        if validators:      # one process per key, the other keys held at Default
            tasks = [{"key": k, "budgeted": False} for k in keys]
        else:               # no validators to write a file with: one process tunes every key
            tasks = [{"key": None, "budgeted": False}]

        def fn(t, g):
            tag = re.sub(r"[^A-Za-z0-9]+", "_", key_tag(*t["key"])) if t["key"] else "all"
            f = os.path.join(self.out, "enum", "%s.csv" % tag)
            if t["key"]:
                write_results(f, validators, [(k, "Default") for k in keys if k != t["key"]])
            rc, txt, dt = self.proc(g, ["once", self.a.capsule, os.path.join(self.out, "enum", tag + ".json")],
                                    self.env(g, PYTORCH_TUNABLEOP_FILENAME=f, **common),
                                    os.path.join(self.out, "enum", tag + ".log"), self.a.enum_timeout)
            return rc, parse_enum(txt), dt
        res = {}
        for t, r in zip(tasks, self.pool(tasks, gpus, fn)):
            if r is None:
                continue
            rc, en, dt = r
            for k, v in en.items():
                if t["key"] is None or k == t["key"]:
                    v["rc"], v["time"] = rc, dt
                    res[k] = v
        return res

    def replay(self, t, g):
        tag = t["tag"]
        pinf = os.path.join(self.out, "pins", tag + ".csv")
        if t["pins"]:
            write_results(pinf, self.validators, t["pins"])
        prof = os.path.join(self.out, "runs", tag + ".prof64.log")
        env = self.env(g, PYTORCH_TUNABLEOP_TUNING=0, PYTORCH_TUNABLEOP_FILENAME=t.get("file") or pinf,
                       HIPBLASLT_LOG_MASK=64, HIPBLASLT_LOG_FILE=prof)
        args = ["replay", self.a.capsule, "--iters", str(t.get("iters", self.a.iters)), "--contend", self.a.contend]
        args += shlex.split(self.a.replay_args or "")
        rc, txt, dt = self.proc(g, args, env, os.path.join(self.out, "runs", tag + ".log"), self.a.cand_timeout)
        with self.lock:
            self.durations.append(dt)
        rep = parse_replay(txt)
        rep["rc"], rep["time"], rep["gpu"] = rc, dt, g
        rep["prof"] = parse_prof(open(prof).read()) if os.path.isfile(prof) else []
        return rep

    def run(self):
        a = self.a
        gpus = self.gpus()
        self.log("SOLSWEEP capsule=%s contend=%s iters=%d max_per_key=%d gpus=%s out=%s" % (
            a.capsule, a.contend, a.iters, a.max_per_key, ",".join(map(str, gpus)), self.out))
        meta, err = self.record(gpus[0])
        if err:
            self.log("SOLSWEEP_RESULT=ERROR %s" % err)
            return 1
        keys = [k for k in meta["keys"] if not a.keys or re.search(a.keys, "%s,%s" % k)]
        if not meta["keys"]:
            self.log("SOLSWEEP_RESULT=ERROR the module call recorded no TunableOp GEMM (no GEMM, or one TunableOp "
                     "does not cover -- e.g. a fused / scaled / custom-kernel path)")
            return 1
        self.validators = [tuple(v) for v in meta["validators"]]
        for k in meta["keys"]:
            self.log("SOLSWEEP_KEY %s,%s tag=%s default=%s%s" % (k[0], k[1], key_tag(*k), meta["default"]["%s,%s" % k],
                                                                "" if k in keys else " (not swept: --keys)"))
        t_rec = time.time() - self.t0
        cat_box = {}
        cat_th = threading.Thread(target=lambda: cat_box.update(
            names=load_catalog(meta["arch"], os.path.join(self.out, "catalog_%s.json" % meta["arch"]))))
        cat_th.start()
        en = self.enumerate(keys, self.validators, gpus)
        if not self.validators:         # the enumeration's own results files carry them
            for f in glob.glob(os.path.join(self.out, "enum", "*.csv")):
                self.validators = read_results(open(f).read())[0]
                if self.validators:
                    break
        cat_th.join()
        names = cat_box.get("names") or {}
        t_enum = time.time() - self.t0 - t_rec
        self.log("SOLSWEEP_CATALOG arch=%s solutions=%d" % (meta["arch"], len(names)))
        if not self.validators:
            self.log("SOLSWEEP_RESULT=ERROR no TunableOp validators (record and enumeration wrote none): no pin "
                     "file can be written")
            return 1
        # -- select --
        tasks = []
        per_key = {}
        for k in keys:
            e = en.get(k)
            d = meta["default"]["%s,%s" % k]
            if not e or not e["supported"]:
                self.log("SOLSWEEP_ENUM key=%s,%s ERROR no supported hipBLASLt candidate listed (rc=%s)" % (
                    k[0], k[1], e and e.get("rc")))
                continue
            sel = select(d if d in e["supported"] else None, e["supported"], names, a.max_per_key)
            per_key[k] = sel
            self.log("SOLSWEEP_ENUM key=%s,%s supported=%d of %d selected=%d default=%s default_mt=%s time=%.0fs" % (
                k[0], k[1], len(e["supported"]), e["total"], len(sel), d, macro_tile(names.get(d)) or "-",
                e.get("time", 0)))
        if not per_key:
            self.log("SOLSWEEP_RESULT=ERROR no key has candidates")
            return 1
        tasks.append({"tag": "stock_0", "pins": [], "kind": "stock", "budgeted": False})
        tasks.append({"tag": "stock_1", "pins": [], "kind": "stock", "budgeted": False})
        order = []
        for j in range(max(len(v) for v in per_key.values())):        # round-robin over keys: a budget cut is even
            for k, sel in per_key.items():
                if j < len(sel):
                    order.append((k, sel[j]))
        for k, s in order:
            tasks.append({"tag": "%s_%d" % (re.sub(r"[^A-Za-z0-9]+", "_", key_tag(*k)), s), "pins": [(k, sol_name(s))],
                          "kind": "cand", "key": k, "sol": s})
        # the closing wave (pin check x2 + stock x2) is not budgeted: it always runs
        self.log("SOLSWEEP_PLAN candidates=%d (+2 stock, +4 closing) record=%.0fs enumerate=%.0fs" % (
            len(order), t_rec, t_enum))
        reps = self.pool(tasks, gpus, self.replay)
        stock = [r for t, r in zip(tasks, reps) if t["kind"] == "stock" and r]
        return self.analyse(meta, keys, per_key, names, tasks, reps, stock, gpus)

    def gpus(self):
        if self.a.gpus != "all":
            return [int(x) for x in self.a.gpus.split(",")]
        try:
            n = int(subprocess.check_output([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                                            env=self.base_env, text=True).strip().splitlines()[-1])
        except Exception:                                              # noqa: BLE001
            n = 1
        return list(range(max(1, n)))

    def analyse(self, meta, keys, per_key, names, tasks, reps, stock, gpus):
        a = self.a
        if not stock or any(s["verdict"] not in ("WRONG", "CLEAN") for s in stock):
            self.log("SOLSWEEP_RESULT=ERROR the stock replay failed: %s" % " | ".join(
                (s or {}).get("line") or "rc=%s" % (s or {}).get("rc") for s in stock or [None]))
            return 1
        sdig = stock[0]["digest"]
        # which results each key computes: those whose bits move when that key alone is re-pinned
        kres = {k: set() for k in per_key}
        for t, r in zip(tasks, reps):
            if t["kind"] == "cand" and r and r["digest"] and r["verdict"] in ("WRONG", "CLEAN"):
                kres[t["key"]] |= {x for x, h in r["digest"].items() if sdig.get(x) not in (None, h)}
        allres = sorted(stock[0]["results"])
        stock_rate = {}
        for k in per_key:
            if not kres[k]:
                kres[k] = set(allres)
            kv = [key_view(s, kres[k]) for s in stock]
            stock_rate[k] = (sum(v[0] for v in kv if v), sum(v[1] for v in kv if v), sum(v[2] for v in kv if v))
        for i, s in enumerate(stock):
            self.log("SOLSWEEP_STOCK run=%d bad=%d/%d %s time=%.0fs" % (i, s["bad"], s["n"], " ".join(
                "%s:bad=%d,nondet=%d" % (key_tag(*k), *(lambda v: (v[0], v[2]))(key_view(s, kres[k])))
                for k in per_key), s["time"]))
        for k in per_key:
            self.log("SOLSWEEP_KEY_RESULTS %s,%s results=%s" % (k[0], k[1], ",".join(sorted(kres[k]))))
        rows = []
        for t, r in zip(tasks, reps):
            if t["kind"] != "cand":
                continue
            k, s = t["key"], t["sol"]
            dflt = meta["default"]["%s,%s" % k] == s
            row = {"key": k, "sol": s, "default": dflt, "kernel": names.get(s) or "?"}
            if r is None:
                row.update(verdict="SKIPPED", bad=0, n=0, nondet=0, rel=float("nan"))
            elif r["verdict"] not in ("WRONG", "CLEAN"):
                row.update(verdict="ERROR", bad=0, n=0, nondet=0, rel=float("nan"),
                           why=(r["line"] or "rc=%s" % r["rc"]))
            else:
                bad, n, nondet, rel = key_view(r, kres[k]) or (r["bad"], r["n"], 0, float("nan"))
                seen = solutions_for(r["prof"], k[1])
                v = "WRONG" if bad else ("NONDET" if nondet else "CLEAN")
                if s not in seen:
                    v, row["why"] = "UNVERIFIED", "log shows %s" % (",".join(map(str, sorted(seen, key=str))) or "none")
                row.update(verdict=v, bad=bad, n=n, nondet=nondet, rel=rel)
            rows.append(row)
            self.log("SOLSWEEP key=%s,%s sol=%d bad=%d/%d nondet=%d rel=%.4g verdict=%s%s%s kernel=%s" % (
                k[0], k[1], s, row["bad"], row["n"], row["nondet"], row["rel"], row["verdict"],
                " [default]" if dflt else "", " (%s)" % row["why"] if row.get("why") else "", row["kernel"]))
        with open(os.path.join(self.out, "solsweep.json"), "w") as f:
            json.dump({"meta": meta, "rows": [dict(r, key="%s,%s" % r["key"]) for r in rows],
                       "key_results": {"%s,%s" % k: sorted(v) for k, v in kres.items()},
                       "stock": [{kk: s[kk] for kk in ("bad", "n", "results", "line")} for s in stock]}, f, indent=1)
        defaults = {k: meta["default"]["%s,%s" % k] for k in per_key}
        pin_file = os.path.join(self.out, "solsweep_pins.csv")
        again, rounds, check, files = [], 0, None, []
        while True:
            g = self.group(rows, per_key, names, defaults)
            if len(g["pins"]) < len(per_key):
                break
            rounds += 1
            files = write_results(pin_file, self.validators, [(k, sol_name(r["sol"])) for k, r in g["pins"]],
                                  a.ordinals, base=True)
            close = [{"tag": "pincheck%d_%d" % (rounds, i), "pins": [], "file": pin_file, "kind": "pin",
                      "budgeted": False, "iters": 2 * a.iters} for i in range(2)]
            if rounds == 1:     # the stock again, beside the first pin check: the node still reproduces
                close += [{"tag": "stock_again_%d" % i, "pins": [], "kind": "stock", "budgeted": False,
                           "iters": 2 * a.iters} for i in range(2)]
            creps = self.pool(close, gpus, self.replay)
            pc = [r for t, r in zip(close, creps) if t["kind"] == "pin" and r]
            again += [r for t, r in zip(close, creps) if t["kind"] == "stock" and r]
            ok = bool(pc) and all(r["verdict"] in ("WRONG", "CLEAN") for r in pc)
            verified = ok and all(r["sol"] in solutions_for(x["prof"], k[1]) for x in pc for k, r in g["pins"])
            kbad = {k: [key_view(x, kres[k]) for x in pc] for k in per_key} if ok else {}
            pbad, pn = sum(x["bad"] for x in pc), sum(x["n"] for x in pc)
            check = (("ERROR" if not ok else "UNVERIFIED" if not verified else "WRONG" if pbad else "CLEAN"), pbad, pn)
            failing = [k for k in kbad if sum(v[0] for v in kbad[k] if v)]
            self.log("SOLSWEEP_PIN_ROUND %d pins=%s check=%s bad=%d/%d%s" % (
                rounds, ",".join("%s:%d" % (key_tag(*k), r["sol"]) for k, r in g["pins"]), check[0], pbad, pn,
                " failing=%s" % ",".join(key_tag(*k) for k in failing) if failing else ""))
            if not (failing and verified and rounds < a.pin_rounds):
                break
            # a pin that fails its check is a WRONG candidate the sweep's iterations missed: feed it back
            for k, r in g["pins"]:
                if k in failing:
                    r["bad"] += sum(v[0] for v in kbad[k] if v)
                    r["n"] += sum(v[1] for v in kbad[k] if v)
                    r["verdict"], r["why"] = "WRONG", "CLEAN in the sweep, WRONG in pin check %d" % rounds
                    self.log("SOLSWEEP key=%s,%s sol=%d bad=%d/%d nondet=%d rel=%.4g verdict=WRONG%s (%s) kernel=%s" % (
                        k[0], k[1], r["sol"], r["bad"], r["n"], r["nondet"], r["rel"],
                        " [default]" if r["default"] else "", r["why"], r["kernel"]))
        # ISOLATION: every WRONG / NONDET candidate again with the other keys on their checked pins -- a fault of
        # its own stays; one that needed another key's default beside it (a victim, or an interaction) is BESIDE
        if check and check[0] == "CLEAN" and not a.no_isolate:
            sus = [r for r in rows if r["verdict"] in ("WRONG", "NONDET")]
            # and the CLEAN near twins of those (a load hint apart): CLEAN by chance at a rare fault's rate splits
            # a family in two -- 2026-12-17, a twin CLEAN in 300 iterations failed 4 and 8 in 1200
            bt = [set(kernel_tokens(r["kernel"])) for r in sus]
            twins = [r for r in rows if r["verdict"] == "CLEAN" and
                     any(_dist(set(kernel_tokens(r["kernel"])), b) <= TWIN_DIST for b in bt)]
            sus += twins
            pinned = dict(g["pins"])
            it = [{"tag": "iso_%s_%d" % (re.sub(r"[^A-Za-z0-9]+", "_", key_tag(*r["key"])), r["sol"]),
                   "pins": [(k, sol_name(pinned[k]["sol"])) for k in per_key if k != r["key"]] +
                           [(r["key"], sol_name(r["sol"]))],
                   "kind": "iso", "budgeted": False, "iters": 2 * a.iters} for r in sus]
            for r, x in zip(sus, self.pool(it, gpus, self.replay)):
                ok = x and x["verdict"] in ("WRONG", "CLEAN")
                ver = ok and all(r2["sol"] in solutions_for(x["prof"], k[1]) for k, r2 in pinned.items()
                                 if k != r["key"]) and r["sol"] in solutions_for(x["prof"], r["key"][1])
                v = key_view(x, kres[r["key"]]) if ok else None
                if not (ver and v):
                    r["iso"] = "ERROR" if not ok else "UNVERIFIED"
                else:
                    r["iso"] = "%d/%d" % (v[0], v[1])
                    if v[0]:
                        r["verdict"] = "WRONG"
                    elif v[2]:
                        r["verdict"] = "NONDET"
                    elif r["verdict"] != "CLEAN":
                        r["verdict"] = "BESIDE"
                self.log("SOLSWEEP_ISOLATED key=%s,%s sol=%d bad=%s nondet=%s verdict=%s (the other keys on their "
                         "pins; the sweep: bad=%d/%d nondet=%d)" % (
                             r["key"][0], r["key"][1], r["sol"], r["iso"], v[2] if v else "-", r["verdict"],
                             r["bad"], r["n"], r["nondet"]))
            g = self.group(rows, per_key, names, defaults)
        # the stock rate per key over every stock run: what a CLEAN of --iters rules out
        st = stock + again
        pw = []
        for k in per_key:
            if any(r["key"] == k for r in g["bad_side"]):
                kv = [v for v in (key_view(x, kres[k]) for x in st) if v]
                p = power(sum(v[0] for v in kv), sum(v[1] for v in kv), a.iters)
                pw.append("%s:%s" % (key_tag(*k), "%.3f" % p if p is not None else "n/a"))
        if not g["bad_side"]:
            res = "SOLSWEEP_RESULT=ALL_CLEAN n=%d" % len(g["clean"])
        elif not g["clean"]:
            res = "SOLSWEEP_RESULT=ALL_WRONG n=%d sols=%s (the fault is not in the solution choice)" % (
                len(g["bad_side"]), ",".join(str(r["sol"]) for r in g["bad_side"]))
        else:
            res = "SOLSWEEP_RESULT=WRONG_SET n=%d sols=%s nondet=%s beside=%s common=%s families=%s shared=%s" % (
                len(g["bad_side"]), ",".join(str(r["sol"]) for r in g["wrong"]) or "-",
                ",".join(str(r["sol"]) for r in g["nond"]) or "-",
                ",".join(str(r["sol"]) for r in rows if r["verdict"] == "BESIDE") or "-",
                "|".join(g["conj"]) or "NONE(no conjunction of <=3 tokens covers all)",
                "/".join("%s(%d)" % f for f in g["families"]) or "-", ",".join(g["shared"][:12]) or "-")
        res += " clean_pin=%s power=%s stock=%d/%d skipped=%d" % (
            ",".join(g["pin_desc"]), ",".join(pw) or "n/a(stock CLEAN: a CLEAN says only no worse than the default)",
            sum(x["bad"] for x in st), sum(x["n"] for x in st), sum(1 for r in rows if r["verdict"] == "SKIPPED"))
        res += " pin_file=%s" % (pin_file if check else "NONE(a key without a CLEAN candidate)")
        with open(os.path.join(self.out, "solsweep.json"), "w") as f:
            json.dump({"meta": meta, "rows": [dict(r, key="%s,%s" % r["key"]) for r in rows],
                       "key_results": {"%s,%s" % k: sorted(v) for k, v in kres.items()}, "result": res,
                       "pin_check": check, "stock": [{kk: x[kk] for kk in ("bad", "n", "line")} for x in st]},
                      f, indent=1)
        self.log(res)
        if check:
            self.log("SOLSWEEP_PIN_CHECK=%s bad=%d/%d rounds=%d stock_again=%d/%d files=%s" % (
                check[0], check[1], check[2], rounds, sum(x["bad"] for x in again), sum(x["n"] for x in again),
                ",".join(os.path.basename(f) for f in files)))
            self.log("SOLSWEEP_WORKAROUND PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 "
                     "PYTORCH_TUNABLEOP_FILENAME=%s  (torch reads %s on device <d>: ship every %s)" % (
                         pin_file, os.path.basename(ordinal_file(pin_file, "<d>")),
                         os.path.basename(ordinal_file(pin_file, "*"))))
        self.log("SOLSWEEP_TIME total=%.0fs gpus=%d candidates=%d" % (time.time() - self.t0, len(gpus), len(rows)))
        return 0

    def group(self, rows, per_key, names, defaults):
        """WRONG / NONDET / CLEAN rows, the common features, and the pin per key: a CLEAN (bit-identical) row, most
        accurate, then the closest kernel to the default (the least change), then the lowest index."""
        wrong = [r for r in rows if r["verdict"] == "WRONG"]
        nond = [r for r in rows if r["verdict"] == "NONDET"]
        clean = [r for r in rows if r["verdict"] == "CLEAN"]
        bad_side = wrong + (nond if self.a.nondet == "wrong" else [])
        bk, ck = [r["kernel"] for r in bad_side], [r["kernel"] for r in clean]
        conj = common_features(bk, ck)[0] if bad_side and clean else []
        shared = enriched(bk, ck)
        fams = families(bk, ck) if bad_side and clean else []
        pins, desc = [], []
        badt = [set(kernel_tokens(r["kernel"])) for r in wrong + nond]
        sus = {t for t in shared if WEIGHT.get(token_key(t), 1) >= 4} or set(shared)   # the major parameters
        for k in per_key:
            dt = set(kernel_tokens(names.get(defaults.get(k))))
            c = [r for r in clean if r["key"] == k]
            ksus = sus if any(r["key"] == k for r in wrong + nond) else set()    # a key that never failed: least change
            if not c:
                desc.append("%s:NONE" % key_tag(*k))
                continue

            def rank(r):
                t = set(kernel_tokens(r["kernel"]))
                # a near twin of a failing kernel (it differs in a load hint or so) shares its fault until shown
                # otherwise: 2026-12-17, the failing default's twin was CLEAN in 300 iterations, WRONG in 1200
                twin = any(_dist(t, b) <= TWIN_DIST for b in badt)
                # then the fewest of the WRONG set's distinguishing parameters: 2026-12-17, a CLEAN pin sharing
                # them failed 1 in 2400 where one without them did not
                return (twin, sum(WEIGHT.get(token_key(x), 1) for x in t & ksus), float("%.3g" % r["rel"]),
                        _dist(t, dt), r["sol"])
            best = min(c, key=rank)
            pins.append((k, best))
            desc.append("%s:%d" % (key_tag(*k), best["sol"]))
        return {"wrong": wrong, "nond": nond, "clean": clean, "bad_side": bad_side, "conj": conj, "shared": shared,
                "families": fams, "pins": pins, "pin_desc": desc}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--worker"]:
        return worker(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 2)[2],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capsule")
    p.add_argument("--contend", choices=("none", "side-stream", "process"), default="side-stream")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--max-per-key", type=int, default=40)
    p.add_argument("--keys", help="sweep only keys matching this regex (`<op>,<params>`, e.g. '_NT,')")
    p.add_argument("--budget-min", type=float, default=60.0, help="no new candidate after this (minutes)")
    p.add_argument("--gpus", default="all", help="all, or device ids 0,1,..")
    p.add_argument("--out", help="default: $ND_ART/solsweep-<capsule name> (else beside the cwd)")
    p.add_argument("--replay-args", default="", help="more modcheck_replay.py flags (--floor, --contend-with ...)")
    p.add_argument("--ordinals", type=int, default=8, help="device ordinals the shipped pin file is written for")
    p.add_argument("--nondet", choices=("report", "wrong"), default="report",
                   help="NONDET candidates: only reported (default), or grouped with the WRONG ones")
    p.add_argument("--pin-rounds", type=int, default=3, help="pin checks at most: a pin WRONG in its check "
                   "becomes a WRONG candidate and the next CLEAN one is checked")
    p.add_argument("--no-isolate", action="store_true", help="skip re-testing the WRONG / NONDET candidates with "
                   "the other keys on their pins")
    p.add_argument("--enum-timeout", type=float, default=900.0)
    p.add_argument("--cand-timeout", type=float, default=900.0)
    a = p.parse_args(argv)
    a.capsule = os.path.abspath(a.capsule)
    if not a.out:
        stem = os.path.splitext(os.path.basename(a.capsule))[0]
        a.out = os.path.join(os.environ.get("ND_ART") or os.getcwd(), "solsweep-" + stem)
    return Sweep(a).run()


if __name__ == "__main__":
    sys.exit(main())
