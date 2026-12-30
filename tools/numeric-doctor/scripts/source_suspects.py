#!/usr/bin/env python3
"""Which lines of the run's OWN code change the numbers outside the libraries? (debug-numeric convergence, step 1)

    python3 scripts/source_suspects.py <run script or command words ...> [--root <dir>] [--json f] [--max 40]

A convergence gap is often in the training script, not in a kernel: a gradient hook, a hand-written learning-rate
schedule, a library function replaced at import, a re-implemented module, rank arithmetic in the data sharding --
and most often such code runs only in one of the two configurations (a branch on a flag, an environment variable,
the BLAS / attention backend, the world size). Reading the script for them costs seconds; a seeds wave costs
node-hours. This lists the lines to read, it does not judge them:

  SOURCE_SUSPECT <file>:<line> kind=<kind> cond=<the enclosing if / ternary, or -> | <the line>
  SOURCE_SUSPECTS n=<hits> files=<n> lines=<scanned>

kinds: grad_hook (hooks on tensors / modules / DDP comm), grad_write (.grad assigned or scaled in place),
param_write (parameters written outside the optimizer), lr_write (a param group's lr / betas / eps set by hand),
patch (a torch / library attribute or a forward replaced), autograd (a custom autograd.Function), backend_branch (a
branch on the BLAS / attention / precision backend), env_default (an environment variable with a default: the
setting differs where the variable is unset), rank_math (rank / world size arithmetic: sharding, scaling).

Files: the .py files named in the command or in a shell script it runs (two levels), and the modules they import
from their own directory. Never library code (site-packages / dist-packages): the libraries are the switches'
business. No torch: runs on the login node.
"""
import argparse
import json
import os
import re
import sys

KINDS = [
    ("grad_hook", r"\bregister_(?:post_accumulate_grad_|full_backward_(?:pre_)?|backward_)?hook\s*\(|register_comm_hook\s*\("),
    ("grad_write", r"\.grad\s*=[^=]|\.grad\.(?:mul_|div_|add_|sub_|copy_|clamp_|zero_|lerp_)\s*\(|\.grad\s*[*/+-]="),
    ("param_write", r"\b(?:p|param|w|weight)\.data\s*(?:=[^=]|\.(?:copy_|add_|mul_|sub_|lerp_)\s*\()|"
                    r"torch\._foreach_(?:add|mul|lerp|copy)_\s*\("),
    ("lr_write", r"""\[\s*['"](?:lr|betas|eps|weight_decay|momentum)['"]\s*\]\s*=[^=]"""),
    ("patch", r"^\s*(?:torch|transformers|transformer_engine|apex|flash_attn|aiter|megatron)(?:\.\w+)+\s*=[^=]|"
              r"\bsetattr\s*\(\s*(?:torch|transformers|transformer_engine|megatron)\b|\.forward\s*=[^=]|types\.MethodType\s*\("),
    ("autograd", r"\(\s*(?:torch\.)?autograd\.Function\s*\)"),
    ("backend_branch", r"preferred_blas_library|preferred_linalg_library|allow_tf32|set_float32_matmul_precision|"
                       r"sdp_kernel|sdpa_kernel|enable_(?:flash|mem_efficient|math)_sdp|torch\.version\.hip|"
                       r"get_device_name|get_device_capability|is_bf16_supported"),
    ("env_default", r"""os\.environ\.get\s*\(\s*['"][^'"]+['"]\s*,|os\.getenv\s*\(\s*['"][^'"]+['"]\s*,"""),
    ("rank_math", r"\b(?:rank|world|world_size|local_rank|dp_rank|dp_size)\b\s*[*/%]|"
                  r"[*/%]\s*\b(?:rank|world|world_size|dp_size)\b|get_world_size\(\)\s*[*/]"),
]
_RX = [(k, re.compile(r)) for k, r in KINDS]
_PYREF = re.compile(r"[\w$@{}./-]+\.py\b")
_SHREF = re.compile(r"[\w$@{}./-]+\.sh\b")
_IMP = re.compile(r"^\s*(?:from\s+(\w+)\s+import|import\s+(\w+))", re.M)
_LIB = ("site-packages", "dist-packages")


def _resolve(p, base, root):
    for k in ("$ND_REPO", "${ND_REPO}", "@REPO@"):
        p = p.replace(k, root or "")
    p = p.replace("$PWD", base).replace("${PWD}", base)
    if "$" in p:                                       # $HERE/train.py, ${D}/x.py: try the basename beside the script
        p = os.path.basename(p)
    for c in (p, os.path.join(base, p), os.path.join(root or base, p)):
        if os.path.isfile(c):
            return os.path.realpath(c)
    return None


def files_of(words, root=None):
    """The run's own .py files: named in the command or in shell scripts it runs, plus same-dir imports."""
    base = os.getcwd()
    py, seen_sh, todo = [], set(), []
    for w in words:
        if w.endswith(".sh") or (os.path.isfile(w) and not w.endswith(".py") and open(w, errors="replace").read(2) == "#!"):
            todo.append((w, base, 0))
        elif w.endswith(".py"):
            f = _resolve(w, base, root)
            f and py.append(f)
    text = " ".join(words)
    for m in _PYREF.finditer(text):
        f = _resolve(m.group(0), base, root)
        f and py.append(f)
    while todo:
        w, b, depth = todo.pop()
        f = _resolve(w, b, root)
        if not f or f in seen_sh:
            continue
        seen_sh.add(f)
        src = open(f, errors="replace").read()
        d = os.path.dirname(f)
        for m in _PYREF.finditer(src):
            g = _resolve(m.group(0), d, root)
            g and py.append(g)
        if depth < 1:
            todo += [(m.group(0), d, depth + 1) for m in _SHREF.finditer(src)]
    out, i = [], 0
    py = [p for p in dict.fromkeys(py) if not any(l in p for l in _LIB)]
    while i < len(py):                                 # same-directory imports, transitively
        f = py[i]
        i += 1
        out.append(f)
        d = os.path.dirname(f)
        for m in _IMP.finditer(open(f, errors="replace").read()):
            g = os.path.join(d, (m.group(1) or m.group(2)) + ".py")
            if os.path.isfile(g) and os.path.realpath(g) not in py:
                py.append(os.path.realpath(g))
    return out


def _cond(lines, i):
    """The nearest enclosing `if` / `elif` / ternary that guards line i, as text."""
    line = lines[i]
    t = re.search(r"\bif\b(.+?)\belse\b", line)
    if t:
        return t.group(1).strip()
    ind = len(line) - len(line.lstrip())
    for j in range(i - 1, max(-1, i - 40), -1):
        s = lines[j]
        if not s.strip() or s.lstrip().startswith("#"):
            continue
        k = len(s) - len(s.lstrip())
        if k < ind:
            m = re.match(r"\s*(?:el)?if\b(.+):\s*$", s)
            if m:
                return m.group(1).strip()
            if re.match(r"\s*(?:def|class)\b", s):
                return None
            ind = k
    return None


def scan(files, cap=40):
    hits, n = [], 0
    for f in files:
        lines = open(f, errors="replace").read().splitlines()
        n += len(lines)
        for i, l in enumerate(lines):
            s = l.split("#", 1)[0]
            if not s.strip() or re.match(r"\s*(?:print|log\w*\.\w+|logger\.\w+|warnings\.warn)\s*\(", s):
                continue
            for k, rx in _RX:
                if rx.search(s):
                    hits.append({"file": f, "line": i + 1, "kind": k, "cond": _cond(lines, i), "text": l.strip()[:160]})
                    break
    # guarded lines first: code that runs in one configuration only is the likelier cause of a gap between two
    hits.sort(key=lambda h: (h["cond"] is None, h["file"], h["line"]))
    return hits[:cap], len(hits), n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", nargs="+")
    p.add_argument("--root")
    p.add_argument("--json")
    p.add_argument("--max", type=int, default=40)
    a = p.parse_args(argv)
    files = files_of(a.cmd, a.root)
    hits, total, n = scan(files, a.max)
    for h in hits:
        print("SOURCE_SUSPECT %s:%d kind=%s cond=%s | %s" % (
            os.path.relpath(h["file"]), h["line"], h["kind"], (h["cond"] or "-").replace(" ", "")[:60], h["text"]))
    print("SOURCE_SUSPECTS n=%d%s files=%d lines=%d" % (total, " shown=%d" % len(hits) if total > len(hits) else "",
                                                       len(files), n))
    if a.json:
        json.dump({"files": files, "hits": hits, "total": total}, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
