#!/usr/bin/env python3
"""Kernel and assembly depth for /mad-profile, /mad-tune and the workflows.

Standard library only. Every subcommand works on one host run directory and
writes its JSON result there, so a later step (or another agent) can read it.

    context   print the --additional-context for a warm-up run (no profiler),
              a dispatch trace, a kernel-counter run, a PC-sampling run or a
              thread trace, all sharing one code-object cache; write the
              counter file
    rank      rank kernels by GPU time from the dispatch trace
    targets   map ranked kernels to editable source files and fusion clusters
    diff      compare baseline vs patched kernel_rank.json before/after
    card      turn the rocprofv3 counter CSVs into a kernel card: duration,
              bytes, MFMA FLOPs, roofline position, bound, instruction mix
    asm       summarize the kernel's code object: registers, LDS, spills,
              occupancy, instruction classes, memory widths, hot loops
    pcsample  summarize rocprofv3 PC samples: hottest instructions and
              stall reasons for the kernel
    threadtrace
              summarize a rocprofv3 --att trace: per compiled variant, where
              its cycles go, and which saved code object that variant is

Usage:

    python3 .claude/skills/mad-common/kernel-tools.py context --mode counters \\
        --group compute --kernel triton_mm --run-dir /var/tmp/mad-kernel/k1 \\
        --context '{"docker_mounts": {...}}'
    python3 .claude/skills/mad-common/kernel-tools.py card --run-dir /var/tmp/mad-kernel/k1
    python3 .claude/skills/mad-common/kernel-tools.py asm --run-dir /var/tmp/mad-kernel/k1
    python3 .claude/skills/mad-common/kernel-tools.py pcsample --run-dir /var/tmp/mad-kernel/k1
    python3 .claude/skills/mad-common/kernel-tools.py threadtrace --run-dir /var/tmp/mad-kernel/k1

Run --mode warm once before the profiled runs: a cold torch.compile under a
profiler spends its time compiling and autotuning, and the autotune candidates
(triton_mm and friends) then dominate the trace.

The method behind the numbers is in kernel-analysis.md next to this file.
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

CONTAINER_DIR = "/mad_kernel"

# One rocprofv3 pass per line. Every counter here was collected on gfx950
# (MI350X, ROCm 7.14) in one run; FETCH_SIZE and WRITE_SIZE each need their own pass.
GROUPS = {
    "compute": [
        "SQ_WAVES SQ_WAVE_CYCLES SQ_BUSY_CYCLES SQ_WAIT_ANY SQ_WAIT_INST_ANY SQ_ACTIVE_INST_VALU GRBM_GUI_ACTIVE",
        "SQ_INSTS_VALU SQ_INSTS_MFMA SQ_INSTS_SALU SQ_INSTS_SMEM SQ_INSTS_LDS SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR",
        "SQ_VALU_MFMA_BUSY_CYCLES SQ_INSTS_VALU_MFMA_MOPS_BF16 SQ_INSTS_VALU_MFMA_MOPS_F16 SQ_INSTS_VALU_MFMA_MOPS_F32 SQ_LDS_BANK_CONFLICT SQ_LDS_IDX_ACTIVE",
        "FETCH_SIZE",
        "WRITE_SIZE",
    ],
    "memory": [
        "SQ_WAVES SQ_WAVE_CYCLES SQ_WAIT_ANY SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR SQ_INSTS_LDS GRBM_GUI_ACTIVE",
        "FETCH_SIZE",
        "WRITE_SIZE",
        "TCC_HIT_sum TCC_MISS_sum TCP_TCC_READ_REQ_sum",
        "SQ_LDS_BANK_CONFLICT SQ_LDS_IDX_ACTIVE SQ_INSTS_VALU_MFMA_MOPS_BF16 SQ_INSTS_VALU_MFMA_MOPS_F16",
    ],
}
MOPS = ("SQ_INSTS_VALU_MFMA_MOPS_BF16", "SQ_INSTS_VALU_MFMA_MOPS_F16",
        "SQ_INSTS_VALU_MFMA_MOPS_F32", "SQ_INSTS_VALU_MFMA_MOPS_F8")

# Public peak HBM bandwidth (TB/s) and dense BF16 matrix throughput (TFLOP/s).
PEAKS_BY_PRODUCT = {
    "MI355X": (8.0, 2516.6), "MI350X": (8.0, 2306.9), "MI325X": (6.0, 1307.4),
    "MI300X": (5.3, 1307.4), "MI300A": (5.3, 980.6), "MI250X": (3.2, 383.0),
    "MI250": (3.2, 362.1), "MI210": (1.6, 181.0),
}
PEAKS_BY_ARCH = {"gfx950": "MI350X", "gfx942": "MI300X", "gfx90a": "MI250X"}
# LDS per CU (KiB), SIMDs per CU, max waves per SIMD, VGPR file per SIMD lane.
ARCH_LIMITS = {
    "gfx950": {"lds_kib": 160, "simds": 4, "max_waves": 8, "vgprs": 512},
    "gfx942": {"lds_kib": 64, "simds": 4, "max_waves": 8, "vgprs": 512},
    "gfx90a": {"lds_kib": 64, "simds": 4, "max_waves": 8, "vgprs": 512},
}
LATENCY_FRACTION = 0.10


def write_json(run_dir: Path, name: str, data: dict) -> None:
    path = run_dir / name
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))
    print(f"wrote {path}", file=sys.stderr)


def parse_context(text: str) -> dict:
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(text)


# ---------------------------------------------------------------- context

SHIM = """#!/bin/bash
# The first python3/python the model script starts runs under rocprofv3. Its
# children inherit the tool through the environment. The bash launcher is not
# profiled: with counters on, a forked bash subshell deadlocks.
self={inside}/shim
real=$(PATH="${{PATH//$self:/}}" command -v "${{0##*/}}")
[ -n "${{MAD_ROCPROF_ACTIVE:-}}" ] && exec "$real" "$@"
export MAD_ROCPROF_ACTIVE=1
exec {profiler} "$real" "$@"
"""


# Imported at interpreter startup via PYTHONPATH. rocprofv3 records no kernel
# dispatches from a process that forks after the tool has loaded, and PyTorch's
# DataLoader forks its workers on Linux. spawn re-execs the interpreter instead.
SITECUSTOMIZE = """\
import multiprocessing

try:
    multiprocessing.set_start_method("spawn")
except RuntimeError:
    pass
"""


# enter.sh runs in the container before the model command. It wraps every PATH
# command whose shebang names python, then execs the command. python and
# python3 are written above and must not be replaced: their $0 is the bare
# name, so they cannot find their own directory the way enter.sh can.
ENTER = """#!/bin/bash
# The bash launcher is not profiled: with counters on, a forked bash subshell
# deadlocks. A MAD run script often starts a console entry point (clip_benchmark,
# torchrun) whose shebang is an absolute python path, so the python shim never
# sees it. Wrap the commands that script names, then exec it. Never wrap the
# profiler itself: its own shebang is python, and a wrapper would profile it.
self=$(CDPATH= cd "$(dirname "$0")" && pwd)
profiler=$(cat "$self/profiler.cmd")
[ -n "$profiler" ] || { echo "kernel-tools shim: $self/profiler.cmd is empty" >&2; exit 1; }
for f in "$self"/*; do
  name=${f##*/}
  case "$name" in
    python|python3|enter.sh|profiler.cmd|sitecustomize.py) continue ;;
  esac
  rm -f "$f"
done
# Call rocprofv3 by absolute path so a PATH shim can never intercept it.
probe=${profiler%% *}
saved=$PATH
PATH=${PATH//$self:/}
found=$(command -v "$probe" 2>/dev/null || true)
PATH=$saved
[ -n "$found" ] && profiler="$found${profiler#"$probe"}"
target=""
for arg in "$@"; do
  case "$arg" in
    *.sh|*.py) [ -f "$arg" ] && target=$arg ;;
  esac
done
if [ -n "$target" ]; then
  script_dir=$(CDPATH= cd "$(dirname "$target")" && pwd)
  for name in $(grep -hoE '[A-Za-z_][A-Za-z0-9_.+-]*' "$target" "$script_dir"/*.sh "$script_dir"/*.py 2>/dev/null | sort -u); do
    case "$name" in
      python|python3|pip|pip3|rocprof|rocprofv2|rocprofv3|rocprofv3-avail) continue ;;
    esac
    cmd=$(command -v "$name" 2>/dev/null || true)
    [ -n "$cmd" ] && [ -f "$cmd" ] && [ -x "$cmd" ] || continue
    [ "$(head -c 2 "$cmd" 2>/dev/null || true)" = "#!" ] || continue
    shebang=$(head -c 180 "$cmd" 2>/dev/null || true)
    case "$shebang" in
      '#!'*python*) ;;
      *) continue ;;
    esac
    quoted=$(printf '%q' "$cmd")
    cat > "$self/$name" << EOF
#!/bin/bash
real=$quoted
[ -n "\\${MAD_ROCPROF_ACTIVE:-}" ] && exec "\\$real" "\\$@"
export MAD_ROCPROF_ACTIVE=1
exec $profiler "\\$real" "\\$@"
EOF
    chmod +x "$self/$name"
  done
fi
export PATH="$self:$PATH"
# sitecustomize.py lives next to this script. A fresh interpreter imports it
# and switches multiprocessing to spawn before the model can fork.
case ":${PYTHONPATH:-}:" in
  *":$self:"*) ;;
  *) export PYTHONPATH="$self${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
exec "$@"
"""


def write_shim(run_dir: Path, profiler: str) -> None:
    shim = run_dir / "shim"
    shim.mkdir(exist_ok=True)
    for name in ("python3", "python"):
        path = shim / name
        path.write_text(SHIM.format(inside=CONTAINER_DIR, profiler=profiler))
        path.chmod(0o755)
    (shim / "profiler.cmd").write_text(profiler + "\n")
    (shim / "sitecustomize.py").write_text(SITECUSTOMIZE)
    enter = shim / "enter.sh"
    enter.write_text(ENTER)
    enter.chmod(0o755)


def move_aside(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        n = 1
        while path.with_name(f"{path.name}.prev-{n}").exists():
            n += 1
        path.rename(path.with_name(f"{path.name}.prev-{n}"))


def cmd_context(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = parse_context(args.context)
    inside = CONTAINER_DIR
    profiler = ["rocprofv3", "--kernel-trace"]
    tool, cmd = "", ""
    out = f"{inside}/rocprof/{args.mode}"
    if args.mode == "warm":
        # Start from an empty cache so the autotune results come from an unprofiled run.
        move_aside(run_dir / "co")
    else:
        # card, rank and pcsample read every CSV under this directory. The
        # container writes it as root; rocprof/ stays ours so it can be renamed.
        (run_dir / "rocprof").mkdir(exist_ok=True)
        move_aside(run_dir / "rocprof" / args.mode)
    if args.mode == "dispatch":
        # A rocprofv3 kernel trace also records kernels replayed from HIP graphs.
        tool = "rocprofv3"
    elif args.mode == "counters":
        (run_dir / "counters.txt").write_text(
            "".join(f"pmc: {line}\n" for line in GROUPS[args.group]))
        profiler += ["-i", f"{inside}/counters.txt"]
        if args.kernel:
            profiler += ["--kernel-include-regex", args.kernel]
        tool = "rocprofv3_compute"
    elif args.mode == "pc_sampling":
        profiler += ["--pc-sampling-beta-enabled", "--pc-sampling-method", "stochastic",
                     "--pc-sampling-unit", "cycles",
                     "--pc-sampling-interval", str(args.interval)]
        tool = "rocprofv3_pc_sampling"
    elif args.mode == "thread_trace":
        if not args.kernel:
            sys.exit("thread_trace needs --kernel, a regex for one kernel. "
                     "An unfiltered --att trace records every launch.")
        # One CU and a short iteration range: a full trace of every launch is
        # gigabytes, and --att records the CU named by --att-target-cu only.
        profiler += ["--att", "--att-target-cu", str(args.att_cu),
                     "--kernel-include-regex", args.kernel,
                     "--kernel-iteration-range", args.iteration_range]
        tool = "rocprofv3"
    if tool:
        # No -o: the default %hostname%/%pid% names keep child processes apart.
        profiler += ["--output-format", "csv", "-d", out, "--"]
        write_shim(run_dir, " ".join(shlex.quote(part) for part in profiler))
        # enter.sh prepends the shim to PATH itself, then execs the model command.
        cmd = f"bash {inside}/shim/enter.sh"

    ctx.setdefault("docker_mounts", {})[inside] = str(run_dir)
    env = ctx.setdefault("docker_env_vars", {})
    env["MAD_CODE_OBJECT_DIR"] = f"{inside}/co"
    if args.serialize:
        # Counter collection can stall a host wait (a synchronize or a copy to
        # the CPU) when the host has queued tens of thousands of tiny launches.
        # Waiting after every launch keeps the queue short.
        env["AMD_SERIALIZE_KERNEL"] = "3"
    env.setdefault("TRITON_CACHE_DIR", f"{inside}/co/triton")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{inside}/co/inductor")
    tools = [t for t in ctx.get("tools", []) if not t.get("name", "").startswith(("rocprof", "rocm_trace_lite"))]
    if tool:
        tools.append({"name": tool, "cmd": cmd} if cmd else {"name": tool})
    # Always set tools: a run from a manifest keeps the previous run's tools
    # when the new context has no tools key.
    ctx["tools"] = tools
    name = ("context.json" if args.mode in ("counters", "pc_sampling", "thread_trace")
            else f"context_{args.mode}.json")
    (run_dir / name).write_text(json.dumps(ctx, indent=2) + "\n")
    print(json.dumps(ctx))


# ---------------------------------------------------------------- card

def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def gpu_agent(run_dir: Path) -> dict:
    for path in sorted(run_dir.rglob("*agent_info.csv")):
        for row in read_csv(path):
            if row.get("Agent_Type") == "GPU":
                return row
    return {}


def peaks(agent: dict, arch: str, bw: float | None, tflops: float | None) -> dict:
    product = agent.get("Product_Name", "")
    key = next((k for k in PEAKS_BY_PRODUCT if k in product), PEAKS_BY_ARCH.get(arch))
    base_bw, base_tf = PEAKS_BY_PRODUCT.get(key, (None, None))
    return {"product": product or key, "hbm_tbps": bw or base_bw,
            "bf16_tflops": tflops or base_tf,
            "source": "override" if (bw or tflops) else "public spec sheet"}


def number(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def collect_counters(run_dir: Path) -> dict:
    """Per kernel variant: counter values per dispatch, durations, launch shape.

    Autotuning launches candidates under the same name, so a variant is the name
    plus its registers, LDS and workgroup size.
    """
    kernels: dict = {}
    files = sorted(run_dir.rglob("*counter_collection.csv"))
    for path in files:
        for row in read_csv(path):
            name = row.get("Kernel_Name", "")
            key = (name,) + tuple(row.get(c) for c in ("VGPR_Count", "Accum_VGPR_Count",
                                                        "LDS_Block_Size", "Workgroup_Size"))
            k = kernels.setdefault(key, {"values": collections.defaultdict(dict),
                                         "durations": {}, "row": row})
            dispatch = (str(path), row.get("Dispatch_Id"))
            value = number(row.get("Counter_Value"))
            if value is not None:
                counter = row.get("Counter_Name")
                k["values"][counter][dispatch] = k["values"][counter].get(dispatch, 0.0) + value
            start, end = number(row.get("Start_Timestamp")), number(row.get("End_Timestamp"))
            if start is not None and end is not None and end > start:
                k["durations"][dispatch] = end - start
    return kernels


def classify(card: dict) -> tuple[str, str]:
    bw, fl = card.get("pct_peak_bandwidth"), card.get("pct_peak_mfma")
    if bw is None or card.get("duration_us") is None:
        return "unknown", "FETCH_SIZE/WRITE_SIZE or the duration is missing"
    fl = fl or 0.0
    if max(bw, fl) < LATENCY_FRACTION * 100:
        return "latency", (f"{bw:.1f}% of peak bandwidth and {fl:.1f}% of peak MFMA: "
                           "neither unit is busy, so launch, occupancy or dependency latency dominates")
    if fl >= bw:
        return "compute", f"{fl:.1f}% of peak MFMA against {bw:.1f}% of peak bandwidth"
    return "bandwidth", f"{bw:.1f}% of peak bandwidth against {fl:.1f}% of peak MFMA"


def build_card(name: str, k: dict, peak: dict) -> dict:
    mean = {c: statistics.fmean(v.values()) for c, v in k["values"].items() if v}
    row = k["row"]
    dispatches = max((len(v) for v in k["values"].values()), default=0)
    durations = list(k["durations"].values())
    card: dict = {
        "kernel": name,
        "dispatches_profiled": dispatches,
        "duration_us": round(statistics.median(durations) / 1000, 3) if durations else None,
        "grid": number(row.get("Grid_Size")), "workgroup": number(row.get("Workgroup_Size")),
        "vgpr": number(row.get("VGPR_Count")), "agpr": number(row.get("Accum_VGPR_Count")),
        "sgpr": number(row.get("SGPR_Count")), "lds_bytes": number(row.get("LDS_Block_Size")),
        "scratch_bytes": number(row.get("Scratch_Size")),
        "counters": {c: round(v, 1) for c, v in sorted(mean.items())},
    }
    ns = statistics.median(durations) if durations else None
    if "FETCH_SIZE" in mean and "WRITE_SIZE" in mean:
        card["bytes"] = (mean["FETCH_SIZE"] + mean["WRITE_SIZE"]) * 1024
    mops = [mean[m] for m in MOPS if m in mean]
    if mops:
        card["mfma_flops"] = 512 * sum(mops)
    if ns:
        if "bytes" in card:
            tbps = card["bytes"] / ns / 1000
            card["achieved_tbps"] = round(tbps, 3)
            if peak["hbm_tbps"]:
                card["pct_peak_bandwidth"] = round(100 * tbps / peak["hbm_tbps"], 2)
        if "mfma_flops" in card:
            tflops = card["mfma_flops"] / ns / 1000
            card["achieved_mfma_tflops"] = round(tflops, 2)
            if peak["bf16_tflops"]:
                card["pct_peak_mfma"] = round(100 * tflops / peak["bf16_tflops"], 2)
    if card.get("bytes") and "mfma_flops" in card:
        card["flops_per_byte"] = round(card["mfma_flops"] / card["bytes"], 2)
        if peak["hbm_tbps"] and peak["bf16_tflops"]:
            card["ridge_flops_per_byte"] = round(peak["bf16_tflops"] / peak["hbm_tbps"], 1)
    waves = mean.get("SQ_WAVES")
    if waves:
        card["per_wave"] = {c.replace("SQ_INSTS_", "").lower(): round(mean[c] / waves, 1)
                            for c in sorted(mean) if c.startswith("SQ_INSTS_") and "MOPS" not in c}
    if mean.get("SQ_WAVE_CYCLES") and "SQ_WAIT_ANY" in mean:
        card["wait_share"] = round(mean["SQ_WAIT_ANY"] / mean["SQ_WAVE_CYCLES"], 3)
    hit, miss = mean.get("TCC_HIT_sum"), mean.get("TCC_MISS_sum")
    if hit is not None and miss is not None and hit + miss > 0:
        card["l2_hit_rate"] = round(hit / (hit + miss), 3)
    if mean.get("SQ_LDS_IDX_ACTIVE") and "SQ_LDS_BANK_CONFLICT" in mean:
        card["lds_bank_conflict_ratio"] = round(mean["SQ_LDS_BANK_CONFLICT"] / mean["SQ_LDS_IDX_ACTIVE"], 3)
    card["bound"], card["bound_reason"] = classify(card)
    return card


def cmd_card(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    kernels = collect_counters(run_dir / "rocprof" / "counters")
    if not kernels:
        sys.exit(f"no *counter_collection.csv under {run_dir}/rocprof/counters")
    agent = gpu_agent(run_dir)
    arch = args.arch or agent.get("Name", "")
    peak = peaks(agent, arch, args.peak_bw, args.peak_tflops)
    cards = [build_card(key[0], k, peak) for key, k in kernels.items()
             if not args.kernel or re.search(args.kernel, key[0])]
    for card in cards:
        card["total_us"] = round((card["duration_us"] or 0) * card["dispatches_profiled"], 1)
    cards.sort(key=lambda c: c["total_us"], reverse=True)
    names = collections.Counter(c["kernel"] for c in cards)
    for card in cards:
        card["variants_with_this_name"] = names[card["kernel"]]
    write_json(run_dir, "kernel_card.json", {"arch": arch, "peaks": peak, "kernels": cards})


# ---------------------------------------------------------------- asm

INSN_CLASSES = (
    ("mfma", ("v_mfma", "v_smfmac")),
    ("agpr_move", ("v_accvgpr",)),
    ("lds", ("ds_",)),
    ("scratch", ("scratch_",)),
    ("vmem", ("global_", "buffer_", "flat_")),
    ("smem", ("s_load", "s_buffer_load", "s_store", "s_buffer_store")),
    ("waitcnt", ("s_waitcnt",)),
    ("barrier", ("s_barrier",)),
    ("branch", ("s_cbranch", "s_branch", "s_setpc", "s_swappc")),
    ("salu", ("s_",)),
    ("valu", ("v_",)),
)
INSN_RE = re.compile(r"^\s+([a-z][a-z0-9_]*)(\s|$)")
LABEL_RE = re.compile(r"^(\.LBB[0-9_]+):")
BRANCH_RE = re.compile(r"^\s+s_c?branch\w*\s+(\.LBB[0-9_]+)")
META_RE = re.compile(r"^\s*-?\s*\.(vgpr_count|agpr_count|sgpr_count|vgpr_spill_count|sgpr_spill_count|"
                     r"group_segment_fixed_size|private_segment_fixed_size|wavefront_size):\s+(\d+)")
OCC_RE = re.compile(r"^; Occupancy: (\d+)")
WIDTH_RE = re.compile(r"(dwordx\d|dword|b128|b96|b64|b32|b16|ubyte|sbyte|ushort|sshort|short|byte|d16\w*)")


def insn_class(op: str) -> str:
    for name, prefixes in INSN_CLASSES:
        if op.startswith(prefixes):
            return name
    return "other"


def mix(ops: list[str]) -> dict:
    counts = collections.Counter(insn_class(op) for op in ops)
    return dict(counts.most_common())


def kernel_body(lines: list[str], name: str) -> list[str]:
    start = next((i for i, l in enumerate(lines) if l.startswith(f"{name}:")), None)
    if start is None:
        return []
    end = next((i for i in range(start, len(lines)) if lines[i].startswith(".Lfunc_end")), len(lines))
    return lines[start:end]


def summarize_amdgcn(path: Path, name: str, limits: dict) -> dict:
    lines = path.read_text(errors="replace").splitlines()
    body = kernel_body(lines, name) or lines
    ops, labels, branches = [], {}, []
    for line in body:
        label = LABEL_RE.match(line)
        if label:
            labels[label.group(1)] = len(ops)
            continue
        m = INSN_RE.match(line)
        if not m or m.group(1).startswith("."):
            continue
        b = BRANCH_RE.match(line)
        if b:
            branches.append((len(ops), b.group(1)))
        ops.append(m.group(1))
    meta: dict = {}
    occupancy = None
    for line in lines:
        m = META_RE.match(line)
        if m:
            meta.setdefault(m.group(1), int(m.group(2)))
        o = OCC_RE.match(line)
        if o:
            occupancy = int(o.group(1))
    sidecar = path.with_suffix(".json")
    triton = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    lds = meta.get("group_segment_fixed_size", 0) + int(triton.get("shared", 0) or 0)
    loops = []
    for at, target in branches:
        if target in labels and labels[target] <= at:
            seg = ops[labels[target]:at + 1]
            loops.append({"label": target, "instructions": len(seg), "mix": mix(seg)})
    loops.sort(key=lambda l: l["instructions"], reverse=True)
    mem_ops = collections.Counter(op for op in ops if insn_class(op) in ("vmem", "lds", "scratch"))
    widths = collections.Counter()
    for op, n in mem_ops.items():
        w = WIDTH_RE.search(op)
        widths[f"{insn_class(op)}:{w.group(1) if w else '?'}"] += n
    waves_per_wg = int(triton.get("num_warps") or 0) or None
    summary = {
        "kernel": name, "source": path.name,
        "instructions": len(ops), "mix": mix(ops),
        "memory_ops": dict(mem_ops.most_common(12)), "memory_widths": dict(widths.most_common()),
        "loops": loops[:3],
        "vgpr": meta.get("vgpr_count"), "agpr": meta.get("agpr_count"), "sgpr": meta.get("sgpr_count"),
        "vgpr_spill": meta.get("vgpr_spill_count"), "sgpr_spill": meta.get("sgpr_spill_count"),
        "scratch_bytes": meta.get("private_segment_fixed_size"), "lds_bytes": lds,
        "waves_per_workgroup": waves_per_wg,
        "compiler_occupancy": occupancy,
    }
    if triton:
        summary["triton"] = {k: triton.get(k) for k in ("num_warps", "num_stages", "waves_per_eu",
                                                          "matrix_instr_nonkdim", "kpack", "shared")}
    summary["occupancy_waves_per_simd"], summary["occupancy_limiter"] = occupancy_estimate(summary, limits)
    return summary


def occupancy_estimate(s: dict, limits: dict) -> tuple[int | None, str]:
    """Waves per SIMD: the lowest of the register, LDS and hardware limits."""
    candidates = {"hardware": limits["max_waves"]}
    regs = (s.get("vgpr") or 0) + (s.get("agpr") or 0)
    if s.get("compiler_occupancy"):
        candidates["registers"] = s["compiler_occupancy"]
    elif regs:
        granule = -(-regs // 8) * 8
        candidates["registers"] = limits["vgprs"] // granule
    if s.get("lds_bytes") and s.get("waves_per_workgroup"):
        wgs = (limits["lds_kib"] * 1024) // s["lds_bytes"]
        candidates["lds"] = (wgs * s["waves_per_workgroup"]) // limits["simds"]
    limiter = min(candidates, key=candidates.get)
    return min(candidates[limiter], limits["max_waves"]), limiter


def disassemble(path: Path, arch: str) -> Path | None:
    tool = os.environ.get("LLVM_OBJDUMP") or shutil.which("llvm-objdump") or "/opt/rocm/llvm/bin/llvm-objdump"
    if not Path(tool).exists() and not shutil.which(tool):
        return None
    out = path.with_suffix(".objdump.s")
    proc = subprocess.run([tool, "-d", f"--mcpu={arch}", str(path)], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    out.write_text(proc.stdout)
    return out


def cmd_asm(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    roots = [Path(p) for p in args.code_objects] or [run_dir / "co"]
    card_path = run_dir / "kernel_card.json"
    card = json.loads(card_path.read_text()) if card_path.exists() else {}
    arch = args.arch or card.get("arch") or "gfx950"
    limits = ARCH_LIMITS.get(arch, ARCH_LIMITS["gfx950"])
    agent = gpu_agent(run_dir)
    if agent.get("Lds_Size_In_Kb"):
        limits = dict(limits, lds_kib=int(agent["Lds_Size_In_Kb"]),
                      simds=int(agent.get("Simd_Per_Cu") or limits["simds"]),
                      max_waves=int(agent.get("Max_Waves_Per_Simd") or limits["max_waves"]))
    target = args.kernel or next((k["kernel"] for k in card.get("kernels", [])), None)
    if not target:
        sys.exit("name the kernel with --kernel, or run `card` first")
    want = next((k for k in card.get("kernels", []) if k["kernel"] == target), {})
    files = [p for r in roots for p in r.rglob(f"{target}.amdgcn")]
    if not files:
        for hsaco in (p for r in roots for p in r.rglob(f"{target}.hsaco")):
            listing = disassemble(hsaco, arch)
            if listing:
                files.append(listing)
    if not files:
        write_json(run_dir, "kernel_asm_summary.json", {
            "kernel": target, "status": "no code object",
            "note": "No .amdgcn or .hsaco with this name under " + ", ".join(map(str, roots))
                    + ". Library kernels (hipBLASLt, rocBLAS, CK) ship inside shared libraries; "
                      "use PC sampling for them."})
        return
    variants = [summarize_amdgcn(p, target, limits) for p in sorted(set(files))]
    seen, unique = set(), []
    for v in variants:
        key = json.dumps({k: v[k] for k in ("mix", "vgpr", "agpr", "lds_bytes")}, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(v)
    matched = [v for v in unique if want.get("vgpr") is None or v["vgpr"] == want.get("vgpr")]
    status = "matched" if len(matched) == 1 else ("ambiguous" if matched else "unmatched")
    write_json(run_dir, "kernel_asm_summary.json", {
        "kernel": target, "arch": arch, "status": status,
        "match_rule": "VGPR count from the counter CSV" if want else "name only",
        "variants_found": len(unique), "variants": matched or unique})


# ---------------------------------------------------------------- pcsample

def cmd_pcsample(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    # Dispatch ids restart in every profiled process, so key them by the file prefix.
    out = run_dir / "rocprof" / "pc_sampling"
    names = {}
    for path in out.rglob("*kernel_trace.csv"):
        prefix = (path.parent, path.name[: -len("kernel_trace.csv")])
        for row in read_csv(path):
            names[prefix + (row.get("Dispatch_Id"),)] = row.get("Kernel_Name", "")
    samples = []
    for path in out.rglob("*pc_sampling*.csv"):
        prefix = (path.parent, path.name.split("pc_sampling")[0])
        for row in read_csv(path):
            row["kernel"] = names.get(prefix + (row.get("Dispatch_Id"),), "?")
            samples.append(row)
    if not samples:
        write_json(run_dir, "kernel_pc_samples.json", {
            "status": "no samples", "note": "No *pc_sampling*.csv under rocprof/pc_sampling"})
        return
    per_kernel = collections.Counter(r["kernel"] for r in samples)
    if args.kernel:
        target = args.kernel
        rows = [r for r in samples if re.search(args.kernel, r["kernel"])]
    else:
        target = next(k for k, _ in per_kernel.most_common() if k != "?") if len(per_kernel) > 1 else "?"
        rows = [r for r in samples if r["kernel"] == target]
    total = len(rows) or 1

    def share(counter: collections.Counter, top: int) -> list:
        return [{"value": v, "samples": n, "share": round(n / total, 3)} for v, n in counter.most_common(top)]

    short = lambda s: s.replace("ROCPROFILER_PC_SAMPLING_INSTRUCTION_", "")
    write_json(run_dir, "kernel_pc_samples.json", {
        "kernel": target, "samples": len(rows),
        "kernels_sampled": {k[:120]: n for k, n in per_kernel.most_common(5)},
        "issued_share": round(sum(r.get("Wave_Issued_Instruction") == "1" for r in rows) / total, 3),
        "stall_reasons": share(collections.Counter(short(r.get("Stall_Reason", "")) for r in rows), 8),
        "instruction_types": share(collections.Counter(short(r.get("Instruction_Type", "")) for r in rows), 8),
        "hot_instructions": share(collections.Counter(r.get("Instruction", "") for r in rows), 12),
    })


# ---------------------------------------------------------------- thread trace

def att_class(instruction: str) -> str | None:
    """Instruction class for one row of a rocprofv3 --att stats CSV."""
    text = instruction.strip()
    if not text or text.startswith(";"):
        return None
    op = text.split()[0]
    if op.startswith("v_mfma"):
        return "mfma"
    if op.startswith("s_waitcnt"):
        return "waitcnt"
    if op.startswith("s_barrier"):
        return "barrier"
    if op.startswith("ds_"):
        return "lds"
    if op.startswith(("buffer_", "global_", "flat_")):
        return "vmem"
    if op.startswith(("s_load", "s_buffer_load")):
        return "smem"
    if op.startswith("v_"):
        return "valu"
    if op.startswith("s_"):
        return "salu"
    return "other"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cmd_threadtrace(args: argparse.Namespace) -> None:
    """Reduce a rocprofv3 --att run to one record per compiled variant.

    Each stats_*.csv is one traced launch. Launches that saved the same code
    object are one variant. The .out files --att writes are matched by content
    to the code objects under co/, which is how two kernels that share a name
    and a register count are told apart.
    """
    run_dir = Path(args.run_dir)
    out = run_dir / "rocprof" / "thread_trace"
    names: dict[str, dict] = {}
    for path in out.rglob("*kernel_trace.csv"):
        for row in read_csv(path):
            names[row.get("Dispatch_Id", "")] = row
    dispatches = []
    for path in sorted(out.rglob("stats_*.csv")):
        rows = read_csv(path)
        kernel = ""
        instructions = []
        code_objs = []
        for row in rows:
            text = row.get("Instruction", "").strip()
            if text.startswith(";") and not kernel:
                kernel = text.lstrip("; ").split()[0]
            if att_class(text):
                instructions.append(row)
                code_objs.append(row.get("CodeObj", ""))
        found = re.search(r"dispatch_(\d+)", path.name)
        dispatch_id = found.group(1) if found else ""
        traced = names.get(dispatch_id, {})
        dispatches.append({
            "dispatch_id": dispatch_id,
            "kernel": traced.get("Kernel_Name") or kernel,
            "kernel_id": traced.get("Kernel_Id", ""),
            "code_objects": tuple(sorted(set(code_objs))),
            "instructions": instructions,
        })
    if args.kernel:
        dispatches = [d for d in dispatches if re.search(args.kernel, d["kernel"])]
    if not dispatches:
        write_json(run_dir, "kernel_thread_trace.json", {
            "status": "no trace",
            "note": "No stats_*.csv under rocprof/thread_trace. "
                    "Run context --mode thread_trace first."})
        return

    cache: dict[str, list[str]] = {}
    for path in (run_dir / "co").rglob("*"):
        if path.is_file() and path.suffix in (".hsaco", ".out", ".co"):
            cache.setdefault(sha256(path), []).append(str(path.relative_to(run_dir)))
    saved = {}
    for path in out.rglob("*.out"):
        found = re.search(r"code_object_id_(\d+)", path.name)
        if found:
            saved[found.group(1)] = path

    groups: dict[tuple, list] = {}
    for dispatch in dispatches:
        groups.setdefault(dispatch["code_objects"], []).append(dispatch)
    variants = []
    for code_objects, items in groups.items():
        per_class: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0])
        per_inst: dict[str, list] = collections.defaultdict(lambda: [0, 0, 0])
        static: collections.Counter = collections.Counter()
        for row in items[0]["instructions"]:
            kind = att_class(row.get("Instruction", ""))
            if kind:
                static[kind] += 1
        for item in items:
            for row in item["instructions"]:
                kind = att_class(row.get("Instruction", ""))
                if not kind:
                    continue
                hit = int(row.get("Hitcount") or 0)
                latency = int(row.get("Latency") or 0)
                stall = int(row.get("Stall") or 0)
                per_class[kind][0] += hit
                per_class[kind][1] += latency
                per_class[kind][2] += stall
                inst = per_inst[row.get("Instruction", "")]
                inst[0] += latency
                inst[1] += stall
                inst[2] += hit
        latency_total = sum(v[1] for v in per_class.values()) or 1
        stall_total = sum(v[2] for v in per_class.values()) or 1
        objects = []
        for code_id in code_objects:
            path = saved.get(code_id)
            if path is None:
                objects.append({"id": code_id})
                continue
            digest = sha256(path)
            objects.append({"id": code_id, "file": path.name, "sha256": digest,
                            "matches": cache.get(digest, [])})
        variants.append({
            "code_objects": list(code_objects),
            "dispatches_traced": len(items),
            "dispatch_ids": [d["dispatch_id"] for d in items],
            "kernel_ids": sorted({d["kernel_id"] for d in items if d["kernel_id"]}),
            "static_instructions": sum(static.values()),
            "static_mfma": static["mfma"],
            "issues": sum(v[0] for v in per_class.values()),
            "latency_cycles": sum(v[1] for v in per_class.values()),
            "stall_cycles": sum(v[2] for v in per_class.values()),
            "by_class": {kind: {"issues": v[0],
                                "latency_share": round(v[1] / latency_total, 3),
                                "stall_share": round(v[2] / stall_total, 3)}
                         for kind, v in sorted(per_class.items(), key=lambda kv: -kv[1][1])},
            "top_instructions": [{"instruction": inst, "latency_share": round(v[0] / latency_total, 3),
                                  "stall_share": round(v[1] / stall_total, 3), "hits": v[2]}
                                 for inst, v in sorted(per_inst.items(), key=lambda kv: -kv[1][0])[:6]],
            "code_object_files": objects,
        })
    kernels = collections.Counter(d["kernel"] for d in dispatches)
    write_json(run_dir, "kernel_thread_trace.json", {
        "status": "ok",
        "kernel": args.kernel or kernels.most_common(1)[0][0],
        "dispatches_traced": len(dispatches),
        "variants": variants,
        "scope": "one compute unit (--att-target-cu); a short kernel-iteration range",
        "device_support": "rocprofv3 documents thread trace for MI200 and MI300. "
                          "The same command completed on gfx950 with rocprofv3 1.3.2.",
    })


# ---------------------------------------------------------------- rank

def cmd_rank(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    traces = sorted((run_dir / "rocprof" / "dispatch").rglob("*kernel_trace.csv"))
    if not traces:
        sys.exit(f"no *kernel_trace.csv under {run_dir}/rocprof/dispatch; run context --mode dispatch first")
    total, count = collections.Counter(), collections.Counter()
    for path in traces:
        for row in read_csv(path):
            try:
                total[row["Kernel_Name"]] += (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1000
            except (KeyError, ValueError):
                continue
            count[row["Kernel_Name"]] += 1
    busy = sum(total.values()) or 1.0
    write_json(run_dir, "kernel_rank.json", {
        "dispatches": sum(count.values()),
        "busy_us": round(busy, 1),
        "kernels": [{"kernel": name, "dispatches": count[name], "total_us": round(us, 1),
                     "avg_us": round(us / count[name], 2), "share_pct": round(100 * us / busy, 1)}
                    for name, us in total.most_common(args.top)],
    })


# ---------------------------------------------------------------- targets / diff

_SOURCE_SUFFIXES = {".py", ".triton", ".hip", ".cu", ".cuh"}
_SKIP_DIRS = {".git", "__pycache__", "build", "dist", "node_modules", ".venv", "venv"}


def _kernel_stem(name: str) -> str:
    """Extract a grep-friendly identifier from a demangled HIP/Triton kernel name."""
    s = name.strip()
    if "(" in s:
        s = s.split("(", 1)[0]
    if "<" in s:
        s = s.split("<", 1)[0]
    s = s.strip().split()[-1]
    if "::" in s:
        s = s.split("::")[-1]
    return s


def _platform_rank(rel_path: str) -> tuple[int, str]:
    """Prefer AMD/ROCm implementations over NVIDIA/XPU/CUDA when multiple exist."""
    low = rel_path.lower().replace("\\", "/")
    parts = set(low.split("/"))
    if parts & {"amd", "rocm", "hip"}:
        return (0, rel_path)
    if parts & {"nvidia", "cuda", "xpu", "cpu", "tpu"}:
        return (2, rel_path)
    return (1, rel_path)


def _iter_source_files(source_dir: Path) -> list[tuple[str, str]]:
    files: list[tuple[str, str]] = []
    for root, dirs, names in os.walk(source_dir):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.endswith(".egg-info"))
        for fname in sorted(names):
            p = Path(root) / fname
            if p.suffix.lower() not in _SOURCE_SUFFIXES:
                continue
            try:
                text = p.read_text(errors="ignore")
            except OSError:
                continue
            files.append((str(p.relative_to(source_dir)), text))
    return files


def cmd_targets(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    rank_path = Path(args.rank) if args.rank else run_dir / "kernel_rank.json"
    if not rank_path.is_file():
        sys.exit(f"no {rank_path}; run kernel-tools.py rank first")
    rank = json.loads(rank_path.read_text())
    source_dir = Path(args.source_dir).resolve()
    if not source_dir.is_dir():
        sys.exit(f"source dir not found: {source_dir}")

    sources = _iter_source_files(source_dir)
    entries = []
    clusters_by_file: dict[str, list[dict]] = collections.defaultdict(list)
    wrapper_names_by_file: dict[str, set[str]] = collections.defaultdict(set)

    for k in rank.get("kernels", []):
        raw_name = k["kernel"]
        stem = _kernel_stem(raw_name)
        def_pat = re.compile(
            rf"(?:^\s*def\s+{re.escape(stem)}\b|__global__\b[^;{{]{{0,160}}\b{re.escape(stem)}\b)",
            re.MULTILINE,
        )
        defining = []
        referencing = []
        for rel, text in sources:
            if stem and stem in text:
                if def_pat.search(text):
                    defining.append(rel)
                else:
                    referencing.append(rel)
        defining.sort(key=_platform_rank)
        referencing.sort(key=_platform_rank)
        editable = bool(defining)
        primary_file = defining[0] if defining else None

        # Also collect public wrapper functions in the primary defining file so we can find callers.
        callers = [
            rel for rel in referencing
            if not (primary_file and _platform_rank(primary_file)[0] == 0 and _platform_rank(rel)[0] == 2)
        ]
        if primary_file:
            wrapper_stem = stem.lstrip("_")
            if wrapper_stem.endswith("_kernel"):
                wrapper_stem = wrapper_stem[: -len("_kernel")]
            if wrapper_stem and len(wrapper_stem) >= 3:
                wrapper_names_by_file[primary_file].add(wrapper_stem)
                call_pat = re.compile(rf"\b{re.escape(wrapper_stem)}\s*\(")
                for rel, text in sources:
                    if rel == primary_file or rel in callers:
                        continue
                    if _platform_rank(rel)[0] == 2 and _platform_rank(primary_file)[0] == 0:
                        continue
                    if wrapper_stem in text and call_pat.search(text):
                        callers.append(rel)
        callers.sort(key=_platform_rank)

        entry = {
            "kernel": raw_name,
            "stem": stem,
            "dispatches": k["dispatches"],
            "total_us": k["total_us"],
            "avg_us": k["avg_us"],
            "share_pct": k["share_pct"],
            "editable": editable,
            "primary_file": primary_file,
            "defining_files": defining[:5],
            "caller_files": callers[:5],
        }
        entries.append(entry)
        if editable and primary_file:
            clusters_by_file[primary_file].append(entry)

    clusters = []
    for fpath, members in clusters_by_file.items():
        combined_share = round(sum(m["share_pct"] for m in members), 1)
        combined_us = round(sum(m["total_us"] for m in members), 1)
        caller_set: list[str] = []
        for m in members:
            for c in m["caller_files"]:
                if c not in caller_set:
                    caller_set.append(c)
        clusters.append({
            "file": fpath,
            "kernels": [m["stem"] for m in members],
            "kernel_count": len(members),
            "combined_share_pct": combined_share,
            "combined_total_us": combined_us,
            "dispatches": [m["dispatches"] for m in members],
            "avg_us": [m["avg_us"] for m in members],
            "caller_files": caller_set[:5],
            "fusion_candidate": len(members) >= 2 or any(m["avg_us"] <= 10.0 for m in members),
        })
    clusters.sort(key=lambda c: (-c["combined_share_pct"], c["file"]))

    selected = None
    if args.kernel:
        needle = args.kernel.lower()
        matching_clusters = [
            c for c in clusters
            if needle in c["file"].lower() or any(needle in kn.lower() for kn in c["kernels"])
        ]
        matching_entries = [
            e for e in entries
            if needle in e["kernel"].lower() or needle in e["stem"].lower()
        ]
        if matching_clusters:
            selected = {"kind": "cluster", **matching_clusters[0]}
        elif matching_entries:
            e = matching_entries[0]
            selected = {"kind": "kernel", "file": e["primary_file"], "kernels": [e["stem"]],
                        "combined_share_pct": e["share_pct"], "caller_files": e["caller_files"],
                        "editable": e["editable"], "fusion_candidate": e["avg_us"] <= 10.0}
    elif clusters:
        selected = {"kind": "cluster", **clusters[0]}

    out = {
        "source_dir": str(source_dir),
        "rank_file": str(rank_path),
        "busy_us": rank.get("busy_us"),
        "dispatches": rank.get("dispatches"),
        "recommended_target": selected,
        "clusters": clusters,
        "kernels": entries,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir, "kernel_targets.json", out)


def cmd_diff(args: argparse.Namespace) -> None:
    base = json.loads(Path(args.baseline).read_text())
    patch = json.loads(Path(args.patched).read_text())
    bmap = {k["kernel"]: k for k in base.get("kernels", [])}
    pmap = {k["kernel"]: k for k in patch.get("kernels", [])}

    ordered = list(dict.fromkeys(list(bmap.keys()) + list(pmap.keys())))
    if args.kernel:
        needle = args.kernel.lower()
        ordered = [k for k in ordered if needle in k.lower() or needle in _kernel_stem(k).lower()]
    else:
        ordered = ordered[: args.top]

    rows = []
    for name in ordered:
        b = bmap.get(name)
        p = pmap.get(name)
        b_us = b["total_us"] if b else 0.0
        p_us = p["total_us"] if p else 0.0
        b_avg = b["avg_us"] if b else 0.0
        p_avg = p["avg_us"] if p else 0.0
        delta_pct = round((p_us - b_us) / b_us * 100, 2) if b_us else None
        speedup = round(b_us / p_us, 3) if b_us and p_us else None
        rows.append({
            "kernel": name,
            "stem": _kernel_stem(name),
            "base_dispatches": b["dispatches"] if b else 0,
            "patched_dispatches": p["dispatches"] if p else 0,
            "base_avg_us": b_avg,
            "patched_avg_us": p_avg,
            "base_total_us": b_us,
            "patched_total_us": p_us,
            "delta_total_pct": delta_pct,
            "speedup": speedup,
            "base_share_pct": b["share_pct"] if b else 0.0,
            "patched_share_pct": p["share_pct"] if p else 0.0,
        })

    b_busy = base.get("busy_us") or 0.0
    p_busy = patch.get("busy_us") or 0.0
    out = {
        "baseline": str(Path(args.baseline)),
        "patched": str(Path(args.patched)),
        "base_busy_us": b_busy,
        "patched_busy_us": p_busy,
        "busy_delta_pct": round((p_busy - b_busy) / b_busy * 100, 2) if b_busy else None,
        "base_dispatches": base.get("dispatches"),
        "patched_dispatches": patch.get("dispatches"),
        "kernels": rows,
    }
    if args.run_dir:
        Path(args.run_dir).mkdir(parents=True, exist_ok=True)
        write_json(Path(args.run_dir), "kernel_diff.json", out)
    else:
        print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("context", help="additional-context for a kernel-counter or PC-sampling run")
    p.add_argument("--mode", choices=("warm", "dispatch", "counters", "pc_sampling", "thread_trace"),
                   default="counters",
                   help="warm: no profiler, fills the code-object cache; dispatch: rocprofv3 kernel trace on it")
    p.add_argument("--group", choices=sorted(GROUPS), default="compute")
    p.add_argument("--kernel", default="", help="regex passed to --kernel-include-regex")
    p.add_argument("--interval", type=int, default=1048576, help="PC-sampling interval in cycles")
    p.add_argument("--att-cu", type=int, default=1, help="compute unit for --att-target-cu")
    p.add_argument("--iteration-range", default="[1-8]",
                   help="kernel launches --att records, as a rocprofv3 --kernel-iteration-range")
    p.add_argument("--serialize", action="store_true",
                   help="set AMD_SERIALIZE_KERNEL=3 so the host waits after every launch; "
                        "for an eager model whose counter run stalls at a host wait")
    p.add_argument("--run-dir", required=True, help="host directory mounted at " + CONTAINER_DIR)
    p.add_argument("--context", default="", help="base additional-context (weights mount, env vars)")
    p.set_defaults(func=cmd_context)
    p = sub.add_parser("rank", help="kernels by GPU time from the dispatch-mode kernel trace")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--top", type=int, default=20)
    p.set_defaults(func=cmd_rank)
    p = sub.add_parser("targets", help="map ranked kernels to editable source files and fusion clusters")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--source-dir", required=True, help="editable kernel source tree (--kernel-path)")
    p.add_argument("--rank", default="", help="optional path to kernel_rank.json (default <run-dir>/kernel_rank.json)")
    p.add_argument("--kernel", default="", help="optional substring filter for kernel or file")
    p.set_defaults(func=cmd_targets)
    p = sub.add_parser("diff", help="compare baseline vs patched kernel_rank.json")
    p.add_argument("--baseline", required=True, help="baseline kernel_rank.json")
    p.add_argument("--patched", required=True, help="patched kernel_rank.json")
    p.add_argument("--run-dir", default="", help="optional dir to write kernel_diff.json")
    p.add_argument("--kernel", default="", help="optional substring filter")
    p.add_argument("--top", type=int, default=12)
    p.set_defaults(func=cmd_diff)
    for name, func, help_text in (("card", cmd_card, "kernel card from counter CSVs"),
                                  ("asm", cmd_asm, "code-object summary"),
                                  ("pcsample", cmd_pcsample, "PC-sampling summary"),
                                  ("threadtrace", cmd_threadtrace, "rocprofv3 --att summary")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--run-dir", required=True)
        p.add_argument("--kernel", default="")
        p.add_argument("--arch", default="")
        if name == "card":
            p.add_argument("--peak-bw", type=float, help="peak HBM TB/s override")
            p.add_argument("--peak-tflops", type=float, help="peak dense BF16 TFLOP/s override")
        if name == "asm":
            p.add_argument("--code-objects", action="append", default=[],
                           help="directory holding .amdgcn/.hsaco (default <run-dir>/co)")
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
