#!/usr/bin/env python3
"""Figures for the Qwen4-35B-A3B draft (December 2026).

Writes three SVGs next to this file:

  qwen4-roadmap.svg       the sections of the hands-on part, with one result each
  qwen4-kernel-share.svg  top kernels of one dispatch capture (rocprofv3 kernel trace)
  qwen4-gate.svg          median TPOT and TTFT, baseline vs VLLM_ROCM_USE_AITER=1

The two charts read results/qwen4/profile/kernel_rank.json and results/qwen4/gate/*.csv
and fail loudly if a kernel name or a metric is missing. The shared drawing
helpers come from make_figures_2026-12.py.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("mf", HERE / "make_figures_2026-12.py")
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)
header, text, arrow, card, BLUE, ORANGE = mf.header, mf.text, mf.arrow, mf.card, mf.BLUE, mf.ORANGE

QWEN4 = HERE.parent / "results" / "qwen4"


def write(name, parts):
    mf.write(name, parts)


def roadmap() -> None:
    w, h = 766, 206
    p = header(w, h, "The hands-on part, section by section",
               "Seven steps on Qwen4-35B-A3B: workload, register, benchmark, profile, keep or drop, workflows in plan mode, wrong numbers. Each names the MAD piece and one result.")
    steps = [
        ("4.2 Register", ["mad-add-model steps, /mad-validate-model", "the pinned image cannot load it"]),
        ("4.3 Benchmark", ["mad-run.sh and madengine", "5.26 ms per token, three runs"]),
        ("4.4 Profile", ["kernel-tools.py, dispatch depth", "skinny GEMMs and fused_moe lead"]),
        ("4.5 Keep or drop", ["the keep rule, applied by hand", "AITER: 19.1% faster per token"]),
        ("4.6 Workflows, plan mode", ["sweep, tune-search, optimize", "one plan clean, two gaps found"]),
        ("4.7 Wrong numbers", ["mad-debug-numeric", "a shipped example, not Qwen4"]),
    ]
    bw, gap, x0 = 240, 14, 6
    p.append(text(6, 18, "Each box: the section, the MAD piece, and one result", 12, "start", "b"))
    for i, (t, ls) in enumerate(steps):
        r, c = divmod(i, 3)
        x, y = x0 + c * (bw + gap), 30 + r * 76
        p.extend(card(x, y, bw, 58, t, ls, dash=(i == 5)))
        if c < 2:
            p.append(arrow(x + bw, y + 29, x + bw + gap - 2, y + 29))
    p.append(text(6, 192, "4.1 describes the workload. 4.2 to 4.5 ran on one MI350X. 4.7 runs a shipped example.", 11.5, "start", "muted"))
    write("qwen4-roadmap.svg", p)


KERNELS = [
    ("wvSplitK_hf_sml_<__hip_bfloat16, 64, 2,", "wvSplitK skinny GEMM, variant A"),
    ("wvSplitK_hf_sml_<__hip_bfloat16, 64, 1,", "wvSplitK skinny GEMM, variant B"),
    ("fused_moe_kernel", "fused_moe_kernel (Triton MoE)"),
    ("FillFunctor<int>", "FillFunctor<int>"),
    ("topkGating", "topkGating (MoE router)"),
    ("_hc_combine_norm_kernel", "_hc_combine_norm_kernel"),
    ("_hc_silu_kernel", "_hc_silu_kernel"),
    ("_hc_gate_mix_kernel", "_hc_gate_mix_kernel"),
]


def kernel_share() -> None:
    rank = json.loads((QWEN4 / "profile" / "kernel_rank.json").read_text())
    rows = []
    for needle, label in KERNELS:
        hit = [k for k in rank["kernels"] if needle in k["kernel"]]
        if not hit:
            raise SystemExit(f"kernel not found in kernel_rank.json: {needle}")
        rows.append((label, hit[0]["share_pct"], hit[0]["dispatches"], hit[0]["avg_us"]))
    w, h = 720, 60 + 30 * len(rows) + 40
    left, scale = 250, 16.0
    p = header(w, h, "Top kernels in one dispatch capture",
               "Share of GPU kernel time for the top eight kernels in a rocprofv3 kernel trace of the whole Qwen4-35B-A3B-FP8 serve run. "
               "Two skinny GEMM variants take 15.9% and 11.9%, fused_moe_kernel 11.1%.")
    p.append(text(16, 24, "Where kernel time goes, Qwen4-35B-A3B-FP8 on one MI350X", 16, "start", "b"))
    p.append(text(16, 44, "Share of GPU kernel time over the whole profiled run (start-up, graph capture, benchmark).", 12, "start", "muted"))
    y = 62
    for label, share, n, avg in rows:
        p.append(text(16, y + 14, label, 12))
        p.append(f'<rect x="{left}" y="{y}" width="{share * scale:.1f}" height="18" fill="{BLUE}"/>')
        p.append(text(left + share * scale + 6, y + 14, f"{share:.1f}%   avg {avg:.1f} µs, {n / 1e6:.2f} M launches", 11.5))
        y += 30
    p.append(text(16, h - 12, f"{rank['dispatches'] / 1e6:.1f} M dispatches, {rank['busy_us'] / 1e6:.1f} s of kernel time. The profiled run is evidence, not a benchmark score.", 11, "start", "muted"))
    write("qwen4-kernel-share.svg", p)


def metric(f, name):
    return float(next(r["performance"] for r in csv.DictReader(open(QWEN4 / "gate" / f)) if r["metric"] == name))


def gate() -> None:
    base = ["base_r1.csv", "base_r2.csv", "base_r3.csv"]
    cand = ["aiter_r1.csv", "aiter_r2.csv"]
    panels = [("median_tpot", "Time per output token (ms)", 6.0), ("median_ttft", "Time to first token (ms)", 100.0)]
    w, h = 720, 250
    p = header(w, h, "Baseline against VLLM_ROCM_USE_AITER=1",
               "Median time per output token falls from 5.26 to 4.26 ms with AITER on. Median time to first token rises from 74.3 to 88.4 ms. "
               "Three baseline runs and two candidate runs, concurrency 1.")
    p.append(text(16, 24, "Baseline against VLLM_ROCM_USE_AITER=1", 16, "start", "b"))
    p.append(text(16, 44, "Bars are medians; dots are single runs. Lower is better. Concurrency 1, 1024 in, 1024 out.", 12, "start", "muted"))
    for j, (m, title, top) in enumerate(panels):
        x0 = 16 + j * 350
        p.append(text(x0, 72, title, 12.5, "start", "b"))
        for i, (label, files, color) in enumerate((("baseline", base, BLUE), ("AITER on", cand, ORANGE))):
            vals = [metric(f, m) for f in files]
            med = st.median(vals)
            y = 88 + i * 70
            bw = med / top * 220
            p.append(f'<rect x="{x0 + 70}" y="{y}" width="{bw:.1f}" height="26" fill="{color}"/>')
            p.append(text(x0, y + 18, label, 12))
            for v in vals:
                p.append(f'<circle cx="{x0 + 70 + v / top * 220:.1f}" cy="{y + 13}" r="3.5" fill="#fff" stroke="#1a1a1a" stroke-width="1.2"/>')
            p.append(text(x0 + 70 + bw + 14, y + 18, f"{med:.2f}", 12))
            p.append(text(x0 + 70, y + 44, f"{len(vals)} runs", 10.5, "start", "muted"))
    p.append(text(16, h - 12, "The keep rule reads TPOT only: 19.1% against a 1% floor. TTFT is 19% worse, a cost the rule does not weigh.", 11, "start", "muted"))
    write("qwen4-gate.svg", p)


if __name__ == "__main__":
    roadmap()
    kernel_share()
    gate()
