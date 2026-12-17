#!/usr/bin/env python3
"""Figures for the Qwen4-35B-A3B tech blog (December 2026).

Writes three SVGs next to this file:

  qwen4-roadmap.svg       the sections of the hands-on part, with one result each
  qwen4-kernel-share.svg  top kernels of one dispatch capture (rocprofv3 kernel trace)
  qwen4-gate.svg          median TPOT and TTFT: baseline vs GEAK-tuned fused_moe vs AITER

The two charts read results/qwen4/profile/kernel_rank.json, results/qwen4/gate/*.csv,
and results/qwen4/optimize_fused_moe_patched/il_patched_*.csv and fail loudly if a
kernel name or metric is missing. Shared drawing helpers come from make_figures_2026-12.py.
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
header, text, arrow, card, BLUE, ORANGE, GREEN = (
    mf.header, mf.text, mf.arrow, mf.card, mf.BLUE, mf.ORANGE, getattr(mf, "GREEN", "#2e7d32")
)

QWEN4 = HERE.parent / "results" / "qwen4"


def write(name, parts):
    mf.write(name, parts)


def roadmap() -> None:
    w, h = 766, 206
    p = header(w, h, "The hands-on walkthrough, section by section",
               "Six steps on Qwen4-35B-A3B-FP8: register, benchmark, profile, tune by hand, execute workflows, and check accuracy on gsm8k.")
    steps = [
        ("4.2 Register & validate", ["mad-add-model, /mad-validate-model", "pinned vLLM nightly + 3 entries"]),
        ("4.3 Benchmark", ["mad-run.sh and madengine", "5.26 ms/tok, 0.11% spread (3 runs)"]),
        ("4.4 Profile", ["kernel-tools.py, dispatch depth", "wvSplitK 27.8%, fused_moe 11.1%"]),
        ("4.5 Tune: AITER lever", ["keep rule on TPOT + TTFT check", "TPOT -19.1%, TTFT +19.0%"]),
        ("4.6 Workflows executed", ["tune-search & optimize (--kernel)", "AITER +18.6%, GEAK config +6.2%"]),
        ("4.7 Accuracy (gsm8k)", ["lm-eval via accuracy registry entry", "all 3 configs within 1 std error"]),
    ]
    bw, gap, x0 = 240, 14, 6
    p.append(text(6, 18, "Each box: the section, the MAD piece, and the Qwen4-35B-A3B-FP8 result", 12, "start", "b"))
    for i, (t, ls) in enumerate(steps):
        r, c = divmod(i, 3)
        x, y = x0 + c * (bw + gap), 30 + r * 76
        p.extend(card(x, y, bw, 58, t, ls, dash=False))
        if c < 2:
            p.append(arrow(x + bw, y + 29, x + bw + gap - 2, y + 29))
    p.append(text(6, 192, "4.1 introduces the Qwen4-35B-A3B-FP8 workload. Every step (4.2 to 4.7) ran on one AMD Instinct MI350X.", 11.5, "start", "muted"))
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


def metric(path: Path, name: str) -> float:
    return float(next(r["performance"] for r in csv.DictReader(open(path)) if r["metric"] == name))


def gate() -> None:
    base = [QWEN4 / "gate" / f for f in ("base_r1.csv", "base_r2.csv", "base_r3.csv")]
    geak = [QWEN4 / "optimize_fused_moe_patched" / f for f in ("il_patched_1.csv", "il_patched_2.csv")]
    aiter = [QWEN4 / "gate" / f for f in ("aiter_r1.csv", "aiter_r2.csv")]
    panels = [
        ("median_tpot", "Time per output token (ms)", 6.0),
        ("median_ttft", "Time to first token (ms)", 100.0),
    ]
    series = [
        ("Baseline", base, BLUE),
        ("GEAK MoE", geak, GREEN),
        ("AITER on", aiter, ORANGE),
    ]
    w, h = 720, 308
    p = header(w, h, "Baseline vs GEAK-tuned fused_moe vs VLLM_ROCM_USE_AITER=1",
               "Median TPOT drops from 5.26 ms to 4.93 ms with GEAK's tuned MoE config (TTFT flat at 76.2 ms) and to 4.26 ms with AITER on (TTFT rises to 88.4 ms).")
    p.append(text(16, 24, "Qwen4-35B-A3B-FP8: Baseline vs GEAK MoE config vs AITER", 16, "start", "b"))
    p.append(text(16, 44, "Bars are medians; dots are single runs. Lower is better. Concurrency 1, 1024 in, 1024 out.", 12, "start", "muted"))
    for j, (m, title, top) in enumerate(panels):
        x0 = 16 + j * 350
        p.append(text(x0, 72, title, 12.5, "start", "b"))
        for i, (label, files, color) in enumerate(series):
            vals = [metric(f, m) for f in files]
            med = st.median(vals)
            y = 88 + i * 66
            bw = med / top * 210
            p.append(f'<rect x="{x0 + 78}" y="{y}" width="{bw:.1f}" height="24" fill="{color}"/>')
            p.append(text(x0, y + 17, label, 12))
            for v in vals:
                p.append(f'<circle cx="{x0 + 78 + v / top * 210:.1f}" cy="{y + 12}" r="3.5" fill="#fff" stroke="#1a1a1a" stroke-width="1.2"/>')
            p.append(text(x0 + 78 + bw + 12, y + 17, f"{med:.2f}", 12))
            p.append(text(x0 + 78, y + 40, f"{len(vals)} runs", 10.5, "start", "muted"))
    p.append(text(16, h - 12, "Both pass the 1% latency gate. GEAK MoE avoids AITER's +19% TTFT cost; all three stay within 1 std err on gsm8k.", 10.5, "start", "muted"))
    write("qwen4-gate.svg", p)


if __name__ == "__main__":
    roadmap()
    kernel_share()
    gate()
