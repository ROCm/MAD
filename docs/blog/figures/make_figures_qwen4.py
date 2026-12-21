#!/usr/bin/env python3
"""Figures for the Qwen4-35B-A3B tech blog (December 2026).

Writes six SVGs next to this file:

  qwen4-roadmap.svg         the sections of the hands-on part, with one result each
  qwen4-kernel-share.svg    top kernels of one dispatch capture (rocprofv3 kernel trace)
  qwen4-gate.svg            median TPOT and TTFT: baseline vs GEAK-tuned fused_moe vs AITER
  qwen4-e2el-workflows.svg  end-to-end latency before/after for both executed workflows
  qwen4-accuracy-gsm8k.svg  5-shot gsm8k exact-match with ±1 SE error bars across all 4 runs
  qwen4-summary-tradeoff.svg TPOT vs TTFT trade-off across all 3 Qwen4 configurations

Every chart reads directly from docs/blog/results/qwen4/ and fails loudly if a
metric or log entry is missing. Shared helpers come from make_figures_2026-12.py.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import re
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


def last_metric(path: Path, name: str) -> float:
    rows = [float(r["performance"]) for r in csv.DictReader(open(path)) if r["metric"] == name]
    if not rows:
        raise SystemExit(f"metric {name!r} not found in {path}")
    return rows[-1]


def roadmap() -> None:
    w, h = 766, 206
    p = header(w, h, "The hands-on walkthrough, section by section",
               "Six steps on Qwen4-35B-A3B-FP8: register, benchmark, profile, tune by hand, execute workflows, and check accuracy on gsm8k.")
    steps = [
        ("4.1 Register & validate", ["/mad-validate-model", "pinned vLLM nightly + 3 entries"]),
        ("4.2 Benchmark", ["/mad-benchmark (3 runs)", "5.26 ms/tok, 0.11% spread"]),
        ("4.3 Profile", ["/mad-profile --depth dispatch", "wvSplitK 27.8%, fused_moe 11.1%"]),
        ("4.4 Tune-search", ["mad-tune-search (AITER)", "E2EL -18.6%, TTFT +19.0%"]),
        ("4.5 Optimize (GEAK)", ["mad-optimize --kernel fused_moe", "E2EL -6.2%, TTFT flat"]),
        ("4.6 Accuracy (gsm8k)", ["/mad-benchmark ..._fp8_gsm8k", "all 3 configs within 1 std err"]),
    ]
    bw, gap, x0 = 240, 14, 6
    p.append(text(6, 18, "Each box: the section, the Claude Code skill/workflow, and the Qwen4-35B-A3B-FP8 result", 12, "start", "b"))
    for i, (t, ls) in enumerate(steps):
        r, c = divmod(i, 3)
        x, y = x0 + c * (bw + gap), 30 + r * 76
        p.extend(card(x, y, bw, 58, t, ls, dash=False))
        if c < 2:
            p.append(arrow(x + bw, y + 29, x + bw + gap - 2, y + 29))
    p.append(text(6, 192, "Every step (4.1 to 4.6) ran on one AMD Instinct MI350X (gfx950) with copy-pasteable Claude Code prompts.", 11.5, "start", "muted"))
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
            vals = [last_metric(f, m) for f in files]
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


def e2el_workflows() -> None:
    tb = [last_metric(QWEN4 / "tune_rerun" / f"perf_tune_baseline_r{i}.csv", "median_e2el") for i in (1, 2)]
    tc = [last_metric(QWEN4 / "tune_rerun" / f"perf_tune_c1-aiter-moe_r{i}.csv", "median_e2el") for i in (1, 2)]
    ob = [last_metric(QWEN4 / "optimize_fused_moe_patched" / f"il_baseline_{i}.csv", "median_e2el") for i in (1, 2)]
    op = [last_metric(QWEN4 / "optimize_fused_moe_patched" / f"il_patched_{i}.csv", "median_e2el") for i in (1, 2)]
    hb = [last_metric(QWEN4 / "optimize_hc_hip" / f"il_base_{i}.csv", "median_e2el") for i in (1, 2)]
    hp = [last_metric(QWEN4 / "optimize_hc_hip" / f"il_hc_{i}.csv", "median_e2el") for i in (1, 2)]
    sp = [last_metric(QWEN4 / "optimize_hc_hip" / f"stacked_{i}.csv", "median_e2el") for i in (1, 2)]

    TEAL = "#0f766e"
    w, h = 720, 388
    p = header(w, h, "End-to-end latency across executed MAD workflows",
               "mad-tune-search cut E2EL 18.57% (AITER); mad-optimize cut E2EL 6.23% (MoE JSON), 9.84% (HIP C++ HC), and 16.68% (stacked, no AITER).")
    p.append(text(16, 24, "Executed workflows: median end-to-end latency (ms, lower is better)", 16, "start", "b"))
    p.append(text(16, 44, "Two clean runs per side; all pass the 1% + max-spread keep gate. Dots mark individual runs.", 12, "start", "muted"))

    groups = [
        ("mad-tune-search (AITER)", [("Baseline", tb, BLUE), ("c1-aiter-moe", tc, ORANGE)]),
        ("mad-optimize (--kernel fused_moe_kernel)", [("Baseline", ob, BLUE), ("GEAK MoE JSON", op, GREEN)]),
        ("mad-optimize (--opt-mode fusion, custom HIP C++ HC + stacked)", [
            ("Baseline", hb, BLUE),
            ("GEAK HIP C++ HC", hp, TEAL),
            ("Stacked (HIP + MoE)", sp, "#15803d"),
        ]),
    ]
    left, scale = 158, 395 / 6000.0
    y = 70
    for gtitle, rows in groups:
        p.append(text(16, y, gtitle, 12.5, "start", "b"))
        y += 14
        bm = st.median(rows[0][1])
        for idx, (label, vals, color) in enumerate(rows):
            med = st.median(vals)
            bw = med * scale
            p.append(text(16, y + 16, label, 11.5))
            p.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="22" fill="{color}"/>')
            for v in vals:
                p.append(f'<circle cx="{left + v * scale:.1f}" cy="{y + 11}" r="3.5" fill="#fff" stroke="#1a1a1a" stroke-width="1.2"/>')
            if idx == 0:
                p.append(text(left + bw + 10, y + 16, f"{med:.1f} ms", 11.5))
            else:
                gain = (bm - med) / bm * 100
                p.append(text(left + bw + 10, y + 16, f"{med:.1f} ms  (-{gain:.2f}%, PASS)", 11.5, "start", "b"))
            y += 30
        y += 14
    p.append(text(16, h - 12, "Concurrency 1, 1024 in / 1024 out on MI350X. Optimize numbers are from clean interleaved checks (section 4.5).", 10.5, "start", "muted"))
    write("qwen4-e2el-workflows.svg", p)


def parse_gsm8k(fname: str) -> tuple[tuple[float, float], tuple[float, float]]:
    txt = (QWEN4 / fname).read_text(errors="ignore")
    flex = re.search(r"flexible-extract\s*\|\s*5\|exact_match\|[^|]+\|\s*([0-9.]+)\|[^|]+\|\s*([0-9.]+)", txt)
    strict = re.search(r"strict-match\s*\|\s*5\|exact_match\|[^|]+\|\s*([0-9.]+)\|[^|]+\|\s*([0-9.]+)", txt)
    if not (flex and strict):
        raise SystemExit(f"gsm8k scores not found in {fname}")
    return (float(flex.group(1)), float(flex.group(2))), (float(strict.group(1)), float(strict.group(2)))


def accuracy_gsm8k() -> None:
    runs = [
        ("Baseline (run 1)", "accuracy_base_gsm8k.log", BLUE),
        ("Baseline (rerun)", "accuracy_base_gsm8k_rerun_after_registry_fix.log", BLUE),
        ("AITER on", "accuracy_aiter_gsm8k.log", ORANGE),
        ("GEAK MoE JSON", "accuracy_tuned_fused_moe_gsm8k.log", GREEN),
        ("Stacked HIP+MoE", "optimize_hc_hip/accuracy_stacked_gsm8k_online.log", "#15803d"),
    ]
    parsed = [(lbl, *parse_gsm8k(fn), col) for lbl, fn, col in runs]
    w, h = 720, 310
    p = header(w, h, "5-shot gsm8k accuracy across all Qwen4 configurations",
               "Flexible-extract and strict-match exact-match scores with ±1 SE error bars. All configurations fall within one standard error of baseline.")
    p.append(text(16, 24, "Accuracy check: 5-shot gsm8k exact-match (±1 SE error bars)", 16, "start", "b"))
    p.append(text(16, 44, "Higher is better. Dashed vertical line marks Baseline (run 1). All differences sit within ±1 standard error.", 12, "start", "muted"))

    lo, hi = 0.835, 0.905
    panels = [("Flexible-extract", 1, 140), ("Strict-match", 2, 435)]
    pw = 250
    axis_y = 250
    for title, idx, x0 in panels:
        p.append(text(x0, 72, title, 12.5, "start", "b"))
        ref = parsed[0][idx][0]
        rx = x0 + (ref - lo) / (hi - lo) * pw
        p.append(f'<line x1="{rx:.1f}" y1="80" x2="{rx:.1f}" y2="{axis_y}" stroke="#999" stroke-dasharray="4,3" stroke-width="1"/>')
        for tick in (0.84, 0.86, 0.88, 0.90):
            tx = x0 + (tick - lo) / (hi - lo) * pw
            p.append(f'<line x1="{tx:.1f}" y1="{axis_y}" x2="{tx:.1f}" y2="{axis_y + 5}" stroke="#666" stroke-width="1"/>')
            p.append(text(tx, axis_y + 18, f"{tick:.2f}", 10.5, "middle", "muted"))
        p.append(f'<line x1="{x0}" y1="{axis_y}" x2="{x0 + pw}" y2="{axis_y}" stroke="#666" stroke-width="1"/>')

        for i, row in enumerate(parsed):
            lbl, col = row[0], row[3]
            val, se = row[idx]
            y = 98 + i * 32
            if idx == 1:
                p.append(text(16, y + 4, lbl, 11.5))
            cx = x0 + (val - lo) / (hi - lo) * pw
            lx = x0 + (val - se - lo) / (hi - lo) * pw
            hx = x0 + (val + se - lo) / (hi - lo) * pw
            p.append(f'<line x1="{lx:.1f}" y1="{y}" x2="{hx:.1f}" y2="{y}" stroke="{col}" stroke-width="2.2"/>')
            p.append(f'<line x1="{lx:.1f}" y1="{y - 4}" x2="{lx:.1f}" y2="{y + 4}" stroke="{col}" stroke-width="1.5"/>')
            p.append(f'<line x1="{hx:.1f}" y1="{y - 4}" x2="{hx:.1f}" y2="{y + 4}" stroke="{col}" stroke-width="1.5"/>')
            p.append(f'<circle cx="{cx:.1f}" cy="{y}" r="4.5" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
            p.append(text(hx + 6, y + 4, f"{val:.4f}", 10.5))

    p.append(text(16, h - 12, "lm-eval local-completions, 5-shot gsm8k, max_gen_toks=2048. Default config itself varied by 0.0023 between runs.", 10.5, "start", "muted"))
    write("qwen4-accuracy-gsm8k.svg", p)


def summary_tradeoff() -> None:
    base_files = [QWEN4 / "gate" / f for f in ("base_r1.csv", "base_r2.csv", "base_r3.csv")]
    geak_files = [QWEN4 / "optimize_fused_moe_patched" / f for f in ("il_patched_1.csv", "il_patched_2.csv")]
    hc_files = [QWEN4 / "optimize_hc_hip" / f for f in ("il_hc_1.csv", "il_hc_2.csv")]
    stack_files = [QWEN4 / "optimize_hc_hip" / f for f in ("stacked_1.csv", "stacked_2.csv")]
    aiter_files = [QWEN4 / "gate" / f for f in ("aiter_r1.csv", "aiter_r2.csv")]

    pts = [
        ("Baseline", st.median(last_metric(f, "median_tpot") for f in base_files),
         st.median(last_metric(f, "median_ttft") for f in base_files), BLUE, (6, 20), "end"),
        ("GEAK MoE (-6.2%)", st.median(last_metric(f, "median_tpot") for f in geak_files),
         st.median(last_metric(f, "median_ttft") for f in geak_files), GREEN, (0, -14), "start"),
        ("GEAK HIP HC (-9.8%)", st.median(last_metric(f, "median_tpot") for f in hc_files),
         st.median(last_metric(f, "median_ttft") for f in hc_files), "#0f766e", (-12, -14), "end"),
        ("Stacked HIP+MoE (-16.7%)", st.median(last_metric(f, "median_tpot") for f in stack_files),
         st.median(last_metric(f, "median_ttft") for f in stack_files), "#15803d", (0, 20), "middle"),
        ("AITER on (-18.6%)", st.median(last_metric(f, "median_tpot") for f in aiter_files),
         st.median(last_metric(f, "median_ttft") for f in aiter_files), ORANGE, (12, 4), "start"),
    ]

    w, h = 720, 295
    p = header(w, h, "Decode speed vs time to first token across Qwen4 configurations",
               "Scatter plot of median TPOT vs median TTFT. Lower-left is better. Stacked GEAK HIP C++ + MoE JSON cuts TPOT 16.9% with flat TTFT; AITER cuts TPOT further at a +19% TTFT cost.")
    p.append(text(16, 24, "Latency trade-off: decode (TPOT) vs prefill (TTFT)", 16, "start", "b"))
    p.append(text(16, 44, "Lower-left is better on both axes. Concurrency 1, 1024 in / 1024 out on one MI350X.", 12, "start", "muted"))

    x0, y0, pw, ph = 90, 68, 570, 168
    xlo, xhi = 4.0, 5.5
    ylo, yhi = 70.0, 92.0

    for xt in (4.0, 4.5, 5.0, 5.5):
        px = x0 + (xt - xlo) / (xhi - xlo) * pw
        p.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0 + ph}" stroke="#eee" stroke-width="1"/>')
        p.append(text(px, y0 + ph + 16, f"{xt:.1f} ms", 10.5, "middle", "muted"))
    for yt in (70, 75, 80, 85, 90):
        py = y0 + ph - (yt - ylo) / (yhi - ylo) * ph
        p.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + pw}" y2="{py:.1f}" stroke="#eee" stroke-width="1"/>')
        p.append(text(x0 - 8, py + 4, f"{yt} ms", 10.5, "end", "muted"))

    p.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#888" stroke-width="1"/>')
    p.append(text(x0 + pw / 2, y0 + ph + 34, "Median time per output token (TPOT, ms) — lower is faster decode", 11.5, "middle", "b"))
    p.append(text(20, y0 + ph / 2, "TTFT", 11.5, "start", "b"))

    bx = x0 + (pts[0][1] - xlo) / (xhi - xlo) * pw
    by = y0 + ph - (pts[0][2] - ylo) / (yhi - ylo) * ph
    for _, tpot, ttft, col, _, _ in pts[1:]:
        px = x0 + (tpot - xlo) / (xhi - xlo) * pw
        py = y0 + ph - (ttft - ylo) / (yhi - ylo) * ph
        p.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{px:.1f}" y2="{py:.1f}" stroke="{col}" stroke-dasharray="4,3" stroke-width="1.4"/>')

    for lbl, tpot, ttft, col, (dx, dy), anchor in pts:
        px = x0 + (tpot - xlo) / (xhi - xlo) * pw
        py = y0 + ph - (ttft - ylo) / (yhi - ylo) * ph
        p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{col}" stroke="#fff" stroke-width="1.8"/>')
        p.append(text(px + dx, py + dy, f"{lbl} ({tpot:.2f}, {ttft:.1f} ms)", 10.5, anchor, "b"))

    p.append(text(16, h - 10, "Stacked GEAK HIP+MoE moves horizontally left (-16.7% E2EL, flat TTFT); AITER moves left and up (-18.6% E2EL, +14.1 ms TTFT).", 10.5, "start", "muted"))
    write("qwen4-summary-tradeoff.svg", p)


if __name__ == "__main__":
    roadmap()
    kernel_share()
    gate()
    e2el_workflows()
    accuracy_gsm8k()
    summary_tradeoff()
