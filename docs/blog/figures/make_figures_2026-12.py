#!/usr/bin/env python3
"""Figures for the reorganized FastWAM hands-on post (December 2026).

Writes six SVGs next to this file:

  mad-overview.svg                    skills, agents, workflows, helpers, runtime
  mad-request-flow.svg                one skill request and one workflow request
  mad-measure-decide.svg              profiling depths, then the keep rule
  hands-on-roadmap.svg                the sections of the hands-on part, with one result each
  latency-ladder-two-sessions.svg     latency medians, Nov 5 run and Dec 15 rerun
  kernel-share-two-captures.svg       warm GEAK dispatch share, Nov 5 and Dec 16 captures

The diagrams are drawn here. The two charts read their numbers from the files
named in `results/README.md`, or from the Nov 5 and Dec 15 transcripts for the
latency rounds, and fail loudly if a kernel name is not found.
"""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

BLUE, ORANGE, FILL, GREEN_FILL, GREEN = "#1f4e79", "#c45911", "#f4f7fb", "#f2f7f2", "#2e6b4f"


# ---------------------------------------------------------------- primitives
def header(w: int, h: int, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'role="img" aria-label="{escape(desc, {chr(34): "&quot;"})}">',
        f"<title>{escape(title)}</title>",
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">'
        f'<path d="M0,0 L7,3 L0,6" fill="{ORANGE}"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:sans-serif;fill:#1a1a1a} .muted{fill:#555} .b{font-weight:600}</style>',
    ]


def text(x, y, s, size=12, anchor="start", cls="", fill=None):
    c = f' class="{cls}"' if cls else ""
    f = f' fill="{fill}"' if fill else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}"{c}{f}>{escape(s)}</text>'


def box(x, y, w, h, fill=FILL, stroke=BLUE, dash=False, rx=7):
    d = ' stroke-dasharray="5 4"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{d}/>'


def arrow(x1, y1, x2, y2, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{ORANGE}" stroke-width="2"{d} '
            'marker-end="url(#arrow)"/>')


def card(x, y, w, h, title, lines, dash=False, fill=FILL, stroke=BLUE, size=11):
    """A box with a bold title and muted lines, centered."""
    out = [box(x, y, w, h, fill=fill, stroke=stroke, dash=dash)]
    cx = x + w / 2
    top = y + 18
    out.append(text(cx, top, title, 12, "middle", "b"))
    for i, line in enumerate(lines):
        out.append(text(cx, top + 16 + i * 14, line, size, "middle", "muted"))
    return out


def write(name: str, parts: list[str]) -> None:
    (HERE / name).write_text("\n".join(parts + ["</svg>", ""]))
    print("wrote", name)


# ------------------------------------------------------------ mad-overview
def overview() -> None:
    w = 780
    p = []
    p.append(box(12, 10, 756, 34, fill="#ffffff"))
    p.append(text(390, 32, "You, in Claude Code, Cursor, or Codex:  /skill-name <args>  or a plain sentence", 12.5, "middle"))
    p.append(arrow(390, 44, 390, 62))

    # column headers
    p.append(text(127, 78, "Skills", 13, "middle", "b"))
    p.append(text(127, 92, "a procedure you start", 11, "middle", "muted"))
    p.append(text(390, 78, "Agents", 13, "middle", "b"))
    p.append(text(390, 92, "carry it out", 11, "middle", "muted"))
    p.append(text(653, 78, "Workflows", 13, "middle", "b"))
    p.append(text(653, 92, "fan it out; Claude Code only", 11, "middle", "muted"))

    sx, sw = 12, 230
    ax, aw = 280, 220
    wx, ww = 540, 228
    rows = [
        ("Add and check", ["/mad-add-model", "/mad-generate-dockerfile", "mad-validate-model"], None, None),
        ("Run and profile", ["/mad-benchmark", "/mad-profile"], "mad-benchmark-runner", ["mad-benchmark-sweep"]),
        ("Tune", ["/mad-tune"], "mad-tuner", ["mad-tune-search", "mad-optimize"]),
        ("Read results", ["mad-report"], "mad-perf-analyst", None),
        ("Project", ["/primus-projection"], None, None),
        ("Numeric Doctor", ["mad-debug-numeric", "mad-validate-examples"], "numeric", None),
    ]
    y = 104
    for title, skills, agent, wfs in rows:
        n = len(skills)
        rh = max(48, 28 + 15 * n)
        p.append(box(sx, y, sw, rh))
        p.append(text(sx + 12, y + 18, title, 12, "start", "b"))
        for i, s in enumerate(skills):
            p.append(text(sx + 12, y + 35 + i * 15, s, 11.5))
        mid = y + rh / 2
        # agent cell
        if agent == "numeric":
            p.append(box(ax, y + 4, aw, rh - 8, dash=True))
            p.append(text(ax + aw / 2, mid - 2, "tools/numeric-doctor/", 11.5, "middle", "b"))
            p.append(text(ax + aw / 2, mid + 13, "own runner, no madengine", 11, "middle", "muted"))
        elif agent:
            p.append(box(ax, y + 4, aw, rh - 8, fill="#ffffff"))
            p.append(text(ax + aw / 2, mid - 2, agent, 12, "middle", "b"))
            sub = {"mad-benchmark-runner": "forked; builds and runs madengine",
                   "mad-tuner": "forked; measure, change, measure",
                   "mad-perf-analyst": "forked; read-only"}[agent]
            p.append(text(ax + aw / 2, mid + 13, sub, 11, "middle", "muted"))
        else:
            p.append(box(ax, y + 4, aw, rh - 8, dash=True, stroke="#8a8a8a"))
            p.append(text(ax + aw / 2, mid + 4, "main session (no fork)", 11.5, "middle", "muted"))
        p.append(arrow(sx + sw, mid, ax - 2, mid))
        # workflow cell
        if wfs:
            wh = 20 * len(wfs) + 12
            wy = mid - wh / 2
            p.append(box(wx, wy, ww, wh, fill=GREEN_FILL, stroke=GREEN))
            for i, s in enumerate(wfs):
                p.append(text(wx + ww / 2, wy + 22 + i * 20, s, 12, "middle", "b"))
            p.append(arrow(wx - 2, mid, ax + aw + 2, mid))
        y += rh + 8

    # helpers + runtime
    y += 4
    p.append(box(12, y, 756, 52, fill="#ffffff"))
    p.append(text(24, y + 20, "Shared helpers", 12, "start", "b"))
    helpers = ["preflight.sh", "mad-run.sh: detached run, GPU lock", "kernel-tools.py", "geak-run.sh", "model_config_validator.py"]
    p.append(text(24, y + 40, "   ·   ".join(helpers), 11, "start", "muted"))
    p.append(arrow(390, y + 52, 390, y + 70))
    y += 72
    chain = [("madengine", "build, run, parse"), ("Docker container", "one per run"), ("AMD Instinct GPU", "MI350X here"), ("perf.csv", "one performance line")]
    cw, gap = 168, 28
    x = 12
    for i, (t, s) in enumerate(chain):
        p.extend(card(x, y, cw, 44, t, [s], fill="#ffffff"))
        if i < len(chain) - 1:
            p.append(arrow(x + cw, y + 22, x + cw + gap - 2, y + 22))
        x += cw + gap
    p.append(text(12, y + 68, "/name starts only when you type it. A plain name also starts on a matching plain request.", 11, "start", "muted"))
    p.append(text(12, y + 83, "Dashed boxes run outside an agent fork.", 11, "start", "muted"))
    h = y + 96
    head = header(w, h, "MAD skills, agents, and workflows",
                  "You start a skill or a workflow. Skills fork to three agents or run in the main session. "
                  "Workflows fan out the run and tune jobs. All of them share helper scripts and run madengine in Docker on the GPU.")
    write("mad-overview.svg", head + p)


# -------------------------------------------------------- mad-request-flow
def request_flow() -> None:
    w, h = 806, 330
    p = header(w, h, "One skill request and one workflow request",
               "A skill passes pre-flight, forks to an agent, starts a detached run behind the GPU lock, and ends in a perf.csv row. "
               "A workflow takes JSON args, resolves tags, plans, and only executes when asked.")
    bw, gap, x0 = 146, 16, 6

    def row(y, label, steps, tint=None, plan_dash=None):
        p.append(text(x0, y, label, 13, "start", "b"))
        for i, (t, l1, l2) in enumerate(steps):
            x = x0 + i * (bw + gap)
            kw = dict(fill=tint) if tint else {}
            if tint:
                kw["stroke"] = GREEN
            p.extend(card(x, y + 12, bw, 66, t, [l1, l2], dash=(plan_dash == i), **kw))
            if i < len(steps) - 1:
                p.append(arrow(x + bw, y + 45, x + bw + gap - 2, y + 45))

    row(26, "A skill:  /mad-benchmark pyt_fam_fastwam_latency", [
        ("1  Pre-flight", "preflight.sh checks", "madengine, repo root"),
        ("2  Fork to agent", "mad-benchmark-runner", "builds the command"),
        ("3  Start detached", "mad-run.sh queues on", "the host-wide GPU lock"),
        ("4  madengine run", "build, run container,", "grep performance:"),
        ("5  perf.csv row", "/mad-report reads it,", "read-only"),
    ])
    row(150, "A workflow:  mad-benchmark-sweep", [
        ("1  Workflow tool", "args is a JSON object;", "you approve the start"),
        ("2  Resolve", "madengine discover:", "one cell per model"),
        ("3  Plan", "prints every command;", "the default stops here"),
        ("4  Execute", "execute: true; one cell", "at a time, mad-run.sh"),
        ("5  Synthesize", "parses the results", "into one table"),
    ], tint=GREEN_FILL, plan_dash=2)
    p.append(text(x0, 272, "A run takes minutes to hours and a tool call ends after 10 minutes, so every GPU run is detached and polled", 11.5, "start", "muted"))
    p.append(text(x0, 290, "(mad-run.sh start, then wait until it reports succeeded or failed). The lock makes concurrent runs queue instead of sharing GPUs.", 11.5, "start", "muted"))
    p.append(text(x0, 314, "A skill starts when you type /name. A workflow starts through Claude Code's Workflow tool.", 11.5, "start", "muted"))
    write("mad-request-flow.svg", p)


# ------------------------------------------------------ mad-measure-decide
def measure_decide() -> None:
    w, h = 772, 330
    p = header(w, h, "Look deeper, then decide",
               "Six profiling depths, one profiler per run, from a clean baseline to a thread trace. "
               "A lever is proposed for the kernel's bound, or GEAK edits the kernel; either is measured cleanly and kept only when the gate passes.")
    p.append(text(6, 22, "Look deeper: one profiler per run", 13, "start", "b"))
    depths = [
        ("Baseline", ["clean runs,", "no profiler"]),
        ("Operator", ["TraceLens:", "which PyTorch op"]),
        ("Dispatch", ["rocprofv3 trace:", "which kernel"]),
        ("Kernel", ["counters → card:", "why it is slow"]),
        ("Assembly", ["code object,", "no GPU run"]),
        ("Thread trace", ["per instruction,", "optional"]),
    ]
    bw, gap, x0 = 114, 14, 6
    for i, (t, ls) in enumerate(depths):
        x = x0 + i * (bw + gap)
        p.extend(card(x, 32, bw, 52, t, ls, dash=(i == 5)))
        if i < 5:
            p.append(arrow(x + bw, 58, x + bw + gap - 2, 58))
    p.append(text(6, 104, "The deepest evidence names the kernel's bound: compute, bandwidth, or latency.", 11.5, "start", "muted"))

    p.append(text(6, 140, "Decide: change, measure, gate", 13, "start", "b"))
    p.extend(card(6, 154, 190, 56, "Propose one lever", ["mad-tune-search:", "it must address the bound"]))
    p.extend(card(6, 220, 190, 56, "GEAK edits the kernel", ["mad-optimize: the kernel card", "shapes GEAK's task"], dash=True, fill=GREEN_FILL, stroke=GREEN))
    p.extend(card(262, 186, 150, 56, "Measure cleanly", ["profiler off, ≥ 2 repeats", "per side"]))
    p.extend(card(458, 186, 160, 56, "The gate", ["gain > max(both", "spreads, 1%)"]))
    p.extend(card(664, 186, 102, 56, "Keep or drop", ["drop is the", "default"]))
    p.append(arrow(196, 182, 260, 207))
    p.append(arrow(196, 248, 260, 224))
    p.append(arrow(412, 214, 456, 214))
    p.append(arrow(618, 214, 662, 214))
    p.append(text(6, 306, "Medians, spreads, and the gate are computed in code, not by an agent. A profiled run's number is evidence, not a score.", 11.5, "start", "muted"))
    write("mad-measure-decide.svg", p)


# --------------------------------------------------------- hands-on-roadmap
def roadmap() -> None:
    w, h = 766, 206
    p = header(w, h, "The hands-on part, section by section",
               "Six steps on FastWAM: register, benchmark, profile, keep or drop, check outputs, wrong numbers. Each step names the MAD piece and one result.")
    steps = [
        ("4.2 Register", ["/mad-add-model, /mad-validate-model", "the validator passes"]),
        ("4.3 Benchmark", ["/mad-benchmark, /mad-report", "GEAK is 9.09× faster than eager"]),
        ("4.4 Profile", ["/mad-profile, operator to thread trace", "the top kernel is bandwidth-bound"]),
        ("4.5 Keep or drop", ["/mad-tune and two workflows", "no change is recommended"]),
        ("4.6 Check outputs", ["smokes and rollouts", "37 of 40 eager, 40 of 40 at 2 steps"]),
        ("4.7 Wrong numbers", ["mad-debug-numeric", "a shipped example, not FastWAM"]),
    ]
    bw, gap, x0 = 240, 14, 6
    p.append(text(6, 18, "Each box: the section, the MAD piece, and one result", 12, "start", "b"))
    for i, (t, ls) in enumerate(steps):
        r, c = divmod(i, 3)
        x, y = x0 + c * (bw + gap), 30 + r * 76
        p.extend(card(x, y, bw, 58, t, ls, dash=(i == 5)))
        if c < 2:
            p.append(arrow(x + bw, y + 29, x + bw + gap - 2, y + 29))
    p.append(text(6, 192, "4.2 to 4.6 run on one MI350X. 4.7 runs a shipped example: no FastWAM run produced a bad number.", 11.5, "start", "muted"))
    write("hands-on-roadmap.svg", p)


# ------------------------------------------------ latency-ladder-two-sessions
# Nov 5 run: three interleaved rounds, docs/blog/transcripts/16-rerun-r6-2026-11-05.txt, lines 10-12.
NOV5_ROUNDS = {
    "eager": [218.486, 227.042, 225.903],
    "compile": [90.262, 94.789, 88.426],
    "geak": [24.848, 24.980, 24.722],
    "geak@2": [10.041, 9.990, 9.952],
}
# Dec 15 rerun: medians of three interleaved rounds (results/perf_rerun_*.csv, outputs/t2-02-report-medians.txt).
DEC15_MEDIAN = {"eager": 224.8177, "compile": 88.4321, "geak": 24.8893, "geak@2": 9.9148}
LABELS = {"eager": "eager", "compile": "compile", "geak": "GEAK", "geak@2": "GEAK, 2 steps"}


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def latency_ladder() -> None:
    w, h = 720, 330
    left, right = 150, 690
    scale = 1.8
    p = header(w, h, "Latency ladder on one MI350X, two sessions",
               "Median latency in milliseconds for four arms. The Nov 5 run has three rounds with a min to max whisker. "
               "The Dec 15 rerun gives medians within 2.1% of the Nov 5 medians.")
    p.append(text(16, 24, "Latency ladder on one MI350X, two sessions", 16, "start", "b"))
    p.append(text(16, 44, "Median of three interleaved rounds, in ms. Lower is better.", 12, "start", "muted"))
    # legend
    p.append(f'<rect x="16" y="56" width="12" height="12" fill="{BLUE}"/>')
    p.append(text(34, 66, "Nov 5 run", 12))
    p.append(f'<rect x="120" y="56" width="12" height="12" fill="{ORANGE}"/>')
    p.append(text(138, 66, "Dec 15 rerun (shared node)", 12))
    y = 84
    for arm in ("eager", "compile", "geak", "geak@2"):
        rounds = NOV5_ROUNDS[arm]
        med = round(median(rounds), 2)
        dec = DEC15_MEDIAN[arm]
        p.append(text(16, y + 28, LABELS[arm], 13))
        for k, (val, color) in enumerate(((med, BLUE), (dec, ORANGE))):
            yy = y + k * 24
            bw = val * scale
            p.append(f'<rect x="{left}" y="{yy}" width="{bw:.1f}" height="18" fill="{color}"/>')
            ratio = median(NOV5_ROUNDS["eager"]) / med if k == 0 else DEC15_MEDIAN["eager"] / dec
            p.append(text(left + bw + 8, yy + 13, f"{val:.2f} ms  ({ratio:.2f}×)", 12))
        y += 56
    p.append(text(16, h - 12, "× is the speedup over eager in the same session. Nov 5 rounds and spreads are in the post's table.", 11.5, "start", "muted"))
    write("latency-ladder-two-sessions.svg", p)


# -------------------------------------------------- kernel-share-two-captures
def share(rank_path: Path) -> tuple[dict[str, tuple[float, int]], int]:
    d = json.loads(rank_path.read_text())
    out = {}
    for k in d["kernels"]:
        out[k["kernel"]] = (k["share_pct"], k["dispatches"])
    return out, d["dispatches"]


KERNELS = [
    ("_fw_skmm_kernel", lambda n: n == "_fw_skmm_kernel"),
    ("_fw_skpost_kernel", lambda n: n == "_fw_skpost_kernel"),
    ("FillFunctor<int> (PyTorch fill)", lambda n: "FillFunctor<int>" in n),
    ("fused addmm + norm", lambda n: n.startswith("triton_tem_fused_add_addmm_mul_native_layer_norm")),
    ("_fw_qrms_attn_kernel", lambda n: n == "_fw_qrms_attn_kernel"),
    ("_fw_attn_kernel", lambda n: n == "_fw_attn_kernel"),
    ("fused addmm + gelu", lambda n: n.startswith("triton_tem_fused_addmm_gelu")),
    ("_fw_pfsk_kernel", lambda n: n == "_fw_pfsk_kernel"),
    ("fused addmm", lambda n: n.startswith("triton_tem_fused_addmm_t_view")),
]


def lookup(table, pred, label):
    hits = [v for k, v in table.items() if pred(k)]
    if len(hits) != 1:
        raise SystemExit(f"{label}: expected one kernel, found {len(hits)}")
    return hits[0]


def kernel_share() -> None:
    nov, nov_n = share(RESULTS / "r6" / "geak_rank.kernel_rank.json")
    dec, dec_n = share(RESULTS / "r7-2026-12-16" / "geak_rank.kernel_rank.json")
    w = 720
    h = 130 + len(KERNELS) * 44
    left, scale = 210, 24.0  # px per percent
    p = header(w, h, "Warm GEAK dispatch, share of GPU kernel time, two captures",
               "Share of GPU kernel time for nine kernels in a Nov 5 and a Dec 16 warm rocprofv3 kernel trace. "
               "_fw_skmm_kernel is first in both. FillFunctor<int> grows from 4.1% to 9.7%.")
    p.append(text(16, 24, "Warm GEAK dispatch: share of GPU kernel time", 16, "start", "b"))
    p.append(text(16, 44, "Two warm rocprofv3 kernel traces. Same model kernels and launch counts in both.", 12, "start", "muted"))
    p.append(f'<rect x="16" y="56" width="12" height="12" fill="{BLUE}"/>')
    p.append(text(34, 66, f"Nov 5 run, {nov_n:,} launches", 12))
    p.append(f'<rect x="250" y="56" width="12" height="12" fill="{ORANGE}"/>')
    p.append(text(268, 66, f"Dec 16 capture, {dec_n:,} launches", 12))
    y = 84
    for label, pred in KERNELS:
        a, _ = lookup(nov, pred, "Nov 5 " + label)
        b, _ = lookup(dec, pred, "Dec 16 " + label)
        p.append(text(16, y + 24, label, 12.5))
        for k, (val, color) in enumerate(((a, BLUE), (b, ORANGE))):
            yy = y + k * 20
            p.append(f'<rect x="{left}" y="{yy}" width="{val*scale:.1f}" height="16" fill="{color}"/>')
            p.append(text(left + val * scale + 6, yy + 12, f"{val:.1f}%", 11.5))
        y += 44
    p.append(text(16, h - 12, "Nine kernels: the top eight of each capture, combined. Launch counts match except FillFunctor<int>: 30,694 vs 67,362.", 11, "start", "muted"))
    write("kernel-share-two-captures.svg", p)


if __name__ == "__main__":
    overview()
    request_flow()
    measure_decide()
    roadmap()
    latency_ladder()
    kernel_share()
