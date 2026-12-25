#!/usr/bin/env python3
"""Debug helpers for the mad-debug workflow (.claude/workflows/mad-debug.js).

Standard library only. The workflow's agents call these subcommands; the
decisions (route, drop point, which cause is supported, what counts as
verified) are made here in code, so a language model only writes them up.

    triage        classify a symptom and a run log: numeric, slowdown,
                  out_of_scope (hang or crash) or unknown; reads priors
    bridge        write a plain run script for a madengine model, so Numeric
                  Doctor can run the model as a `docker run` with no madengine
    curve         per-step throughput from a training log: baseline, the
                  lasting drop point and the shape of the drop
    sample        append one row to a host monitor CSV (amd-smi metric --json
                  and /proc); gpu-monitor.sh calls it every few seconds
    score         apply each slowdown cause's prediction to the curve, the
                  monitor and the in-process probe; rank the supported causes
    intervention  the additional-context (or tag suffix) that tests one cause,
                  and the rocprofv3 windows around the drop
    verify        decide whether an intervention, or a second run, confirms a
                  cause
    lease         admit and record one ticket's runtime, GPU and LLM budget
    card          write result.json, report.md, the Jira and PR drafts and the
                  incident card
    accept        mark one finding as accepted by a person

Usage (from the MAD repo root):

    python3 .claude/skills/mad-common/debug-tools.py triage --log run.log --symptom "loss NaN at step 3000"
    python3 .claude/skills/mad-common/debug-tools.py curve --log run.log --out curve.json
    python3 .claude/skills/mad-common/debug-tools.py score --curve curve.json --monitor monitor.csv --probe probe.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ----------------------------------------------------------------- constants

DROP_PCT = 10.0        # a lasting drop: the rolling median falls this far below the baseline
RECOVER = 0.97         # step-change test: when the rolling median first leaves this band
NEEDED_FACTOR = 1.3    # a run must last this many times the drop step to show it
MIN_POINTS = 10        # fewer steps than this: no curve
SHAPE_STEP_MAX = 3     # a drop that starts within this many steps of leaving the band is a step change
TAIL_FRAC = 0.2        # a lasting drop must cover at least this share of the run (a short noisy tail is not lasting)

# Throughput keys in a training log. A time metric is inverted, so every series
# reads "higher is better" and a drop is always a fall.
METRICS = [
    ("tokens_per_s", r"(?:\btps\b|\btokens?\s*/\s*s(?:ec)?\b|\btokens?_per_s(?:ec|econd)?\b)", True),
    ("samples_per_s", r"(?:\bsamples?\s*/\s*s(?:ec)?\b|\bsamples?_per_s(?:ec|econd)?\b)", True),
    ("tflops", r"\btflops?\b", True),
    ("ms_per_iter", r"(?:\bms\s*/\s*(?:iter|step)\b|\bms_per_(?:iter|step)\b|\bstep_time_ms\b)", False),
]
# Throughput keys in a serving log (vLLM, SGLang). These logs emit periodic engine
# stats without a step number, so matching lines are indexed 1, 2, 3, ... in order.
SERVING_METRICS = [
    ("gen_tokens_per_s (vllm)", r"Avg generation throughput:\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*tokens/s", True),
    ("gen_tokens_per_s (sglang)", r"gen throughput \(token/s\):\s*([0-9][0-9,]*(?:\.[0-9]+)?)", True),
    ("ttft_ms (serving)", r"\bttft\b[\s:=]+([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:ms)?", False),
    ("tpot_ms (serving)", r"\btpot\b[\s:=]+([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:ms)?", False),
]
SERVING_METRIC_NAMES = {name for name, _, _ in SERVING_METRICS}
VALUE = r"[\s:=]+([0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
STEP_RE = re.compile(r"\b(?:step|iter(?:ation)?)\b[\s:=#]*([0-9]+)", re.I)

NUMERIC_RE = re.compile(r"\bnan\b|\binf\b|non-?finite|not finite|nan_step|grad_norm:\s*(?:nan|inf)", re.I)
# tqdm progress bars (Hugging Face Trainer and similar): "9766/100000 [07:22<...".
TQDM_RE = re.compile(r"(?<![\d./])(\d+)/\d+\s*\[")


def _tail_progressing(lines: list[str]) -> bool:
    """True when the log tail shows a step counter moving (two or more distinct values)."""
    seen: set[int] = set()
    for line in lines:
        for rx in (STEP_RE, TQDM_RE):
            m = rx.search(line)
            if m:
                seen.add(int(m.group(1)))
    return len(seen) >= 2
NUMERIC_SYMPTOM_RE = re.compile(
    r"\bnan\b|\binf\b|non-?finite|diverg|explod|wrong\b[\w\s-]{0,25}\b(?:values?|outputs?|tokens?|logits?|results?)|"
    r"garbage|loss spike|parity|non-?determinis", re.I)
HANG_RE = re.compile(r"\bhang\b|\bhung\b|deadlock|watchdog|\bstuck\b|no progress|collective operation timeout", re.I)
OOM_RE = re.compile(r"out of memory|OutOfMemoryError|HIP out of memory|CUDA out of memory|MemoryError|oom-killer|Killed process", re.I)
OOM_SYMPTOM_RE = re.compile(r"\boom\b|out of memory|memory exhaustion|vram full|killed.*memory", re.I)
CRASH_RE = re.compile(r"Traceback \(most recent call last\)|Segmentation fault|core dumped|"
                      r"HIP error|\bAborted\b|use-after-free|illegal memory access", re.I)
SLOW_SYMPTOM_RE = re.compile(r"slow|throughput|degrad|regress|drop|tokens?/s|performance|ttft|tpot|latency", re.I)

CAUSES = ["memory", "throttle", "data", "periodic", "workload", "slow_rank"]
SERVING_CAUSES = ["kv_cache", "throttle", "memory", "host_cpu", "request_mix", "slow_rank"]
ALL_CAUSES = list(dict.fromkeys(CAUSES + SERVING_CAUSES))
CAUSE_TITLES = {
    "memory": "Memory growth or fragmentation",
    "throttle": "Thermal or power throttling",
    "data": "Data loading stalls",
    "periodic": "Periodic work that gets more expensive",
    "workload": "Workload change or recompilation",
    "slow_rank": "Communication or synchronization with one slow rank",
    "kv_cache": "KV cache saturation, preemption or swapping",
    "host_cpu": "Host CPU, tokenization or scheduler stall",
    "request_mix": "Request-mix or prefix-cache drift",
}
EVIDENCE_LEVELS = ["claimed", "self_checked", "verified", "accepted"]
MONITOR_FIELDS = ["t", "gpu", "sclk_mhz", "temp_c", "power_w", "util_pct", "vram_pct",
                  "throttle", "ecc_uncorrectable", "iowait_pct", "proc_rss_mb"]
THROTTLE_KEYS = ["prochot_violation_status", "ppt_violation_status", "socket_thermal_violation_status",
                 "vr_thermal_violation_status", "hbm_thermal_violation_status"]


def die(message: str, code: int = 2) -> None:
    print(f"[debug-tools] {message}", file=sys.stderr)
    sys.exit(code)


def emit(data: dict, out: str | None = None) -> None:
    text = json.dumps(data, indent=2, sort_keys=False) + "\n"
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
    sys.stdout.write(text)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


# -------------------------------------------------------------- curve parsing

def parse_series(lines: list[str], pattern: str | None = None, lower_is_better: bool = False):
    """Return (metric name, higher_is_better, {step: value}) from a training log."""
    if pattern:
        rx = re.compile(pattern)
        pts: dict[int, float] = {}
        for line in lines:
            m = rx.search(line)
            if m:
                pts.setdefault(int(m.group("step")), float(m.group("value").replace(",", "")))
        return "custom", not lower_is_better, pts
    best = None
    for name, key, higher in METRICS:
        rx = re.compile(key + VALUE, re.I)
        pts = {}
        for line in lines:
            step, value = STEP_RE.search(line), rx.search(line)
            if step and value:
                pts.setdefault(int(step.group(1)), float(value.group(1).replace(",", "")))
        if pts and (best is None or len(pts) > len(best[2])):
            best = (name, higher, pts)
    if best:
        return best
    for name, rx_str, higher in SERVING_METRICS:
        rx = re.compile(rx_str, re.I)
        pts = {}
        tick = 0
        for line in lines:
            m = rx.search(line)
            if m:
                tick += 1
                pts[tick] = float(m.group(1).replace(",", ""))
        if pts and (best is None or len(pts) > len(best[2])):
            best = (name, higher, pts)
    return best or (None, True, {})


_SERVING_FIELD_RES = {
    "kv_cache_pct": [
        (re.compile(r"GPU KV cache usage:\s*([0-9]+(?:\.[0-9]+)?)\s*%", re.I), 1.0),
        (re.compile(r"\btoken usage:\s*([0-9]+(?:\.[0-9]+)?)", re.I), 100.0),
    ],
    "waiting_reqs": [
        (re.compile(r"\b(?:Waiting|Pending):\s*([0-9]+)\s*reqs?\b", re.I), 1.0),
        (re.compile(r"#queue-req:\s*([0-9]+)", re.I), 1.0),
    ],
    "running_reqs": [
        (re.compile(r"\bRunning:\s*([0-9]+)\s*reqs?\b", re.I), 1.0),
        (re.compile(r"#running-req:\s*([0-9]+)", re.I), 1.0),
    ],
    "swapped_reqs": [
        (re.compile(r"\bSwapped:\s*([0-9]+)\s*reqs?\b", re.I), 1.0),
    ],
    "prefix_hit_pct": [
        (re.compile(r"Prefix cache hit rate:\s*([0-9]+(?:\.[0-9]+)?)\s*%", re.I), 1.0),
    ],
    "prompt_tps": [
        (re.compile(r"Avg prompt throughput:\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*tokens/s", re.I), 1.0),
    ],
    "tokens": [
        (re.compile(r"#token:\s*([0-9]+)", re.I), 1.0),
    ],
}


def parse_serving_stats(lines: list[str]) -> list[dict]:
    """Extract per-tick engine stats from vLLM or SGLang logs (indexed 1, 2, ...)."""
    rows: list[dict] = []
    tick = 0
    for line in lines:
        row: dict = {}
        for field, patterns in _SERVING_FIELD_RES.items():
            for rx, scale in patterns:
                m = rx.search(line)
                if m:
                    row[field] = float(m.group(1).replace(",", "")) * scale
                    break
        if row:
            tick += 1
            row["step"] = tick
            rows.append(row)
    return rows


def to_rates(pts: dict[int, float], higher: bool) -> dict[int, float]:
    rates = {}
    for step, value in pts.items():
        if higher:
            rates[step] = value
        elif value > 0:
            rates[step] = 1.0 / value
    return rates


def analyze(rates: dict[int, float]) -> dict:
    """Baseline, lasting drop, and shape of a higher-is-better per-step series."""
    steps = sorted(rates)
    out = {"points": len(steps), "first_step": steps[0] if steps else None,
           "last_step": steps[-1] if steps else None, "baseline": None, "drop_step": None,
           "drop_pct": None, "onset_step": None, "shape": "none", "period": None,
           "spike_growth_pct": None, "needed_steps": None, "reason": ""}
    if len(steps) < MIN_POINTS:
        out["reason"] = f"too short: {len(steps)} steps, need {MIN_POINTS}"
        return out
    vals = [rates[s] for s in steps]
    n = len(vals)
    skip = min(2, n // 10)                 # warm-up steps are not healthy yet
    bn = max(5, n // 10)                   # the healthy baseline window
    base = statistics.median(vals[skip:skip + bn])
    out["baseline"] = base
    if base <= 0:
        out["reason"] = "baseline is not positive"
        return out
    low = base * (1 - DROP_PCT / 100)
    w = 3 if n < 50 else 5
    rolling = [statistics.median(vals[max(0, i - w + 1): i + 1]) for i in range(n)]
    below = [r < low for r in rolling]
    start = skip + bn

    drop_i = None
    tail_min = max(MIN_POINTS, int(n * TAIL_FRAC))
    for i in range(start, n - tail_min + 1):
        if below[i] and sum(below[i:]) / (n - i) >= 0.9:
            drop_i = i
            break
    if drop_i is not None:
        post = statistics.median(vals[drop_i:])
        out["drop_step"] = steps[drop_i]
        out["drop_pct"] = round((post - base) / base * 100, 2)
        onset = next(i for i in range(start, drop_i + 1) if rolling[i] < base * RECOVER)
        out["onset_step"] = steps[onset]
        out["shape"] = "step" if drop_i - onset <= SHAPE_STEP_MAX else "ramp"
        if steps[-1] < NEEDED_FACTOR * steps[drop_i]:
            out["needed_steps"] = math.ceil(NEEDED_FACTOR * steps[drop_i])
        out["reason"] = f"lasting drop of {out['drop_pct']}% from step {steps[drop_i]}"
        return out

    # No lasting drop: look at the raw steps for periodic or intermittent dips.
    raw_low = [vals[i] < low for i in range(start, n)]
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(raw_low):
        if raw_low[i]:
            j = i
            while j + 1 < len(raw_low) and raw_low[j + 1]:
                j += 1
            runs.append((i + start, j + start))
            i = j + 1
        else:
            i += 1
    low_frac = sum(raw_low) / len(raw_low) if raw_low else 0.0
    if len(runs) >= 4:  # three dips with near-regular gaps are chance, not a schedule
        starts = [a for a, _ in runs]
        gaps = [b - a for a, b in zip(starts, starts[1:])]
        period = statistics.median(gaps)
        on_schedule = [g for g in gaps if abs(g - period) <= max(2, 0.10 * period)]
        if period and len(on_schedule) >= 0.75 * len(gaps) and low_frac < 0.5:
            depths = [1 - min(vals[a:b + 1]) / base for a, b in runs]
            out["shape"] = "periodic"
            out["period"] = round(period, 1)
            out["spike_growth_pct"] = round((depths[-1] - depths[0]) / depths[0] * 100, 1) if depths[0] > 0 else None
            out["reason"] = f"{len(runs)} dips every {out['period']} steps ({len(on_schedule)}/{len(gaps)} on schedule)"
            return out
    if low_frac >= 0.02 and len(runs) >= 2:
        out["shape"] = "intermittent"
        out["reason"] = f"{len(runs)} isolated dips, {round(low_frac * 100, 1)}% of steps"
    else:
        out["reason"] = "no drop below 90% of the baseline"
    return out


def probe_series(rows: list[dict]) -> dict[int, float]:
    """Tokens per second for each step of the lowest rank in a probe file.

    The log formats differ from model to model; the probe's step, time and token
    count do not. The first step has no earlier step to time against, so it is skipped.
    """
    ranked = [r for r in rows if r.get("step") is not None and r.get("tokens") and r.get("t") is not None]
    if not ranked:
        return {}
    rank = min(r.get("rank", 0) for r in ranked)
    mine = sorted((r for r in ranked if r.get("rank", 0) == rank), key=lambda r: r["step"])
    pts: dict[int, float] = {}
    for prev, cur in zip(mine, mine[1:]):
        dt = cur["t"] - prev["t"]
        if dt > 0 and cur["step"] > prev["step"]:
            pts[cur["step"]] = cur["tokens"] / dt
    return pts


def cmd_curve(args: argparse.Namespace) -> None:
    ranks: dict[str, dict] = {}
    for spec in args.log:
        name, path = split_spec(spec)
        if not Path(path).is_file():
            die(f"log not found: {path}")
        lines = Path(path).read_text(errors="replace").splitlines()
        metric, higher, pts = parse_series(lines, args.pattern, args.lower_is_better)
        source = path
        if not pts and args.probe:
            pts = probe_series(load_probe(args.probe))
            if pts:
                metric, higher, source = "tokens_per_s (probe)", True, args.probe
        summary = analyze(to_rates(pts, higher))
        kind = "serving" if metric in SERVING_METRIC_NAMES else "training"
        summary.update(metric=metric, higher_is_better=higher, workload_kind=kind, log=source)
        ranks[name] = summary
    primary = dict(next(iter(ranks.values())))
    primary["ranks"] = ranks if len(ranks) > 1 else {}
    if not primary["points"]:
        primary["reason"] = "no step lines with a throughput value; pass --pattern with (?P<step>) and (?P<value>)"
    emit(primary, args.out)


def split_spec(spec: str) -> tuple[str, str]:
    m = re.match(r"^([A-Za-z0-9_.-]+)=(.+)$", spec)
    if m and not Path(spec).exists():
        return m.group(1), m.group(2)
    return Path(spec).stem, spec


# -------------------------------------------------------------------- triage

def read_priors(path: Path, route: str, tag: str | None) -> list[dict]:
    if not path.is_file():
        return []
    cards = []
    for line in path.read_text().splitlines():
        try:
            card = json.loads(line)
        except json.JSONDecodeError:
            continue
        if card.get("route") == route and (tag is None or card.get("tag") == tag):
            cards.append(card)
    return cards[-3:]


def cmd_triage(args: argparse.Namespace) -> None:
    lines = Path(args.log).read_text(errors="replace").splitlines() if args.log else []
    symptom = args.symptom or ""
    reasons: list[str] = []
    numeric_hits = sum(1 for line in lines if NUMERIC_RE.search(line))
    if numeric_hits:
        reasons.append(f"{numeric_hits} log lines show NaN, Inf or a non-finite value")
    if NUMERIC_SYMPTOM_RE.search(symptom):
        reasons.append("symptom describes a non-finite or wrong value")
    hang_hits = sum(1 for line in lines if HANG_RE.search(line))
    oom_hits = sum(1 for line in lines if OOM_RE.search(line))
    crash_hits = sum(1 for line in lines if CRASH_RE.search(line) and not OOM_RE.search(line))
    if hang_hits or HANG_RE.search(symptom):
        reasons.append(f"hang evidence: {hang_hits} log lines" if lines else "hang evidence: symptom only (no log given)")
    if oom_hits or OOM_SYMPTOM_RE.search(symptom):
        reasons.append(f"OOM evidence: {oom_hits} log lines" if lines else "OOM evidence: symptom only (no log given)")
    if crash_hits and not oom_hits:
        reasons.append(f"crash evidence: {crash_hits} log lines (traceback, segfault or HIP error)")

    curve = None
    if lines:
        metric, higher, pts = parse_series(lines)
        curve = analyze(to_rates(pts, higher))
        curve["metric"] = metric
        if curve.get("drop_step") is not None:
            reasons.append(f"log shows a lasting drop of {curve['drop_pct']}% from step {curve['drop_step']}")
    if not lines and SLOW_SYMPTOM_RE.search(symptom):
        reasons.append("symptom describes a slowdown (no log yet)")
    elif SLOW_SYMPTOM_RE.search(symptom) and curve and curve.get("drop_step") is None:
        reasons.append("symptom describes a slowdown, but the log shows no lasting drop")

    routes: list[str] = []
    if numeric_hits or NUMERIC_SYMPTOM_RE.search(symptom):
        routes.append("numeric")
    has_slowdown_curve = curve is not None and (
        curve.get("drop_step") is not None or curve.get("shape") in ("periodic", "intermittent")
    )
    if has_slowdown_curve or (not lines and SLOW_SYMPTOM_RE.search(symptom)):
        routes.append("slowdown")
    if hang_hits or HANG_RE.search(symptom):
        routes.append("hang")
    if oom_hits or OOM_SYMPTOM_RE.search(symptom):
        routes.append("oom")

    if crash_hits and not routes:
        route = "out_of_scope"
    elif len(routes) == 1:
        route = routes[0]
    else:
        route = "unknown"
    ambiguous = len(routes) > 1 or route == "unknown"
    if args.kind:
        route = args.kind
        ambiguous = False
        reasons.append(f"route set by --kind {args.kind}")
    priors = read_priors(Path(args.incidents), route, args.tag)
    emit({"route": route, "ambiguous": ambiguous, "routes": routes, "reasons": reasons,
          "curve": curve, "priors": priors}, args.out)


# -------------------------------------------------------------------- bridge

def load_models(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("models", [])
    return data


def cmd_bridge(args: argparse.Namespace) -> None:
    models = load_models(args.discover)
    model = next((m for m in models if m.get("name") == args.tag), None)
    if model is None:
        die(f"model '{args.tag}' is not in {args.discover}; run madengine discover --tags {args.tag} --json")
    manifest = json.loads(Path(args.build_manifest).read_text()) if args.build_manifest else {}
    image = next((v.get("docker_image") for v in manifest.get("built_images", {}).values()
                  if v.get("model") == model["name"]), None)
    if not image:
        die(f"no built image for {model['name']} in the build manifest; build it first with madengine build")
    scripts = model.get("scripts", "run.sh")
    if not scripts.startswith("scripts/"):
        scripts = f"scripts/{model.get('_fs_rel_path', model.get('dockerfile', ''))}/{scripts}".replace("//", "/")
    script_dir, script = os.path.dirname(scripts), os.path.basename(scripts)
    ctx = json.loads(args.context) if args.context else {}
    repo = Path(args.repo).resolve()
    out = Path(args.out or repo / "tools/numeric-doctor/artifacts" / f"mad-{model['name'].replace('/', '_')}" / "run.sh")

    flags = ["--rm", "--device=/dev/kfd", "--device=/dev/dri", "--group-add", "video", "--ipc=host",
             "--network=host", "--security-opt", "seccomp=unconfined", "--cap-add=SYS_PTRACE", "--shm-size", "64g"]
    # Each mount is (host side, container path). The host side is shell text, so $SRC expands.
    mounts = [(shlex.quote(str(repo)), "/myworkspace")]
    prelude = []
    url = model.get("url") or ""
    if url:
        src = repo / ".mad-debug" / "src" / re.sub(r"[^A-Za-z0-9._-]", "_", model["name"])
        name = Path(url.rstrip("/")).name.removesuffix(".git")
        prelude.append(f"SRC={shlex.quote(str(src))}")
        prelude.append(f'[ -d "$SRC/.git" ] || git clone {shlex.quote(url)} "$SRC"')
        mounts.append(('"$SRC"', f"/myworkspace/{name}"))
    for container, host in (ctx.get("docker_mounts") or {}).items():
        mounts.append((shlex.quote(str(host)), container))
    env_map = dict(ctx.get("docker_env_vars") or {})
    if ctx.get("docker_gpus") is not None:
        gpu_str = str(ctx["docker_gpus"])
        env_map.setdefault("HIP_VISIBLE_DEVICES", gpu_str)
        env_map.setdefault("ROCR_VISIBLE_DEVICES", gpu_str)
    envs = [f"MAD_MODEL_NAME={model['name']}"] + [f"{k}={v}" for k, v in env_map.items()]
    args_list = shlex.split(model.get("args", "") or "")
    lines = [
        "#!/bin/bash",
        f"# Generated by debug-tools.py bridge for {model['name']} (image {image}).",
        "# It runs the model as madengine does: the repo at /myworkspace, the run script in its",
        "# own folder. Regenerate it instead of editing it.",
        "set -u",
        f"REPO={shlex.quote(str(repo))}",
        *prelude,
        "docker run " + " ".join(shlex.quote(f) for f in flags) + " \\",
        *[f"  -v {host}:{shlex.quote(container)} \\" for host, container in mounts],
        *[f"  -e {shlex.quote(e)} \\" for e in envs],
        f"  --workdir {shlex.quote('/myworkspace/' + script_dir)} {shlex.quote(image)} \\",
        "  bash " + " ".join(shlex.quote(p) for p in [script, *args_list]),
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    out.chmod(0o755)
    emit({"run_script": str(out), "image": image, "model": model["name"], "script": scripts,
          "args": args_list, "env_keys": sorted(k.split("=")[0] for k in envs), "url": url or None}, None)


# -------------------------------------------------------------------- monitor

def amd_value(node):
    if isinstance(node, dict) and "value" in node:
        node = node["value"]
    if isinstance(node, bool):
        return None
    if isinstance(node, (int, float)):
        return float(node)
    if isinstance(node, str):
        try:
            return float(node)
        except ValueError:
            return None
    return None


def need(entry: dict, *path: str):
    cur = entry
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            die(f"amd-smi metric JSON has no /{'/'.join(path)}; this amd-smi names it differently. "
                "Update the field map in debug-tools.py sample.", 3)
        cur = cur[key]
    return cur


def parse_gpu(entry: dict) -> dict:
    clocks = [amd_value(v.get("clk")) for k, v in need(entry, "clock").items()
              if k.startswith("gfx_") and isinstance(v, dict)]
    clocks = [c for c in clocks if c is not None]
    throttle_block = need(entry, "throttle")
    missing = [k for k in THROTTLE_KEYS if k not in throttle_block]
    if missing:
        die(f"amd-smi metric JSON has no /throttle/{missing[0]}; update the field map in debug-tools.py sample.", 3)
    active = any(str(throttle_block[k]).upper() == "ACTIVE" for k in THROTTLE_KEYS)
    used = amd_value(need(entry, "mem_usage", "used_vram"))
    total = amd_value(need(entry, "mem_usage", "total_vram"))
    return {
        "gpu": entry.get("gpu", ""),
        "sclk_mhz": round(statistics.mean(clocks), 1) if clocks else "",
        "temp_c": amd_value(need(entry, "temperature", "hotspot")) or "",
        "power_w": amd_value(need(entry, "power", "socket_power")) or "",
        "util_pct": amd_value(need(entry, "usage", "gfx_activity")) if amd_value(need(entry, "usage", "gfx_activity")) is not None else "",
        "vram_pct": round(used / total * 100, 2) if used is not None and total else "",
        "throttle": 1 if active else 0,
        "ecc_uncorrectable": amd_value(need(entry, "ecc", "total_uncorrectable_count")) or 0,
    }


def read_cpu_totals() -> tuple[float, float] | None:
    line = Path("/proc/stat").read_text().splitlines()[0].split()
    values = [float(x) for x in line[1:9]]
    return sum(values), values[4]          # total jiffies, iowait jiffies


def host_iowait(state: Path) -> float | str:
    now = read_cpu_totals()
    prev = None
    if state.is_file():
        a, b = state.read_text().split()
        prev = (float(a), float(b))
    state.write_text(f"{now[0]} {now[1]}")
    if prev is None or now[0] <= prev[0]:
        return ""
    return round((now[1] - prev[1]) / (now[0] - prev[0]) * 100, 2)


def process_rss_mb(pid: int | None) -> float | str:
    if not pid:
        return ""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        return ""
    return ""


def cmd_sample(args: argparse.Namespace) -> None:
    if args.from_json:
        data = json.loads(Path(args.from_json).read_text())
    else:
        proc = subprocess.run(["amd-smi", "metric", "--json"], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            die(f"amd-smi metric failed: {proc.stderr.strip() or proc.stdout.strip()}", 3)
        data = json.loads(proc.stdout)
    gpus = data.get("gpu_data", data) if isinstance(data, dict) else data
    if not gpus:
        die("amd-smi metric JSON has no gpu_data", 3)
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    iowait = host_iowait(csv_path.with_suffix(".cpu"))
    rss = process_rss_mb(args.pid)
    t = round(time.time(), 3)
    new = not csv_path.is_file() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MONITOR_FIELDS)
        if new:
            writer.writeheader()
        for entry in gpus:
            row = parse_gpu(entry)
            row.update({"t": t, "iowait_pct": iowait, "proc_rss_mb": rss})
            writer.writerow(row)
    print(f"sampled {len(gpus)} GPU(s) at {t}")


RUN_GPU_VRAM_PCT = 0.5   # a GPU holds this much more VRAM than the quietest one: it carries the run


def run_gpus(rows: list[dict]) -> set[str]:
    """The GPUs that carry the run: the ones holding more VRAM than the quietest GPU.

    HIP's device index is not amd-smi's, so a single-GPU run is one GPU among
    eight. Averaging all of them would dilute its utilization to near zero.
    """
    by_gpu: dict[str, list[float]] = {}
    for r in rows:
        if r.get("vram_pct") not in ("", None):
            by_gpu.setdefault(str(r["gpu"]), []).append(float(r["vram_pct"]))
    if not by_gpu:
        return set()
    means = {g: statistics.mean(v) for g, v in by_gpu.items()}
    quiet = min(means.values())
    active = {g for g, m in means.items() if m - quiet >= RUN_GPU_VRAM_PCT}
    return active or set(means)


def load_monitor(path: str) -> tuple[list[dict], list[str]]:
    """Per-sample averages over the GPUs that carry the run, and their ids."""
    with open(path, newline="") as f:
        raw = list(csv.DictReader(f))
    gpus = run_gpus(raw)
    by_t: dict[float, list[dict]] = {}
    for row in raw:
        if not gpus or str(row["gpu"]) in gpus:
            by_t.setdefault(float(row["t"]), []).append(row)

    def avg(rows: list[dict], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) not in ("", None)]
        return statistics.mean(vals) if vals else None

    out = []
    for t in sorted(by_t):
        rows = by_t[t]
        throttles = [float(r["throttle"]) for r in rows if r.get("throttle") not in ("", None)]
        out.append({"t": t, "sclk": avg(rows, "sclk_mhz"), "temp": avg(rows, "temp_c"),
                    "power": avg(rows, "power_w"), "util": avg(rows, "util_pct"),
                    "vram": avg(rows, "vram_pct"), "throttle": max(throttles) if throttles else None,
                    "iowait": avg(rows, "iowait_pct"), "rss": avg(rows, "proc_rss_mb"),
                    "ecc": avg(rows, "ecc_uncorrectable")})
    return out, sorted(gpus)


def load_probe(path: str | None) -> list[dict]:
    if not path or not Path(path).is_file():
        return []
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


# -------------------------------------------------------------------- score

def mean_in(rows: list[dict], key: str, lo: float, hi: float) -> float | None:
    vals = [r[key] for r in rows if lo <= r["t"] <= hi and r.get(key) is not None]
    return statistics.mean(vals) if vals else None


def late_growth(values: list[float]) -> float | None:
    """Percent change from the middle third to the last third of a series."""
    if len(values) < 6:
        return None
    third = len(values) // 3
    middle = statistics.mean(values[third:2 * third])
    last = statistics.mean(values[2 * third:])
    return round((last - middle) / middle * 100, 2) if middle else None


def align(curve: dict, mon: list[dict], probe: list[dict]) -> dict | None:
    """Put the drop on a run clock: from the probe's step times, or linearly on the monitor."""
    if curve.get("drop_step") is None or (not mon and not probe):
        return None
    if probe:
        t_start, t_end = probe[0]["t"], probe[-1]["t"]
    else:
        busy = [r for r in mon if (r.get("util") or 0) >= 5] or mon
        t_start, t_end = busy[0]["t"], busy[-1]["t"]
    span = t_end - t_start
    if span <= 0:
        return None
    step = curve["drop_step"]
    if probe:
        nearest = min(probe, key=lambda r: abs(r.get("step", 0) - step))
        t_drop, method = nearest["t"], "probe"
    else:
        first, last = curve["first_step"], curve["last_step"]
        frac = (step - first) / (last - first) if last > first else 0.5
        t_drop, method = t_start + frac * span, "linear"
    return {"t_start": t_start, "t_end": t_end, "t_drop": t_drop, "span": span, "method": method,
            "pre": (t_drop - 0.25 * span, t_drop - 0.02 * span), "post": (t_drop + 0.05 * span, t_end)}


def pct_change(pre: float | None, post: float | None) -> float | None:
    if pre is None or post is None or pre == 0:
        return None
    return round((post - pre) / pre * 100, 2)


def score_memory(ctx: dict) -> dict:
    probe, mon, al = ctx["probe"], ctx["mon"], ctx["align"]
    if probe:
        series = [r["alloc_mb"] for r in probe if r.get("alloc_mb") is not None]
        source = "probe allocated_mb"
        gaps = [r["reserved_mb"] - r["alloc_mb"] for r in probe if r.get("reserved_mb") is not None
                and r.get("alloc_mb") is not None]
        gap_growth = late_growth(gaps)
    elif mon:
        series = [r["vram"] for r in mon if r.get("vram") is not None]
        source, gap_growth = "monitor vram_pct", None
    else:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no monitor and no probe"}
    growth = late_growth(series)
    if growth is None:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "series too short"}
    onset_ok = bool(al) and al["t_drop"] >= al["t_start"] + al["span"] * 0.1
    checks = [{"name": f"{source} grows >= 2% from the middle to the last third", "pass": growth >= 2, "value": growth},
              {"name": "the drop comes after the growth starts", "pass": bool(onset_ok), "value": onset_ok}]
    if gap_growth is not None:
        checks.append({"name": "reserved minus allocated gap grows (fragmentation)", "pass": gap_growth >= 5,
                       "value": gap_growth})
    ok = growth >= 2 and onset_ok
    return {"status": "supported" if ok else "contradicted", "numbers": {"growth_pct": growth, "gap_growth_pct": gap_growth, "source": source},
            "checks": checks}


def score_throttle(ctx: dict) -> dict:
    mon, al, curve = ctx["mon"], ctx["align"], ctx["curve"]
    if not mon or not al:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no monitor or no lasting drop"}
    pre = mean_in(mon, "sclk", *al["pre"])
    post = mean_in(mon, "sclk", *al["post"])
    clk_change = pct_change(pre, post)
    if clk_change is None:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no clock samples"}
    clk_ratio = 1 + clk_change / 100
    tp_ratio = 1 + (curve["drop_pct"] or 0) / 100
    # The flag can read ACTIVE for a whole busy run (power cap under load), so it only
    # counts when it turns on at the drop.
    throttle_pre = mean_in(mon, "throttle", *al["pre"]) or 0
    throttle_post = mean_in(mon, "throttle", *al["post"]) or 0
    checks = [{"name": "clock falls >= 5% at the drop", "pass": clk_change <= -5, "value": clk_change},
              {"name": "measured slowdown matches the clock ratio within 10%",
               "pass": abs(tp_ratio - clk_ratio) <= 0.10, "value": round(tp_ratio - clk_ratio, 3)},
              {"name": "a throttle flag turns on at the drop (it was off before)",
               "pass": throttle_post >= 0.5 and throttle_pre < 0.5,
               "value": {"before": round(throttle_pre, 2), "after": round(throttle_post, 2)}}]
    ok = checks[0]["pass"] and checks[1]["pass"]
    return {"status": "supported" if ok else "contradicted",
            "numbers": {"clock_change_pct": clk_change, "throughput_ratio": round(tp_ratio, 3),
                        "clock_ratio": round(clk_ratio, 3)}, "checks": checks}


def score_data(ctx: dict) -> dict:
    mon, al, probe = ctx["mon"], ctx["align"], ctx["probe"]
    numbers, checks = {}, []
    if mon and al:
        util_pre = mean_in(mon, "util", *al["pre"])
        util_post = mean_in(mon, "util", *al["post"])
        clk = pct_change(mean_in(mon, "sclk", *al["pre"]), mean_in(mon, "sclk", *al["post"]))
        power = pct_change(mean_in(mon, "power", *al["pre"]), mean_in(mon, "power", *al["post"]))
        util_drop = pct_change(util_pre, util_post)
        if util_drop is not None:
            # A stalled GPU also draws less power, so power is not part of the test; the clock
            # holding is what separates a stall from throttling.
            normal = clk is None or clk > -3
            checks.append({"name": "GPU utilization falls >= 10% while the clock holds (no throttling)",
                           "pass": util_drop <= -10 and normal, "value": util_drop})
            numbers.update(util_change_pct=util_drop, clock_change_pct=clk, power_change_pct=power)
    if probe:
        waits = [(r["t"], r.get("dataloader_wait_s")) for r in probe if r.get("dataloader_wait_s") is not None]
        if waits and al:
            pre_w = statistics.mean([w for t, w in waits if al["pre"][0] <= t <= al["pre"][1]] or [0])
            post_w = statistics.mean([w for t, w in waits if al["post"][0] <= t <= al["post"][1]] or [0])
            checks.append({"name": "time waiting on the next batch doubles and is >= 10 ms after the drop",
                           "pass": post_w >= 2 * max(pre_w, 1e-9) and post_w >= 0.01,
                           "value": {"pre_s": round(pre_w, 4), "post_s": round(post_w, 4)}})
            numbers.update(dataloader_wait_pre_s=round(pre_w, 4), dataloader_wait_post_s=round(post_w, 4))
    if not checks:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no monitor utilization or probe waits"}
    ok = any(c["pass"] for c in checks)
    return {"status": "supported" if ok else "contradicted", "numbers": numbers, "checks": checks}


def score_periodic(ctx: dict) -> dict:
    curve, probe = ctx["curve"], ctx["probe"]
    numbers = {"shape": curve.get("shape"), "period_steps": curve.get("period"),
               "spike_growth_pct": curve.get("spike_growth_pct")}
    checks = [{"name": "dips repeat at one interval", "pass": curve.get("shape") == "periodic",
               "value": curve.get("period")},
              {"name": "dip height grows with the step number",
               "pass": (curve.get("spike_growth_pct") or 0) >= 10, "value": curve.get("spike_growth_pct")}]
    if probe:
        gc = [r.get("gc_pause_s") for r in probe if r.get("gc_pause_s") is not None]
        growth = late_growth(gc) if gc else None
        if growth is not None:
            checks.append({"name": "garbage-collection pause grows >= 50%", "pass": growth >= 50, "value": growth})
            numbers["gc_growth_pct"] = growth
    if curve.get("shape") == "periodic":
        ok = checks[1]["pass"] or any(c["pass"] for c in checks[2:])
        return {"status": "supported" if ok else "contradicted", "numbers": numbers, "checks": checks}
    if curve.get("shape") == "none" and not probe:
        return {"status": "no_data", "numbers": numbers, "checks": checks, "reason": "no periodic dips and no probe"}
    return {"status": "contradicted", "numbers": numbers, "checks": checks}


def score_workload(ctx: dict) -> dict:
    probe, al = ctx["probe"], ctx["align"]
    if not probe or not al:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "needs the probe (tokens and recompiles)"}
    steps = [r for r in probe if r.get("step") is not None]
    tokens = [(r["t"], r.get("tokens")) for r in steps]
    recompiles = [(r["t"], r.get("recompiles")) for r in steps if r.get("recompiles") is not None]
    numbers, checks = {}, []
    timed = [(a, b) for a, b in zip(steps, steps[1:]) if a.get("tokens") and b.get("t")]
    pre = [b["t"] - a["t"] for a, b in timed if al["pre"][0] <= b["t"] <= al["pre"][1]]
    post = [b["t"] - a["t"] for a, b in timed if al["post"][0] <= b["t"] <= al["post"][1]]
    pre_tok = [a["tokens"] for a, b in timed if al["pre"][0] <= b["t"] <= al["pre"][1]]
    post_tok = [a["tokens"] for a, b in timed if al["post"][0] <= b["t"] <= al["post"][1]]
    if pre and post and pre_tok and post_tok:
        tpt_pre = statistics.median(p / k for p, k in zip(pre, pre_tok))
        tpt_post = statistics.median(p / k for p, k in zip(post, post_tok))
        tok_change = pct_change(statistics.mean(pre_tok), statistics.mean(post_tok))
        flat_per_token = tpt_pre > 0 and tpt_post / tpt_pre <= 1.10
        checks.append({"name": "work per step grows >= 5% and time per token does not rise more than 10%",
                       "pass": tok_change is not None and tok_change >= 5 and flat_per_token,
                       "value": {"tokens_change_pct": tok_change, "time_per_token_ratio": round(tpt_post / tpt_pre, 3)
                                 if tpt_pre else None}})
        numbers.update(tokens_change_pct=tok_change)
    if recompiles:
        pre_r = [v for t, v in recompiles if al["pre"][0] <= t <= al["pre"][1]]
        post_r = [v for t, v in recompiles if al["post"][0] <= t <= al["post"][1]]
        if pre_r and post_r:
            delta = max(post_r) - max(pre_r)
            checks.append({"name": "recompilations increase at the drop", "pass": delta >= 1, "value": delta})
            numbers["recompile_delta"] = delta
    if not checks:
        return {"status": "no_data", "numbers": numbers, "checks": [], "reason": "probe has no tokens or recompiles"}
    ok = any(c["pass"] for c in checks)
    return {"status": "supported" if ok else "contradicted", "numbers": numbers, "checks": checks}


def score_slow_rank(ctx: dict) -> dict:
    ranks = ctx["curve"].get("ranks") or {}
    if len(ranks) < 2:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "one rank log only"}
    drops = {name: r.get("drop_step") for name, r in ranks.items()}
    pcts = {name: r.get("drop_pct") for name, r in ranks.items()}
    present = [p for p in pcts.values() if p is not None]
    spread = (max(present) - min(present)) if present else 0
    steps_differ = len({d for d in drops.values()}) > 1
    checks = [{"name": "ranks drop at different steps", "pass": steps_differ, "value": drops},
              {"name": "the drop size differs by >= 10 points across ranks", "pass": spread >= 10, "value": spread}]
    if steps_differ or spread >= 10:
        return {"status": "supported", "numbers": {"drop_pct_by_rank": pcts}, "checks": checks}
    # Ranks that move together are what a synchronous step (all-reduce) looks like even with one
    # slow rank: the others wait for it. The step times cannot tell that apart, so this is not ruled out.
    return {"status": "no_data", "numbers": {"drop_pct_by_rank": pcts}, "checks": checks,
            "reason": "ranks move together: a synchronous step hides which rank is slow; "
                      "needs per-rank compute time"}


def _split_serving(rows: list[dict], drop_step: int | None) -> tuple[list[dict], list[dict]]:
    if not rows or drop_step is None:
        return [], []
    pre = [r for r in rows if r["step"] < drop_step]
    post = [r for r in rows if r["step"] >= drop_step]
    return pre, post


def _mean_field(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def score_kv_cache(ctx: dict) -> dict:
    pre, post = _split_serving(ctx.get("serving") or [], ctx["curve"].get("drop_step"))
    if not pre or not post:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no serving engine stats around the drop"}
    kv_pre, kv_post = _mean_field(pre, "kv_cache_pct"), _mean_field(post, "kv_cache_pct")
    wait_pre, wait_post = _mean_field(pre, "waiting_reqs"), _mean_field(post, "waiting_reqs")
    swap_pre, swap_post = _mean_field(pre, "swapped_reqs"), _mean_field(post, "swapped_reqs")
    checks, numbers = [], {}
    if kv_pre is not None and kv_post is not None:
        numbers.update(kv_cache_pre_pct=round(kv_pre, 1), kv_cache_post_pct=round(kv_post, 1))
        checks.append({"name": "KV cache usage rises >= 15 pts or saturates >= 85%",
                       "pass": (kv_post - kv_pre >= 15) or (kv_post >= 85 and kv_post > kv_pre),
                       "value": round(kv_post, 1)})
    if wait_pre is not None and wait_post is not None:
        numbers.update(waiting_pre=round(wait_pre, 1), waiting_post=round(wait_post, 1))
        checks.append({"name": "waiting/queued requests rise after the drop",
                       "pass": wait_post >= max(wait_pre + 2, wait_pre * 1.5), "value": round(wait_post, 1)})
    if swap_pre is not None and swap_post is not None:
        numbers.update(swapped_pre=round(swap_pre, 1), swapped_post=round(swap_post, 1))
        checks.append({"name": "swapped/preempted requests appear after the drop",
                       "pass": swap_post > swap_pre and swap_post >= 1, "value": round(swap_post, 1)})
    if not checks:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no KV cache or queue metrics in serving log"}
    kv_ok = checks[0]["pass"] if kv_pre is not None else False
    queue_or_swap = any(c["pass"] for c in checks[1:])
    ok = (kv_ok and queue_or_swap) or (kv_ok and len(checks) == 1)
    return {"status": "supported" if ok else "contradicted", "numbers": numbers, "checks": checks}


def score_host_cpu(ctx: dict) -> dict:
    mon, al = ctx["mon"], ctx["align"]
    pre_s, post_s = _split_serving(ctx.get("serving") or [], ctx["curve"].get("drop_step"))
    checks, numbers = [], {}
    if mon and al:
        u_pre = mean_in(mon, "util", *al["pre"]) or mean_in(mon, "util", al["t_start"], al["t_drop"])
        u_post = mean_in(mon, "util", *al["post"]) or mean_in(mon, "util", al["t_drop"], al["t_end"])
        c_pre = mean_in(mon, "sclk", *al["pre"]) or mean_in(mon, "sclk", al["t_start"], al["t_drop"])
        c_post = mean_in(mon, "sclk", *al["post"]) or mean_in(mon, "sclk", al["t_drop"], al["t_end"])
        io_pre = mean_in(mon, "iowait", *al["pre"]) or mean_in(mon, "iowait", al["t_start"], al["t_drop"])
        io_post = mean_in(mon, "iowait", *al["post"]) or mean_in(mon, "iowait", al["t_drop"], al["t_end"])
        if u_pre is not None and u_post is not None:
            du = u_post - u_pre
            numbers.update(util_pre=round(u_pre, 1), util_post=round(u_post, 1))
            checks.append({"name": "GPU utilization drops >= 10 pts", "pass": du <= -10, "value": round(du, 1)})
        if c_pre is not None and c_post is not None:
            dc = pct_change(c_pre, c_post) or 0.0
            numbers.update(sclk_change_pct=round(dc, 1))
            checks.append({"name": "GPU clocks hold (not throttled)", "pass": dc > -5, "value": round(dc, 1)})
        if io_pre is not None and io_post is not None:
            numbers.update(iowait_pre=round(io_pre, 1), iowait_post=round(io_post, 1))
            checks.append({"name": "host iowait rises after the drop", "pass": io_post - io_pre >= 5, "value": round(io_post, 1)})
    if pre_s and post_s:
        kv_post = _mean_field(post_s, "kv_cache_pct")
        if kv_post is not None:
            numbers["kv_cache_post_pct"] = round(kv_post, 1)
            checks.append({"name": "KV cache is not saturated (< 80%)", "pass": kv_post < 80, "value": round(kv_post, 1)})
    if not checks:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no monitor utilization data"}
    util_drop = any(c["name"].startswith("GPU utilization") and c["pass"] for c in checks)
    clocks_hold = any(c["name"].startswith("GPU clocks") and c["pass"] for c in checks)
    kv_not_full = all(c["pass"] for c in checks if c["name"].startswith("KV cache"))
    ok = util_drop and clocks_hold and kv_not_full
    return {"status": "supported" if ok else "contradicted", "numbers": numbers, "checks": checks}


def score_request_mix(ctx: dict) -> dict:
    pre, post = _split_serving(ctx.get("serving") or [], ctx["curve"].get("drop_step"))
    if not pre or not post:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no serving engine stats around the drop"}
    hit_pre, hit_post = _mean_field(pre, "prefix_hit_pct"), _mean_field(post, "prefix_hit_pct")
    pt_pre, pt_post = _mean_field(pre, "prompt_tps"), _mean_field(post, "prompt_tps")
    tok_pre, tok_post = _mean_field(pre, "tokens"), _mean_field(post, "tokens")
    checks, numbers = [], {}
    if hit_pre is not None and hit_post is not None:
        dh = hit_post - hit_pre
        numbers.update(prefix_hit_pre_pct=round(hit_pre, 1), prefix_hit_post_pct=round(hit_post, 1))
        checks.append({"name": "prefix cache hit rate drops >= 15 pts", "pass": dh <= -15, "value": round(dh, 1)})
    if pt_pre is not None and pt_post is not None and pt_pre > 0:
        dp = pct_change(pt_pre, pt_post) or 0.0
        numbers.update(prompt_tps_pre=round(pt_pre, 1), prompt_tps_post=round(pt_post, 1))
        checks.append({"name": "prompt throughput shifts >= 30% (prefill/context mix change)",
                       "pass": abs(dp) >= 30, "value": round(dp, 1)})
    if tok_pre is not None and tok_post is not None and tok_pre > 0:
        dt = pct_change(tok_pre, tok_post) or 0.0
        numbers.update(tokens_pre=round(tok_pre, 1), tokens_post=round(tok_post, 1))
        checks.append({"name": "active token count shifts >= 30%", "pass": abs(dt) >= 30, "value": round(dt, 1)})
    if not checks:
        return {"status": "no_data", "numbers": {}, "checks": [], "reason": "no prefix-hit, prompt-tps or token metrics in serving log"}
    ok = any(c["pass"] for c in checks)
    return {"status": "supported" if ok else "contradicted", "numbers": numbers, "checks": checks}


SCORERS = {"memory": score_memory, "throttle": score_throttle, "data": score_data,
           "periodic": score_periodic, "workload": score_workload, "slow_rank": score_slow_rank,
           "kv_cache": score_kv_cache, "host_cpu": score_host_cpu, "request_mix": score_request_mix}


def cmd_score(args: argparse.Namespace) -> None:
    curve = json.loads(Path(args.curve).read_text())
    mon, mon_gpus = load_monitor(args.monitor) if args.monitor else ([], [])
    probe = load_probe(args.probe)
    al = align(curve, mon, probe)
    mode = args.mode
    if mode == "auto":
        mode = "serving" if curve.get("workload_kind") == "serving" else "training"
    serving_rows: list[dict] = []
    if mode == "serving":
        log_path = args.log or curve.get("log")
        if log_path and Path(log_path).is_file():
            serving_rows = parse_serving_stats(Path(log_path).read_text(errors="replace").splitlines())
    ctx = {"curve": curve, "mon": mon, "probe": probe, "align": al, "serving": serving_rows}
    cause_list = SERVING_CAUSES if mode == "serving" else CAUSES
    causes = []
    for cause in cause_list:
        if curve.get("drop_step") is None and cause not in ("periodic", "slow_rank"):
            result = {"status": "no_data", "numbers": {}, "checks": [],
                      "reason": "no lasting drop to explain"}
        else:
            result = SCORERS[cause](ctx)
        passed = sum(1 for c in result.get("checks", []) if c["pass"])
        total = len(result.get("checks", []))
        causes.append({"cause": cause, "title": CAUSE_TITLES[cause], **result,
                       "score": round(passed / total, 2) if total else 0.0})
    order = {c: i for i, c in enumerate(cause_list)}
    ranked = sorted([c for c in causes if c["status"] == "supported"],
                    key=lambda c: (-c["score"], order[c["cause"]]))
    emit({"alignment": al, "drop_step": curve.get("drop_step"), "drop_pct": curve.get("drop_pct"),
          "workload_kind": mode, "causes": causes, "ranked": [c["cause"] for c in ranked],
          "not_determined": not ranked, "monitor_gpus": mon_gpus,
          "note": "a cause with status no_data is not ruled out"}, args.out)


# -------------------------------------------------------------- intervention

def windows_for(al: dict | None, duration: int = 10) -> list[dict]:
    """Two rocprofv3 windows (seconds from the start of the run): before and after the drop."""
    if not al:
        return []
    before = max(0, int(al["t_drop"] - al["t_start"]) - 60)
    after = int(al["t_drop"] - al["t_start"]) + 10
    return [{"name": "before", "start_s": before, "duration_s": duration},
            {"name": "after", "start_s": after, "duration_s": duration}]


def cmd_intervention(args: argparse.Namespace) -> None:
    base = json.loads(args.context) if args.context else {}
    env = dict(base.get("docker_env_vars") or {})
    result: dict = {"cause": args.cause, "status": "ready", "tag_suffix": "", "note": ""}
    if args.cause == "memory":
        env["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"
        result["note"] = "allocator without fragmentation: if the drop goes away, fragmentation is the cause"
    elif args.cause in ("data", "periodic", "kv_cache", "host_cpu"):
        if not args.arg:
            hints = {
                "data": "pass --arg num_workers=<n> (the loader worker count)",
                "periodic": "pass --arg <interval flag>=<large value> (checkpoint or eval interval)",
                "kv_cache": "pass --arg max_num_seqs=<lower> or gpu_memory_utilization=<higher>",
                "host_cpu": "pass --arg max_num_batched_tokens=<val> or concurrency=<lower>",
            }
            result.update(status="needs_arg", note=hints[args.cause])
        else:
            result["tag_suffix"] = ":" + args.arg
            result["note"] = f"model argument {args.arg}"
    elif args.cause == "request_mix":
        if args.arg:
            result["tag_suffix"] = ":" + args.arg
            result["note"] = f"replay with fixed request mix ({args.arg})"
        else:
            result["note"] = "replay with a fixed request trace (e.g. --arg dataset_name=random) to confirm the drop disappears on a stationary mix"
    elif args.cause == "throttle":
        result.update(cooldown_s=args.cooldown, note="second clean run after a cool-down; the same clock signature should return")
    elif args.cause in ("workload", "slow_rank"):
        align_data = json.loads(Path(args.align).read_text()) if args.align else None
        if align_data and "alignment" in align_data:
            align_data = align_data["alignment"]
        result["windows"] = windows_for(align_data)
        result["note"] = "two rocprofv3 windows, before and after the drop (kernel-tools.py context --mode dispatch --window)"
    else:
        die(f"unknown cause {args.cause}")
    base["docker_env_vars"] = env
    result["context"] = base if env or base else {}
    emit(result, args.out)


# -------------------------------------------------------------------- verify

def cmd_verify(args: argparse.Namespace) -> None:
    base = json.loads(Path(args.baseline).read_text())
    if base.get("drop_step") is None:
        emit({"cause": args.cause, "verified": False, "method": "none",
              "reason": "the baseline run shows no lasting drop to verify"}, args.out)
        return
    base_drop = abs(base["drop_pct"])
    result: dict = {"cause": args.cause, "verified": False, "method": "none", "numbers": {
        "baseline_drop_pct": base["drop_pct"], "baseline_drop_step": base["drop_step"]}}
    if args.intervention:
        inter = json.loads(Path(args.intervention).read_text())
        inter_drop = 0.0 if inter.get("drop_step") is None else abs(inter["drop_pct"])
        removed = inter_drop <= 0.5 * base_drop
        result["numbers"].update(intervention_drop_pct=inter.get("drop_pct"), intervention_drop_step=inter.get("drop_step"))
        if removed:
            result.update(verified=True, method="intervention removes or shrinks the drop")
    if not result["verified"] and args.second:
        second = json.loads(Path(args.second).read_text())
        close = second.get("drop_step") is not None and abs(second["drop_step"] - base["drop_step"]) <= \
            max(3, 0.10 * base["drop_step"])
        result["numbers"]["second_drop_step"] = second.get("drop_step")
        if close and args.second_supports:
            result.update(verified=True, method="second run shows the drop at a similar step and the prediction holds")
    if not result["verified"]:
        result["reason"] = "neither the intervention nor a second run confirmed the cause"
    emit(result, args.out)


# --------------------------------------------------------------------- lease

def load_lease(path: str) -> dict:
    return json.loads(Path(path).read_text())


def cmd_lease(args: argparse.Namespace) -> None:
    path = Path(args.file)
    if args.op == "init":
        lease = {"max_runtime_sec": args.max_runtime_sec, "max_gpus": args.max_gpus,
                 "max_llm_usd": args.max_llm_usd, "grants": []}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(lease, indent=2) + "\n")
        emit(lease)
        return
    lease = load_lease(args.file)
    if args.op == "admit":
        used_sec = sum(g["runtime_sec"] for g in lease["grants"])
        used_usd = sum(g["llm_usd"] for g in lease["grants"])
        if args.gpus > lease["max_gpus"]:
            emit({"admitted": False, "reason": f"{args.gpus} GPUs exceeds max_gpus {lease['max_gpus']}"}, None)
            sys.exit(3)
        if used_sec + args.runtime_sec > lease["max_runtime_sec"]:
            emit({"admitted": False, "reason": "runtime budget exhausted",
                  "remaining_runtime_sec": lease["max_runtime_sec"] - used_sec}, None)
            sys.exit(3)
        if used_usd + args.llm_usd > lease["max_llm_usd"]:
            emit({"admitted": False, "reason": "LLM budget exhausted",
                  "remaining_llm_usd": round(lease["max_llm_usd"] - used_usd, 4)}, None)
            sys.exit(3)
        grant = {"id": f"g{len(lease['grants']) + 1}", "purpose": args.purpose, "gpus": args.gpus,
                 "runtime_sec": args.runtime_sec, "llm_usd": args.llm_usd,
                 "measured_runtime_sec": None, "measured_llm_usd": None, "granted_at": now_iso()}
        lease["grants"].append(grant)
        path.write_text(json.dumps(lease, indent=2) + "\n")
        emit({"admitted": True, "grant": grant,
              "remaining_runtime_sec": lease["max_runtime_sec"] - used_sec - args.runtime_sec,
              "remaining_llm_usd": round(lease["max_llm_usd"] - used_usd - args.llm_usd, 4)})
    elif args.op == "record":
        grant = next((g for g in lease["grants"] if g["id"] == args.id), None)
        if grant is None:
            die(f"no grant {args.id}")
        grant["measured_runtime_sec"] = args.measured_runtime_sec
        grant["measured_llm_usd"] = args.measured_llm_usd
        path.write_text(json.dumps(lease, indent=2) + "\n")
        emit(grant)
    else:
        emit(lease)


# ---------------------------------------------------------------------- card

def evidence_of(finding: dict) -> str:
    if finding.get("accepted_by"):
        return "accepted"
    if (finding.get("verification") or {}).get("reproduced"):
        return "verified"
    if finding.get("self_check"):
        level = "self_checked"
        # A finding from several nodes, judged only from per-rank logs, stays claimed until verified.
        return "claimed" if finding.get("multi_node") else level
    return "claimed"


def render(result: dict, run_dir: Path) -> None:
    for f in result["findings"]:
        f["evidence"] = evidence_of(f)
    result["summary"] = summarize(result)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (run_dir / "report.md").write_text(report_md(result))
    (run_dir / "jira_draft.md").write_text(jira_md(result))
    (run_dir / "pr_draft.md").write_text(pr_md(result, run_dir))


def summarize(result: dict) -> str:
    if result.get("route") == "out_of_scope":
        return "Out of scope for mad-debug (fatal crash: segfault or HIP illegal memory access)."
    confirmed = [f for f in result["findings"] if f["evidence"] in ("verified", "accepted")]
    if confirmed:
        return "Confirmed: " + "; ".join(f["title"] for f in confirmed)
    if result["findings"]:
        return "Not confirmed. Leading candidates: " + "; ".join(f["title"] for f in result["findings"])
    return "Not determined. No cause was supported by the evidence."


def report_md(result: dict) -> str:
    lines = [f"# mad-debug report: {result['run_id']}", "",
             f"- Symptom: {result['symptom']}", f"- Route: {result['route']}",
             f"- Model: {result.get('tag') or 'script only'}", f"- Summary: {result['summary']}", ""]
    curve = result.get("curve") or {}
    if curve:
        lines += ["## Curve", "",
                  f"- Metric: {curve.get('metric')}, points: {curve.get('points')}, baseline: {curve.get('baseline')}",
                  f"- Shape: {curve.get('shape')}, drop step: {curve.get('drop_step')}, drop: {curve.get('drop_pct')}%", ""]
    if result.get("causes"):
        lines += ["## Causes", "", "| cause | status | score | evidence |", "|---|---|---|---|"]
        for c in result["causes"]:
            lines.append(f"| {c['title']} | {c['status']} | {c.get('score', '')} | {c.get('evidence', '')} |")
        lines.append("")
    if result["findings"]:
        lines += ["## Findings", ""]
        for f in result["findings"]:
            lines += [f"### {f['title']} ({f['evidence']})", "", f.get("claim", ""), ""]
            if f.get("numbers"):
                lines.append("Numbers: `" + json.dumps(f["numbers"]) + "`")
                lines.append("")
    priors = (result.get("triage") or {}).get("priors") or []
    if priors:
        lines += ["## Priors", ""]
        for p in priors:
            lines.append(f"- {p.get('date', '')} `{p.get('run_id', '')}`: {p.get('symptom', '')} ({p.get('findings', {})})")
        lines.append("")
    lines += ["## Not ruled out", "", "A cause with status `no_data` was not tested, so it is not ruled out.", "",
              "Every automated step is logged in `result.json`. Only `accepted` findings have been reviewed by a person.", ""]
    return "\n".join(lines)


def jira_md(result: dict) -> str:
    lines = ["# DRAFT Jira tickets (not filed)", ""]
    drafted = [f for f in result["findings"] if f["evidence"] != "claimed"]
    if not drafted:
        lines.append("No finding has evidence above `claimed`, so no ticket is drafted.")
    for f in drafted:
        lines += [f"## {f['title']}", "", f"- Evidence: {f['evidence']}", f"- Owner: {f.get('owner', 'model owner')}",
                  f"- Summary: {f.get('claim', '')}", ""]
    return "\n".join(lines) + "\n"


def pr_md(result: dict, run_dir: Path) -> str:
    patch = run_dir / "fix.patch"
    if not patch.is_file():
        return "# DRAFT PR (not opened)\n\nNo fix.patch was produced, so there is nothing to open as a PR.\n"
    digest = hashlib.sha256(patch.read_bytes()).hexdigest()
    verified = [f["title"] for f in result["findings"] if f["evidence"] in ("verified", "accepted")]
    return ("# DRAFT PR (not opened; a person approves it first)\n\n"
            f"- Patch: {patch} (sha256 {digest})\n"
            f"- Evidence in this PR: {', '.join(verified) if verified else 'none verified yet'}\n"
            f"- Symptom: {result['symptom']}\n")


def cmd_card(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    findings = json.loads(Path(args.findings).read_text()) if args.findings else []
    result = {
        "run_id": run_dir.name, "created": now_iso(), "symptom": args.symptom, "route": args.route,
        "tag": args.tag, "triage": load_json(args.triage), "curve": load_json(args.curve),
        "score": load_json(args.score), "lease": load_json(args.lease),
        "out_of_scope": args.route == "out_of_scope", "findings": findings,
    }
    score = result["score"] or {}
    result["causes"] = score.get("causes", [])
    for c in result["causes"]:
        mapped = [f for f in findings if f.get("cause") == c["cause"]]
        c["evidence"] = max((evidence_of(f) for f in mapped), key=EVIDENCE_LEVELS.index, default="claimed")
    render(result, run_dir)
    if args.incidents:
        card = {"date": now_iso(), "run_id": run_dir.name, "route": args.route, "tag": args.tag,
                "symptom": args.symptom, "findings": {f["id"]: evidence_of(f) for f in findings}}
        incidents = Path(args.incidents)
        incidents.parent.mkdir(parents=True, exist_ok=True)
        with incidents.open("a") as f:
            f.write(json.dumps(card) + "\n")
    print(json.dumps({"run_dir": str(run_dir), "summary": result["summary"],
                      "findings": {f["id"]: f["evidence"] for f in result["findings"]}}, indent=2))


def load_json(path: str | None):
    if not path:
        return None
    return json.loads(Path(path).read_text())


def cmd_accept(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    result = json.loads((run_dir / "result.json").read_text())
    match = next((f for f in result["findings"] if f["id"] == args.finding), None)
    if match is None:
        die(f"no finding {args.finding} in {run_dir / 'result.json'}")
    match["accepted_by"] = args.by
    match["accepted_at"] = now_iso()
    render(result, run_dir)
    print(json.dumps({"finding": args.finding, "evidence": match["evidence"], "accepted_by": args.by}))


# ---------------------------------------------------------------------- main

# --------------------------------------------------------- hang & OOM triage

_COLLECTIVE_HANG_RE = re.compile(
    r"watchdog|nccl|rccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|barrier|"
    r"collective operation timeout|WorkNCCL|ProcessGroupNCCL|monitoredBarrier", re.I)
_DATALOADER_HANG_RE = re.compile(
    r"DataLoader|DataLoader worker|multiprocessing|shared memory|/dev/shm|pin_memory|queue\.get", re.I)
_HOST_LOCK_RE = re.compile(
    r"faulthandler|py-spy|threading\.Lock|RLock|FileLock|futex|acquire\(|deadlock", re.I)
_RANK_RE = re.compile(r"\brank[\s:=#\[]*([0-9]+)", re.I)

_OOM_REQ_RE = re.compile(r"Tried to allocate\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)", re.I)
_OOM_CAP_RE = re.compile(r"total capacity of\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)", re.I)
_OOM_FREE_RE = re.compile(r"of which\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)\s+is free", re.I)
_OOM_ALLOC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)\s+is allocated by PyTorch", re.I)
_OOM_UNALLOC_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB|bytes)\s+is reserved by PyTorch but unallocated", re.I)
_HOST_OOM_RE = re.compile(r"MemoryError|oom-killer|Out of memory: Killed process|SIGKILL|exit code 137", re.I)


# A progress bar "n/total [" (tqdm, Hugging Face Trainer) or a "step N" line before the OOM.
_PROGRESS_RE = re.compile(r"(?<![\d./])(\d+)/(\d+)\s*\[")
LEAK_MIN_STEPS = 2  # memory climbing inside the first steps is activations and optimizer state, not a leak


def steps_before_oom(lines: list[str], oom_re: re.Pattern) -> int | None:
    """Training steps finished before the first OOM line; None when the log shows no step counter.

    Only the last progress bar counts: earlier bars are dataset tokenization or loading.
    """
    end = next((i for i, line in enumerate(lines) if oom_re.search(line)), len(lines))
    last_total, done, step_max = None, {}, None
    for line in lines[:end]:
        for m in _PROGRESS_RE.finditer(line):
            n, total = int(m.group(1)), int(m.group(2))
            last_total = total
            done[total] = max(done.get(total, 0), n)
        m = STEP_RE.search(line)
        if m:
            step_max = max(step_max or 0, int(m.group(1)))
    if last_total is not None:
        return done[last_total]
    return step_max


def _to_gib(val: float, unit: str) -> float:
    u = unit.lower()
    if u == "bytes":
        return val / (1024.0**3)
    if u in ("mib", "mb"):
        return val / 1024.0
    return val


# The output contract line a run script prints when it ends.
_PERF_LINE_RE = re.compile(r"^performance:\s*'?[0-9][0-9.,eE+-]*'?\s+\S")


def cmd_diagnose_hang(args: argparse.Namespace) -> None:
    all_lines = Path(args.log).read_text(errors="replace").splitlines() if args.log and Path(args.log).is_file() else []
    tail_n = getattr(args, "tail_lines", 200)
    lines = all_lines[-tail_n:] if tail_n > 0 and len(all_lines) > tail_n else all_lines
    mon, mon_gpus = load_monitor(args.monitor) if args.monitor and Path(args.monitor).is_file() else ([], [])
    coll_hits = [line for line in lines if _COLLECTIVE_HANG_RE.search(line)]
    dl_hits = [line for line in lines if _DATALOADER_HANG_RE.search(line)]
    lock_hits = [line for line in lines if _HOST_LOCK_RE.search(line)]
    progressing = _tail_progressing(lines)
    ranks_seen = sorted({int(m.group(1)) for line in coll_hits for m in [_RANK_RE.search(line)] if m})
    perf_line = next((line for line in all_lines if _PERF_LINE_RE.search(line)), None)

    tail_mon = mon[max(0, len(mon) - max(3, len(mon) // 4)):] if mon else []
    tail_utils = [r["util"] for r in tail_mon if r.get("util") is not None]
    tail_util = statistics.mean(tail_utils) if tail_utils else None
    tail_util_max = max(tail_utils) if tail_utils else None
    tail_iow = statistics.mean([r["iowait"] for r in tail_mon if r.get("iowait") is not None]) if tail_mon else None

    if perf_line:
        # The run printed its performance line, so it ended on its own; an idle GPU after that is not a hang.
        cause, title = "unknown_hang", "No hang: the run completed and printed its performance line"
        owner = "n/a"
        action = "Not a hang. Reproduce the reported hang (same args, data and node count) before diagnosing."
        checks = [{"name": "run printed its performance line (completed)", "pass": False, "value": perf_line.strip()[:120]}]
    elif coll_hits:
        cause, title = "collective_hang", "Distributed collective / RCCL watchdog hang"
        owner = "cluster or model owner (distributed collectives)"
        action = ("Re-run with NCCL_DEBUG=INFO, TORCH_DISTRIBUTED_DEBUG=DETAIL, "
                  "TORCH_NCCL_ASYNC_ERROR_HANDLING=1 and TORCH_NCCL_DUMP_ON_TIMEOUT=1 to pinpoint the straggler rank.")
        checks = [{"name": "collective/watchdog lines in log", "pass": True, "value": len(coll_hits)}]
        if ranks_seen:
            checks.append({"name": "ranks mentioned in collective lines", "pass": True, "value": ranks_seen})
    elif tail_util is not None and tail_util >= 90.0 and not progressing:
        cause, title = "gpu_busy_hang", "GPU busy-wait / stuck kernel hang"
        owner = "kernel or ROCm owner"
        action = "Capture a short rocprofv3 dispatch trace and rocm-smi --showpids while hung to identify the stuck kernel."
        checks = [{"name": "tail GPU utilization >= 90% with no step progress", "pass": True, "value": round(tail_util, 1)}]
    elif tail_util is not None and tail_util >= 90.0:
        # Busy GPUs and a moving step counter: the run was live when it was stopped.
        cause, title = "unknown_hang", "No hang: the run was still making step progress when it stopped"
        owner = "n/a"
        action = "Not a hang. The run was live at the stop (timeout or kill). Lengthen the sample or its timeout."
        checks = [{"name": "tail GPU utilization >= 90% with no step progress", "pass": False, "value": round(tail_util, 1)}]
    elif dl_hits:
        cause, title = "dataloader_hang", "DataLoader worker or shared-memory hang"
        owner = "model owner (data pipeline)"
        action = "Test with --arg num_workers=0 to confirm worker deadlock, and check /dev/shm size."
        checks = [{"name": "dataloader/worker lines in log", "pass": True, "value": len(dl_hits)}]
    elif lock_hits or (tail_util is not None and tail_util <= 5.0):
        cause, title = "host_deadlock", "Host-side Python/thread deadlock (GPU idle)"
        owner = "model owner"
        action = "Run with PYTHONFAULTHANDLER=1 or capture `py-spy dump --pid <pid>` while hung."
        checks = []
        if lock_hits:
            checks.append({"name": "lock/faulthandler lines in log", "pass": True, "value": len(lock_hits)})
        if tail_util is not None:
            checks.append({"name": "tail GPU utilization <= 5% (idle)", "pass": tail_util <= 5.0, "value": round(tail_util, 1)})
    else:
        cause, title = "unknown_hang", "Hang cause not determined from log alone"
        owner = "model owner"
        action = "Reproduce with PYTHONFAULTHANDLER=1, TORCH_DISTRIBUTED_DEBUG=DETAIL and gpu-monitor.sh attached."
        checks = []

    numbers: dict = {"collective_lines": len(coll_hits), "dataloader_lines": len(dl_hits),
                     "lock_lines": len(lock_hits), "ranks_seen": ranks_seen,
                     "tail_step_progress": progressing, "run_completed": perf_line is not None}
    if tail_util is not None:
        numbers["tail_gpu_util_pct"] = round(tail_util, 1)
    if tail_util_max is not None:
        numbers["tail_gpu_util_max_pct"] = round(tail_util_max, 1)
    if tail_iow is not None:
        numbers["tail_iowait_pct"] = round(tail_iow, 1)
    emit({"cause": cause, "title": title, "owner": owner, "action": action,
          "checks": checks, "numbers": numbers, "monitor_gpus": mon_gpus,
          "evidence_lines": (coll_hits or dl_hits or lock_hits)[:5]}, args.out)


def _per_gpu_peak_vram(path: str | None) -> tuple[dict[str, float], float | None]:
    if not path or not Path(path).is_file():
        return {}, None
    peaks: dict[str, float] = {}
    with Path(path).open(newline="", errors="replace") as f:
        for row in csv.DictReader(f):
            gpu = row.get("gpu", "0")
            val = row.get("vram_pct") or row.get("vram")
            if val is not None and val != "":
                try:
                    v = float(val)
                except ValueError:
                    continue
                k = f"gpu_{gpu}"
                if k not in peaks or v > peaks[k]:
                    peaks[k] = round(v, 1)
    return dict(sorted(peaks.items())), (max(peaks.values()) if peaks else None)


def cmd_diagnose_oom(args: argparse.Namespace) -> None:
    text = Path(args.log).read_text(errors="replace") if args.log and Path(args.log).is_file() else ""
    lines = text.splitlines()
    mon, mon_gpus = load_monitor(args.monitor) if args.monitor and Path(args.monitor).is_file() else ([], [])
    per_gpu_peaks, max_gpu_peak = _per_gpu_peak_vram(args.monitor)

    def grab(rx: re.Pattern) -> float | None:
        m = rx.search(text)
        return round(_to_gib(float(m.group(1)), m.group(2)), 2) if m else None

    req_gib = grab(_OOM_REQ_RE)
    cap_gib = grab(_OOM_CAP_RE)
    free_gib = grab(_OOM_FREE_RE)
    alloc_gib = grab(_OOM_ALLOC_RE)
    unalloc_gib = grab(_OOM_UNALLOC_RE)
    host_oom_hits = [line for line in lines if _HOST_OOM_RE.search(line)]
    gpu_oom_re = re.compile(r"OutOfMemoryError|(?:HIP|CUDA) out of memory", re.I)
    gpu_oom_hits = [line for line in lines if gpu_oom_re.search(line)]
    steps = steps_before_oom(lines, gpu_oom_re)
    early_oom = steps is not None and steps < LEAK_MIN_STEPS

    vram_series = [r["vram"] for r in mon if r.get("vram") is not None]
    rss_series = [r["rss"] for r in mon if r.get("rss") is not None]
    vram_growth = (vram_series[-1] - vram_series[0]) if len(vram_series) >= 4 else None
    peak_vram = max_gpu_peak if max_gpu_peak is not None else (max(vram_series) if vram_series else None)
    rss_growth = (rss_series[-1] - rss_series[0]) if len(rss_series) >= 4 else None

    can_test_expandable = False
    if host_oom_hits and not gpu_oom_hits:
        cause, title = "host_oom", "Host RAM exhaustion (OOM killer / MemoryError)"
        owner = "model owner (host memory / data loader)"
        action = "Reduce DataLoader num_workers, disable pin_memory, or shrink in-memory dataset caches."
        checks = [{"name": "host OOM signature in log", "pass": True, "value": len(host_oom_hits)}]
    elif unalloc_gib is not None and unalloc_gib >= 1.0 and (req_gib is None or unalloc_gib >= 0.25 * req_gib):
        cause, title = "gpu_fragmentation", "GPU OOM from allocator fragmentation"
        owner = "model owner"
        action = "Set PYTORCH_HIP_ALLOC_CONF=expandable_segments:True to eliminate reserved-but-unallocated fragmentation."
        can_test_expandable = True
        checks = [{"name": "reserved-but-unallocated VRAM >= 1 GiB and >= 25% of the request", "pass": True, "value": unalloc_gib}]
    elif vram_growth is not None and vram_growth >= 15.0 and not early_oom:
        cause, title = "gpu_leak", "GPU OOM from monotonic VRAM growth (memory leak)"
        owner = "model owner"
        action = "Inspect tensors retained across steps (detached losses, history lists, caches) and capture a PyTorch memory snapshot."
        checks = [{"name": "VRAM grew >= 15 pts before OOM", "pass": True, "value": round(vram_growth, 1)},
                  {"name": f"OOM after >= {LEAK_MIN_STEPS} finished steps", "pass": steps is not None,
                   "value": steps if steps is not None else "no step counter in log"}]
    elif gpu_oom_hits or req_gib is not None or (peak_vram is not None and peak_vram >= 95.0):
        cause, title = "gpu_capacity", "GPU OOM: workload exceeds VRAM capacity"
        owner = "model owner"
        action = "Lower batch size / sequence length / max_num_seqs (--arg), enable activation checkpointing, or increase tensor parallelism."
        checks = [{"name": "GPU OOM with low unallocated reserved memory", "pass": True, "value": alloc_gib or peak_vram}]
        if early_oom:
            checks.append({"name": f"OOM within the first {LEAK_MIN_STEPS} steps (growth is the step itself, not a leak)",
                           "pass": True, "value": steps})
    else:
        cause, title = "unknown_oom", "OOM cause not determined from log alone"
        owner = "model owner"
        action = "Reproduce with gpu-monitor.sh attached and full PyTorch traceback."
        checks = []

    numbers = {k: v for k, v in {
        "requested_gib": req_gib, "capacity_gib": cap_gib, "free_gib": free_gib,
        "allocated_gib": alloc_gib, "reserved_unallocated_gib": unalloc_gib,
        "peak_vram_pct": round(peak_vram, 1) if peak_vram is not None else None,
        "max_gpu_peak_vram_pct": round(max_gpu_peak, 1) if max_gpu_peak is not None else None,
        "per_gpu_peak_vram_pct": per_gpu_peaks or None,
        "vram_growth_pct": round(vram_growth, 1) if vram_growth is not None else None,
        "steps_before_oom": steps,
        "rss_growth_mb": round(rss_growth, 1) if rss_growth is not None else None,
    }.items() if v is not None}
    emit({"cause": cause, "title": title, "owner": owner, "action": action,
          "can_test_expandable": can_test_expandable, "checks": checks,
          "numbers": numbers, "monitor_gpus": mon_gpus,
          "evidence_lines": (gpu_oom_hits or host_oom_hits)[:5]}, args.out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("triage", help="route a symptom and a log")
    p.add_argument("--log", help="run log (optional before the first run)")
    p.add_argument("--symptom", default="")
    p.add_argument("--kind", choices=["numeric", "slowdown", "hang", "oom"], help="force the route")
    p.add_argument("--tag", help="model tag, for priors")
    p.add_argument("--incidents", default=".mad-debug/incidents.jsonl")
    p.add_argument("--out")
    p.set_defaults(func=cmd_triage)

    p = sub.add_parser("bridge", help="write a plain run script for a madengine model")
    p.add_argument("--discover", required=True, help="madengine discover --json output")
    p.add_argument("--build-manifest", help="build_manifest.json (for the image)")
    p.add_argument("--tag", required=True, help="model name, e.g. pyt_fam/pyt_fam_fastwam_geak")
    p.add_argument("--context", default="", help="additional-context JSON (docker_env_vars, docker_mounts)")
    p.add_argument("--repo", default=".", help="MAD repo root")
    p.add_argument("--out", help="run.sh path (default tools/numeric-doctor/artifacts/mad-<model>/run.sh)")
    p.set_defaults(func=cmd_bridge)

    p = sub.add_parser("curve", help="throughput curve, drop point and shape from a log")
    p.add_argument("--log", action="append", required=True, help="log, or name=path for one rank")
    p.add_argument("--pattern", help="regex with named groups step and value")
    p.add_argument("--lower-is-better", action="store_true", help="with --pattern: the value is a time")
    p.add_argument("--probe", help="probe JSONL: when the log has no throughput lines, take tokens/s from its step times")
    p.add_argument("--out")
    p.set_defaults(func=cmd_curve)

    p = sub.add_parser("sample", help="append one monitor row (amd-smi metric and /proc)")
    p.add_argument("--csv", required=True)
    p.add_argument("--pid", type=int, help="training process, for its resident memory")
    p.add_argument("--from-json", help="read amd-smi metric JSON from a file (tests)")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("score", help="score each cause's prediction")
    p.add_argument("--curve", required=True)
    p.add_argument("--monitor", help="monitor CSV from sample")
    p.add_argument("--probe", help="probe JSONL from debug-probe")
    p.add_argument("--log", help="raw log file (for serving engine stats when --mode serving/auto)")
    p.add_argument("--mode", choices=["auto", "training", "serving"], default="auto")
    p.add_argument("--out")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("intervention", help="the context that tests one cause")
    p.add_argument("--cause", required=True, choices=ALL_CAUSES)
    p.add_argument("--context", default="", help="base additional-context JSON")
    p.add_argument("--arg", help="model argument, e.g. num_workers=8 (data, periodic)")
    p.add_argument("--align", help="a score or alignment JSON with t_start, t_drop (workload, slow_rank)")
    p.add_argument("--cooldown", type=int, default=600, help="seconds to cool down (throttle)")
    p.add_argument("--out")
    p.set_defaults(func=cmd_intervention)

    p = sub.add_parser("verify", help="does an intervention or a second run confirm the cause")
    p.add_argument("--cause", required=True, choices=ALL_CAUSES)
    p.add_argument("--baseline", required=True, help="curve.json of the run that showed the drop")
    p.add_argument("--intervention", help="curve.json of the intervention run")
    p.add_argument("--second", help="curve.json of a second clean run")
    p.add_argument("--second-supports", action="store_true", help="the second run's score supports this cause")
    p.add_argument("--out")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("diagnose-hang", help="classify a hang from its log and optional monitor CSV")
    p.add_argument("--log", help="run log")
    p.add_argument("--monitor", help="monitor CSV from sample")
    p.add_argument("--out")
    p.set_defaults(func=cmd_diagnose_hang)

    p = sub.add_parser("diagnose-oom", help="classify a GPU or host OOM from its log and optional monitor CSV")
    p.add_argument("--log", help="run log")
    p.add_argument("--monitor", help="monitor CSV from sample")
    p.add_argument("--out")
    p.set_defaults(func=cmd_diagnose_oom)

    p = sub.add_parser("lease", help="admit and record one ticket's budget")
    p.add_argument("op", choices=["init", "admit", "record", "show"])
    p.add_argument("--file", required=True)
    p.add_argument("--max-runtime-sec", type=int, default=8 * 3600)
    p.add_argument("--max-gpus", type=int, default=8)
    p.add_argument("--max-llm-usd", type=float, default=20.0)
    p.add_argument("--purpose", default="")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--runtime-sec", type=int, default=0)
    p.add_argument("--llm-usd", type=float, default=0.0)
    p.add_argument("--id")
    p.add_argument("--measured-runtime-sec", type=int)
    p.add_argument("--measured-llm-usd", type=float)
    p.set_defaults(func=cmd_lease)

    p = sub.add_parser("card", help="write result.json, report.md, drafts and the incident card")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--findings", help="JSON list of findings (id, title, claim, cause, self_check, verification, numbers, owner)")
    p.add_argument("--symptom", required=True)
    p.add_argument("--route", required=True, choices=["numeric", "slowdown", "hang", "oom", "out_of_scope", "unknown"])
    p.add_argument("--tag")
    p.add_argument("--triage")
    p.add_argument("--curve")
    p.add_argument("--score")
    p.add_argument("--lease")
    p.add_argument("--incidents", default=".mad-debug/incidents.jsonl")
    p.set_defaults(func=cmd_card)

    p = sub.add_parser("accept", help="a person accepts one finding")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--finding", required=True)
    p.add_argument("--by", required=True)
    p.set_defaults(func=cmd_accept)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
