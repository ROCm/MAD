#!/usr/bin/env python3
"""Prometheus /metrics parser & poller for vLLM / SGLang serving slowdowns (stdlib only).

Replaces brittle stdout-only scraping with structured Prometheus metric ingestion.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

_METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|\+Inf|-Inf)"
)

_METRIC_MAP = {
    # vLLM Prometheus metrics
    "vllm:num_requests_waiting": "requests_waiting",
    "vllm:num_requests_running": "requests_running",
    "vllm:num_requests_swapped": "requests_swapped",
    "vllm:gpu_cache_usage_perc": "kv_cache_usage_frac",
    "vllm:kv_cache_usage_perc": "kv_cache_usage_frac",
    "vllm:num_preemptions_total": "preemptions_total",
    "vllm:avg_generation_throughput_toks_per_s": "gen_throughput_tps",
    "vllm:avg_prompt_throughput_toks_per_s": "prompt_throughput_tps",
    # SGLang Prometheus metrics
    "sglang:num_queue_reqs": "requests_waiting",
    "sglang:num_running_reqs": "requests_running",
    "sglang:token_usage": "kv_cache_usage_frac",
    "sglang:gen_throughput": "gen_throughput_tps",
}


def parse_prometheus_text(text: str, ts: float | None = None) -> dict:
    """Parse vLLM or SGLang Prometheus /metrics text into one normalized dict."""
    engine = "unknown"
    values: dict[str, float] = {}
    for line in text.splitlines():
        st = line.strip()
        if not st or st.startswith("#"):
            continue
        m = _METRIC_LINE_RE.match(st)
        if not m:
            continue
        name, raw_val = m.group(1), m.group(2)
        if name.startswith("vllm:"):
            engine = "vllm"
        elif name.startswith("sglang:"):
            engine = "sglang"
        key = _METRIC_MAP.get(name)
        if not key:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        # Sum across label sets if a metric appears per-engine/shard, except fractions/throughput
        if key in values and key in ("requests_waiting", "requests_running", "requests_swapped", "preemptions_total"):
            values[key] += val
        else:
            values[key] = val

    kv_frac = values.get("kv_cache_usage_frac")
    kv_pct = round(kv_frac * 100.0, 2) if kv_frac is not None and kv_frac <= 1.0 else (
        round(kv_frac, 2) if kv_frac is not None else None
    )
    row: dict = {
        "t": round(ts if ts is not None else time.time(), 3),
        "engine": engine,
        "kv_cache_usage_pct": kv_pct,
        "requests_waiting": values.get("requests_waiting"),
        "requests_running": values.get("requests_running"),
        "requests_swapped": values.get("requests_swapped"),
        "preemptions_total": values.get("preemptions_total"),
        "gen_throughput_tps": values.get("gen_throughput_tps"),
        "prompt_throughput_tps": values.get("prompt_throughput_tps"),
    }
    row["kv_cache_saturated"] = bool(kv_pct is not None and kv_pct >= 90.0)
    return {k: v for k, v in row.items() if v is not None}


def cmd_parse(args: argparse.Namespace) -> int:
    text = Path(args.input).read_text(errors="replace")
    parsed = parse_prometheus_text(text)
    out = json.dumps(parsed, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out + "\n")
    else:
        print(out)
    return 0


def cmd_poll(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for idx in range(args.samples):
        try:
            with urllib.request.urlopen(args.url, timeout=args.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            row = parse_prometheus_text(body)
            with out_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        except Exception as exc:  # noqa: BLE001 - transient poll error must not stop monitoring
            with out_path.open("a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "error": str(exc)}) + "\n")
        if idx + 1 < args.samples:
            time.sleep(args.interval)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parse or poll vLLM/SGLang Prometheus /metrics.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_parse = sub.add_parser("parse")
    p_parse.add_argument("--input", required=True)
    p_parse.add_argument("--out", default=None)
    p_parse.set_defaults(func=cmd_parse)

    p_poll = sub.add_parser("poll")
    p_poll.add_argument("--url", required=True)
    p_poll.add_argument("--out", required=True)
    p_poll.add_argument("--interval", type=float, default=5.0)
    p_poll.add_argument("--samples", type=int, default=12)
    p_poll.add_argument("--timeout", type=float, default=3.0)
    p_poll.set_defaults(func=cmd_poll)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
