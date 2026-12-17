#!/usr/bin/env python3
"""Write the synthetic slowdown fixtures for test_debug_tools.py.

Each directory holds one run that shows one known cause, plus the files the
slowdown route reads:

    train.log      step lines (tps or ms/iter) like a training log
    monitor.csv    host monitor rows, the columns sample writes
    probe.jsonl    in-process probe rows, when the probe would be on

The generator is deterministic (fixed seed). Run it only to change a fixture:

    python3 tools/tests/fixtures/debug/gen.py
"""

import csv
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent
STEPS = 200
DROP = 120                 # the step where the slowdown starts
T0 = 1_700_000_000.0       # epoch seconds of the first step
BASE_STEP_S = 1.0          # healthy step time
BASE_TOKENS = 4096
MONITOR_EVERY_S = 2.0
MON_FIELDS = ["t", "gpu", "sclk_mhz", "temp_c", "power_w", "util_pct", "vram_pct",
              "throttle", "ecc_uncorrectable", "iowait_pct", "proc_rss_mb"]


def noise(rng: random.Random, pct: float = 1.0) -> float:
    return 1 + rng.uniform(-pct, pct) / 100


def run_timeline(step_time, tokens):
    """Per-step end times and the total duration."""
    t, ends = 0.0, []
    for s in range(1, STEPS + 1):
        t += step_time(s)
        ends.append(t)
    return ends


def write_monitor(path: Path, ends, sample):
    """One row per MONITOR_EVERY_S seconds, values from sample(elapsed_s)."""
    total = ends[-1]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MON_FIELDS)
        writer.writeheader()
        k = 0
        while k * MONITOR_EVERY_S <= total + MONITOR_EVERY_S:
            elapsed = k * MONITOR_EVERY_S
            row = sample(elapsed)
            writer.writerow({"t": round(T0 + elapsed, 3), "gpu": 0, "iowait_pct": 0.1, "proc_rss_mb": 50000,
                             "ecc_uncorrectable": 0, **row})
            k += 1


def write_log(path: Path, ends, metric, rng, step_time_of, tokens_of):
    with path.open("w") as f:
        for s in range(1, STEPS + 1):
            loss = 3.0 - 0.001 * s + rng.uniform(-0.01, 0.01)
            if metric == "tps":
                tps = tokens_of(s) / step_time_of(s)
                f.write(f"step: {s}  loss: {loss:.4f}  tps: {tps:,.0f}\n")
            else:
                f.write(f"step: {s}  loss: {loss:.4f}  ms/iter: {step_time_of(s) * 1000:.1f}\n")


def write_probe(path: Path, ends, tokens_of, alloc, reserved, waits, gc_pause=None, recompiles=None):
    with path.open("w") as f:
        for s in range(1, STEPS + 1):
            row = {"t": round(T0 + ends[s - 1], 3), "step": s, "rank": 0, "tokens": tokens_of(s),
                   "alloc_mb": round(alloc(s), 1), "reserved_mb": round(reserved(s), 1),
                   "retries": 0, "dataloader_wait_s": round(waits(s), 4),
                   "gc_pause_s": round(gc_pause(s) if gc_pause else 0.001, 4),
                   "recompiles": recompiles(s) if recompiles else 0}
            f.write(json.dumps(row) + "\n")


def healthy_step(rng):
    return lambda s: BASE_STEP_S * noise(rng)


def drop_step(rng, factor):
    return lambda s: BASE_STEP_S * (factor if s >= DROP else 1.0) * noise(rng)


def memory(rng):
    """Allocated memory and VRAM climb through the run; the step time rises at DROP."""
    step = drop_step(rng, 1.25)
    ends = run_timeline(step, BASE_TOKENS)
    write_log(OUT / "memory/train.log", ends, "tps", rng, lambda s: step(s), lambda s: BASE_TOKENS)
    alloc = lambda s: 20000 + 60 * s                      # steady climb
    reserved = lambda s: alloc(s) + 800 + 12 * s           # gap grows too: fragmentation
    write_probe(OUT / "memory/probe.jsonl", ends, lambda s: BASE_TOKENS, alloc, reserved,
                waits=lambda s: 0.002)
    vram = lambda elapsed: 40 + 35 * min(1.0, elapsed / ends[-1])   # percent of VRAM
    write_monitor(OUT / "memory/monitor.csv", ends, lambda e: {
        "sclk_mhz": 2100, "temp_c": 60, "power_w": 600, "util_pct": 98, "vram_pct": round(vram(e), 2),
        "throttle": 0})


def throttle(rng):
    """Clock falls 24% at DROP with a throttle flag; the step time follows the clock."""
    step = drop_step(rng, 1.25)
    ends = run_timeline(step, BASE_TOKENS)
    write_log(OUT / "throttle/train.log", ends, "tps", rng, lambda s: step(s), lambda s: BASE_TOKENS)

    def clock(e):
        idx = next((i for i, t in enumerate(ends) if t >= e), len(ends) - 1)
        return 1600 if idx + 1 >= DROP else 2100
    write_monitor(OUT / "throttle/monitor.csv", ends, lambda e: {
        "sclk_mhz": clock(e), "temp_c": 80 if clock(e) == 1600 else 62, "power_w": 700,
        "util_pct": 98, "vram_pct": 50, "throttle": 1 if clock(e) == 1600 else 0})


def data(rng):
    """GPU utilization falls to 60% at DROP while clock and power stay normal; the batch wait grows."""
    step = drop_step(rng, 1.25)
    ends = run_timeline(step, BASE_TOKENS)
    write_log(OUT / "data/train.log", ends, "tps", rng, lambda s: step(s), lambda s: BASE_TOKENS)
    write_probe(OUT / "data/probe.jsonl", ends, lambda s: BASE_TOKENS,
                alloc=lambda s: 20000, reserved=lambda s: 21000,
                waits=lambda s: 0.002 if s < DROP else 0.06)

    def util(e):
        idx = next((i for i, t in enumerate(ends) if t >= e), len(ends) - 1)
        return 60 if idx + 1 >= DROP else 98
    write_monitor(OUT / "data/monitor.csv", ends, lambda e: {
        "sclk_mhz": 2100, "temp_c": 60, "power_w": 600, "util_pct": util(e), "vram_pct": 50, "throttle": 0})


def periodic(rng):
    """A checkpoint every 25 steps costs more each time; no lasting drop."""
    def step(s):
        extra = (1 + s / 40) if s % 25 == 0 else 0.0
        return BASE_STEP_S * (1 + extra) * noise(rng)
    ends = run_timeline(step, BASE_TOKENS)
    write_log(OUT / "periodic/train.log", ends, "tps", rng, lambda s: step(s), lambda s: BASE_TOKENS)


def workload(rng):
    """Tokens per step rise 25% at DROP and the step time follows: time per token stays flat."""
    def tokens(s):
        return BASE_TOKENS * (1.25 if s >= DROP else 1.0)

    def step(s):
        return BASE_STEP_S * (tokens(s) / BASE_TOKENS) * noise(rng)
    ends = run_timeline(step, BASE_TOKENS)
    write_log(OUT / "workload/train.log", ends, "ms", rng, lambda s: step(s), tokens)
    write_probe(OUT / "workload/probe.jsonl", ends, tokens, alloc=lambda s: 20000, reserved=lambda s: 21000,
                waits=lambda s: 0.002, recompiles=lambda s: 0 if s < DROP else 1)


def slow_rank(rng):
    """Rank 1 slows 30% at step 120; rank 0 stays healthy."""
    for rank, factor in ((0, 1.0), (1, 1.4)):
        step = drop_step(rng, factor)
        ends = run_timeline(step, BASE_TOKENS)
        path = OUT / f"slow_rank/rank{rank}.log"
        write_log(path, ends, "tps", rng, lambda s, st=step: st(s), lambda s: BASE_TOKENS)


def healthy(rng):
    """No drop, no periodic dips: every cause must come back unsupported."""
    step = healthy_step(rng)
    ends = run_timeline(step, BASE_TOKENS)
    write_log(OUT / "healthy/train.log", ends, "tps", rng, lambda s: step(s), lambda s: BASE_TOKENS)
    write_monitor(OUT / "healthy/monitor.csv", ends, lambda e: {
        "sclk_mhz": 2100, "temp_c": 60, "power_w": 600, "util_pct": 98, "vram_pct": 50, "throttle": 0})


def numeric(rng):
    """A run whose loss turns non-finite at step 150 (a numeric route, no slowdown)."""
    (OUT / "numeric").mkdir(exist_ok=True)
    lines = []
    for s in range(1, 151):
        lines.append(f"step: {s}  loss: {3.0 - 0.001 * s:.4f}  tps: 4,096")
    lines.append("step: 150  loss: nan  grad_norm: nan")
    lines.append("Loss is not finite at step 150; stopping.")
    (OUT / "numeric/train.log").write_text("\n".join(lines) + "\n")


def main():
    rng = random.Random(20261216)
    for name in ("memory", "throttle", "data", "periodic", "workload", "slow_rank", "healthy"):
        (OUT / name).mkdir(exist_ok=True)
    for fn in (memory, throttle, data, periodic, workload, slow_rank, healthy):
        fn(rng)
    numeric(rng)
    print("wrote fixtures under", OUT)


if __name__ == "__main__":
    main()
