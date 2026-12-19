# Serving Slowdown Investigation Playbook (`mad-debug` v2)

Loaded only when `triage.route == "slowdown"` and `workload_kind == "serving"` (vLLM / SGLang).

## Inputs
- `<run>/score.json` (serving causes: `kv_cache`, `throttle`, `memory`, `host_cpu`, `request_mix`, `slow_rank`)
- `<run>/curve.json` and optional Prometheus `/metrics` snapshot

## Rules
1. **Branch on top-ranked serving cause:**
   - `kv_cache`: Check KV-cache utilization (`>= 90%`), `Waiting` / `Swapped` queues, and preemptions. Propose tuning `--gpu-memory-utilization`, `--max-num-seqs`, `--max-model-len`, or prefix caching.
   - `host_cpu`: Check host CPU / iowait saturation during tokenization or detokenization; inspect async output processing and worker counts.
   - `request_mix`: Check prompt/output length shift or concurrency spike; confirm whether per-token latency actually regressed or workload simply grew.
   - `throttle` / `memory` / `slow_rank`: Follow hardware monitor and multi-rank verification checks.
2. **Output:** Write `<run>/proposal.json`. Verify with a clean serving rerun through `debug-tools.py verify`.
