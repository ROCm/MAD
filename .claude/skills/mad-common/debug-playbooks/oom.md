# OOM Investigation Playbook (`mad-debug` v2)

Loaded only when `triage.route == "oom"`.

## Inputs
- `<run>/oom_digest.json` from `oom_digest.py` (< 2 KB)
- `<run>/oom.json` from `debug-tools.py diagnose-oom`

## Rules
1. **Start from `oom_digest.json`** — check `max_gpu_peak_vram_pct`, `unallocated_reserved_gib`, `category_breakdown_gib`, `top_callsites`, and `leak_growth_callsites`.
2. **Branch on `classification`:**
   - `gpu_fragmentation`: Confirm `can_test_expandable == true` and test `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`. If OOM persists, inspect `top_callsites` for variable-shape buffers causing allocator churn.
   - `gpu_leak`: Inspect `leak_growth_callsites[0].frame` at the exact `file:line`. Look for tensors retained with `requires_grad=True` (e.g., `losses.append(loss)` instead of `loss.detach().item()`), unbounded caches, or growing lists across steps. Write `<run>/fix.patch`.
   - `gpu_capacity`: Use `category_breakdown_gib` + `oom_request_gib` to choose the least-invasive config mitigation from `run.sh` / `models.json`:
     - Activations dominate → enable activation/gradient checkpointing.
     - Batch/KV cache dominates → reduce micro-batch size (with grad accumulation) or `max_num_seqs` / `max_model_len`.
     - Parameters/optimizer dominate → increase TP/FSDP sharding or enable ZeRO-2/3.
   - `host_oom`: Reduce DataLoader `num_workers`, disable `pin_memory`, or shrink in-memory dataset prefetch.
3. **Output:** Write `<run>/proposal.json` (and `<run>/fix.patch` when applicable). Hand to the fresh verifier to confirm OOM resolution + throughput delta.
