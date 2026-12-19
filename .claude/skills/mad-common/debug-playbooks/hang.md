# Hang Investigation Playbook (`mad-debug` v2)

Loaded only when `triage.route == "hang"`.

## Inputs
- `<run>/hang_digest.json` from `hang_digest.py` (< 2 KB)
- `<run>/hang.json` from `debug-tools.py diagnose-hang`

## Rules
1. **Never read raw multi-thousand-line logs first.** Start from `hang_digest.json`.
2. **Branch on `classification`:**
   - `collective_hang`: Check `flight_recorder.missing_ranks`, `stalled_op`, and `stacks.grouped_by_frame`. Open the exact `file:line` where the missing rank diverged from the stalled ranks. Look for asymmetric control flow around collectives (`if rank == 0:`, early `break`/`continue`, conditional eval/checkpoint).
   - `gpu_busy_hang`: `tail_gpu_util_max_pct >= 90%` means a stuck kernel or spinlock. Do not guess Python locks; recommend a short `rocprofv3` dispatch capture and inspect custom/Triton kernel launch bounds.
   - `dataloader_hang`: Inspect DataLoader construction (`num_workers`, `persistent_workers`, `multiprocessing_context`, `/dev/shm` usage). Propose `--arg num_workers=0` as the first isolation test.
   - `host_deadlock`: Inspect `stacks.grouped_by_frame` for lock acquisition (`threading.Lock`, `RLock`, `Queue.get`, `Event.wait`) and identify the lock inversion or unjoined thread.
3. **Output:** Write `<run>/proposal.json` (and `<run>/fix.patch` if a source fix is clear) with `root_cause_file`, `root_cause_line`, `explanation`, and `verification_command`.
4. **Never self-verify:** Hand the proposal to the fresh verifier. Only a clean rerun past the hang step promotes the finding to `verified`.
