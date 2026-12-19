# Training Slowdown Investigation Playbook (`mad-debug` v2)

Loaded only when `triage.route == "slowdown"` and `workload_kind != "serving"`.

## Inputs
- `<run>/score.json` from `debug-tools.py score`
- `<run>/curve.json` from `debug-tools.py curve`
- Optional `<run>/window_diff.json` from `kernel-tools.py diff`

## Rules
1. **Auto-discover intervention knobs** before asking the user for `--arg`:
   - Read `scripts/<dir>/run.sh` and `scripts/<dir>/models.json` for the resolved model tag.
   - Map `data` → worker/prefetch flag (e.g., `dataloader_num_workers=4`, `num_workers=4`); `periodic` → checkpoint/eval interval flag (e.g., `save_steps=500`, `eval_steps=500`); `memory` → `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`.
2. **Escalation for `workload`, `slow_rank`, or `no_data` with a confirmed drop:**
   - Read `window_diff.json` (`new_kernels`, `slower_kernels`, `idle_share_delta`).
   - Inspect the model code for dynamic shapes, `torch.compile` graph breaks/recompiles, or host-device syncs (`.item()`, `.cpu()`, `torch.cuda.synchronize()`).
3. **Output:** Write `<run>/proposal.json` with the exact intervention knob or patch. Only `debug-tools.py verify` on a clean rerun promotes the finding to `verified`.
