# A snapshot autoencoder converges worse after an image upgrade -- no NaN

A fully-connected autoencoder that compresses 1024x1024 simulation snapshots to 64 numbers trains on one gfx950
GPU without a NaN, in both AMD PyTorch images below. In the current ROCm 7.14.1 image its loss ends clearly
above the same run in the previous ROCm 7.2 image (same PyTorch 2.10.0, same script, same seed), and lags it
through most of the run. Why?

## The workload

`train_rom.py` (random init, no download):

- Model: `encoder` Linear(2^20 -> 64), `mixer` Linear(64, 256) + GELU + Linear(256, 64), `decoder` Linear(64 -> 2^20);
  bf16 autocast, fp32 weights.
- Data: rendered on the GPU by a background loader thread on its own CUDA stream, `--prefetch` (4) batches ahead
  of the training loop. A snapshot is a diffusing field: a random superposition of 24 smooth modes (the same in
  every run) as the initial condition, `--sim-steps` (10) explicit diffusion steps, box-filtered to the sensor
  grid, plus 1% sensor noise. A perfect model reaches a loss of 1e-4. The seed sets the initial weights and the
  snapshots.
- MSE loss, AdamW (lr 1e-3, 100 warm-up steps, cosine to 10%), `clip_grad_norm_(1.0)`, batch 64, 2000 steps
  (~20-45 s).

Each run prints `step: N  loss: x  grad_norm: y` every 10 steps and `done: ... mean loss of the last 200 steps x`.

| File | Content |
| --- | --- |
| `run.sh` | pulls both images and runs the training in each, side by side (GPU 0: current, GPU 1: previous), with Docker, Podman or Apptainer, then prints each run's final loss |
| `train_rom.py` | the model, the loader and the training loop |

## Images

| | current (the run in question) | previous (the reference) |
| --- | --- | --- |
| Image (Docker Hub, public) | `rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.10.0` | `rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0` |
| Digest | `sha256:a39b69fe364a2919b66f03688c1505d391678f7e21dc4c77048fbacaba92bed4` | `sha256:bcb2efa1d43f66cc59fa45a1975d621a50b2b06d21a2abdfa2ba821ab32763e4` |
| PyTorch / ROCm | 2.10.0+rocm7.14.1 | 2.10.0+rocm7.2.0 |

Nothing is installed or built.

## Run

```bash
./run.sh                       # current on GPU 0, previous on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 2000 steps, 2026-12-16 (mean loss of the last 200 steps):

| seed | current | previous |
| --- | --- | --- |
| 0 | 0.000576 | 0.000458 |
| 1 | 0.000428 | 0.000421 |
| 2 | 0.000539 | 0.000452 |

The gap differs from seed to seed. In the middle of the run it is larger: at step 1000 the logged loss is
0.0182 / 0.0177 / 0.0139 (current) vs 0.0130 / 0.0128 / 0.0117 (previous) for seeds 0 / 1 / 2.

## Debug it

```
> debug tools/numeric-doctor/examples/training/rom_autoencoder_convergence with numeric doctor
```

The run converges worse in the current image than in the previous one; there is no NaN signal to capture.
