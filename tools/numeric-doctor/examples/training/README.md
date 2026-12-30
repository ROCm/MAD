This directory contains the training examples of using Numeric Doctor.

| Example | What it is |
| --- | --- |
| [`qwen3_moe_gradient_nan_nohint/`](qwen3_moe_gradient_nan_nohint/) | Qwen3 MoE FSDP+TP+EP training (torchtitan) on 8 gfx950 GPUs: grad_norm jumps to the thousands and beyond on some steps, then `Loss is not finite`; one command on a Slurm + Apptainer cluster |
| [`rom_autoencoder_convergence/`](rom_autoencoder_convergence/) | A fully-connected autoencoder for 1024x1024 simulation snapshots on one gfx950 GPU: no NaN, but after moving from the ROCm 7.2 to the ROCm 7.14.1 PyTorch image its loss ends clearly higher (a convergence gap); public rocm/pytorch images |
