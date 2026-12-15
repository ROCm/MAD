This directory contains the training examples of using Numeric Doctor.

| Example | What it is |
| --- | --- |
| [`qwen3_moe_gradient_nan_nohint/`](qwen3_moe_gradient_nan_nohint/) | Qwen3 MoE FSDP+TP+EP training (torchtitan) on 8 gfx950 GPUs: grad_norm jumps to the thousands and beyond on some steps, then `Loss is not finite`; one command on a Slurm + Apptainer cluster |
