This directory contains the training examples of using Numeric Doctor.

| Example | What it is |
| --- | --- |
| [`dit_fp8_train_nan/`](dit_fp8_train_nan/) | a small DiT trained in FP8 (torchao float8) with PyTorch TunableOp on, one trainer per GPU on 8 gfx950 GPUs: `Gradient norm is not finite` at step 0 on every GPU; self-contained, one command, public `rocm/primus` image |
