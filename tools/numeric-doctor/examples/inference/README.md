This directory contains the inference examples of using Numeric Doctor.

| Example | What it is |
| --- | --- |
| [`deepseek_mla_decode_wrong/`](deepseek_mla_decode_wrong/) | A DeepSeek-V3-shaped MLA batched greedy decode (bf16, 128 heads, page size 1): **no NaN** -- the model's fp32 parity check reports wrong attention outputs on some calls, and greedy tokens differ between identical passes; MI350X |
