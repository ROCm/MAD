"""GPU-free unit tests for Week 4: knob_discovery.py and serving_metrics.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COMMON = REPO / ".claude" / "skills" / "mad-common"
KNOB = COMMON / "knob_discovery.py"
SERVING = COMMON / "serving_metrics.py"


class TestWeek4PerfAndServing(unittest.TestCase):
    def test_knob_discovery_data_periodic_memory_and_kv_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "run.sh").write_text(
                "#!/usr/bin/env bash\n"
                "python3 train.py --dataloader_num_workers 0 --save_steps 10\n"
            )
            (d / "serve.sh").write_text(
                "#!/usr/bin/env bash\n"
                "vllm serve Qwen/Qwen3-8B --gpu-memory-utilization 0.85 --max-num-seqs 256\n"
            )

            for cause, expected in (
                ("data", "dataloader_num_workers=4"),
                ("periodic", "save_steps=500"),
                ("memory", "PYTORCH_HIP_ALLOC_CONF=expandable_segments:True"),
                ("kv_cache", "gpu_memory_utilization=0.92"),
            ):
                res = subprocess.run(
                    [sys.executable, str(KNOB), "--cause", cause, "--script-dir", str(d)],
                    capture_output=True, text=True, check=True,
                )
                data = json.loads(res.stdout)
                self.assertEqual(data["status"], "found", cause)
                self.assertEqual(data["proposal"], expected)

    def test_serving_metrics_parse_vllm_and_sglang(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vllm_txt = Path(td) / "vllm.prom"
            vllm_txt.write_text(
                "# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage\n"
                'vllm:gpu_cache_usage_perc{model_name="Qwen3-8B"} 0.964\n'
                'vllm:num_requests_waiting{model_name="Qwen3-8B"} 18\n'
                'vllm:num_requests_running{model_name="Qwen3-8B"} 32\n'
                'vllm:num_preemptions_total{model_name="Qwen3-8B"} 7\n'
                'vllm:avg_generation_throughput_toks_per_s{model_name="Qwen3-8B"} 1420.5\n'
            )
            res = subprocess.run(
                [sys.executable, str(SERVING), "parse", "--input", str(vllm_txt)],
                capture_output=True, text=True, check=True,
            )
            v = json.loads(res.stdout)
            self.assertEqual(v["engine"], "vllm")
            self.assertEqual(v["kv_cache_usage_pct"], 96.4)
            self.assertTrue(v["kv_cache_saturated"])
            self.assertEqual(v["requests_waiting"], 18.0)
            self.assertEqual(v["preemptions_total"], 7.0)
            self.assertEqual(v["gen_throughput_tps"], 1420.5)

            sglang_txt = Path(td) / "sglang.prom"
            sglang_txt.write_text(
                'sglang:token_usage{model="DeepSeek"} 0.72\n'
                'sglang:num_queue_reqs{model="DeepSeek"} 4\n'
                'sglang:num_running_reqs{model="DeepSeek"} 16\n'
                'sglang:gen_throughput{model="DeepSeek"} 2890.0\n'
            )
            res2 = subprocess.run(
                [sys.executable, str(SERVING), "parse", "--input", str(sglang_txt)],
                capture_output=True, text=True, check=True,
            )
            s = json.loads(res2.stdout)
            self.assertEqual(s["engine"], "sglang")
            self.assertEqual(s["kv_cache_usage_pct"], 72.0)
            self.assertFalse(s["kv_cache_saturated"])
            self.assertEqual(s["requests_waiting"], 4.0)
            self.assertEqual(s["gen_throughput_tps"], 2890.0)


if __name__ == "__main__":
    unittest.main()
