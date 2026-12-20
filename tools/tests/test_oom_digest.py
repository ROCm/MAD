"""GPU-free unit tests for mad-debug v2 oom_digest.py, per-GPU max VRAM, and OOM snapshot hook."""

import importlib.util
import json
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COMMON = REPO / ".claude" / "skills" / "mad-common"
DEBUG_TOOLS = COMMON / "debug-tools.py"
OOM_DIGEST = COMMON / "oom_digest.py"
PROBE_FILE = COMMON / "debug-probe" / "sitecustomize.py"


class TestOomDigestAndPerGpuMax(unittest.TestCase):
    def test_diagnose_oom_reports_per_gpu_max_vram_not_average(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "oom.log"
            mon = Path(td) / "monitor.csv"
            out = Path(td) / "oom.json"

            log.write_text(
                "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 31.20 GiB. "
                "GPU 0 has a total capacity of 288.00 GiB of which 28.00 GiB is free. "
                "259.80 GiB is allocated by PyTorch, and 0.06 GiB is reserved by PyTorch but unallocated.\n"
            )
            # GPU 0 spikes to 98.4% while GPUs 1-3 sit at 45.0%
            rows = ["t,gpu,sclk_mhz,temp_c,power_w,util_pct,vram_pct,throttle,ecc_uncorrectable,iowait_pct,proc_rss_mb"]
            for t in (1, 2, 3, 4):
                rows.append(f"{t},0,1800,60,300,80,{90.0 + t * 2.1:.1f},0,0,0.5,10000")
                for g in (1, 2, 3):
                    rows.append(f"{t},{g},1800,50,150,10,45.0,0,0,0.5,10000")
            mon.write_text("\n".join(rows) + "\n")

            subprocess.run(
                [sys.executable, str(DEBUG_TOOLS), "diagnose-oom",
                 "--log", str(log), "--monitor", str(mon), "--out", str(out)],
                check=True,
            )
            data = json.loads(out.read_text())
            self.assertEqual(data["cause"], "gpu_capacity")
            self.assertEqual(data["numbers"]["max_gpu_peak_vram_pct"], 98.4)
            self.assertEqual(data["numbers"]["peak_vram_pct"], 98.4)
            self.assertEqual(data["numbers"]["per_gpu_peak_vram_pct"]["gpu_0"], 98.4)
            self.assertEqual(data["numbers"]["per_gpu_peak_vram_pct"]["gpu_1"], 45.0)

    def test_oom_digest_snapshot_callsites_and_categories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "oom.log"
            snap = Path(td) / "snap.pickle"
            out = Path(td) / "digest.json"

            log.write_text(
                "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 16.00 GiB. "
                "GPU 0 has a total capacity of 288.00 GiB of which 12.00 GiB is free. "
                "250.00 GiB is allocated by PyTorch, and 0.20 GiB is reserved by PyTorch but unallocated.\n"
            )
            gib = 1024**3
            snapshot_obj = {
                "segments": [{
                    "blocks": [
                        {
                            "state": "active_allocated",
                            "size": int(64 * gib),
                            "frames": [
                                {"filename": "/usr/lib/python3.12/site-packages/torch/nn.py", "line": 10, "name": "call"},
                                {"filename": "/workspace/modeling_mla.py", "line": 142, "name": "decode_attention"},
                            ],
                        },
                        {
                            "state": "active_allocated",
                            "size": int(40 * gib),
                            "frames": [
                                {"filename": "/workspace/optim/adamw.py", "line": 55, "name": "step"},
                            ],
                        },
                        {
                            "state": "inactive",
                            "size": int(100 * gib),
                            "frames": [],
                        },
                    ],
                }],
            }
            with snap.open("wb") as f:
                pickle.dump(snapshot_obj, f)

            subprocess.run(
                [sys.executable, str(OOM_DIGEST),
                 "--log", str(log), "--snapshot", str(snap), "--out", str(out)],
                check=True,
            )
            d = json.loads(out.read_text())
            self.assertEqual(d["classification"], "gpu_capacity")
            self.assertEqual(d["top_callsites"][0]["frame"], "modeling_mla.py:142 in decode_attention")
            self.assertEqual(d["top_callsites"][0]["gib"], 64.0)
            self.assertEqual(d["category_breakdown_gib"]["activations_and_temp"], 64.0)
            self.assertEqual(d["category_breakdown_gib"]["optimizer_states"], 40.0)

    def test_oom_digest_category_uses_innermost_frames(self) -> None:
        # training_step is an outer frame of every allocation in a step: it must not make
        # forward-pass activations count as optimizer state.
        gib = 1024**3
        inner_act = {"filename": "/workspace/modeling_gpt2.py", "line": 329, "name": "forward"}
        trainer = {"filename": "/workspace/transformers/trainer.py", "line": 3800, "name": "training_step"}
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "snap.pickle"
            out = Path(td) / "digest.json"
            log = Path(td) / "oom.log"
            log.write_text(
                "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 16.00 GiB. "
                "GPU 0 has a total capacity of 288.00 GiB of which 12.00 GiB is free. "
                "250.00 GiB is allocated by PyTorch, and 0.20 GiB is reserved by PyTorch but unallocated.\n"
            )
            with snap.open("wb") as f:
                pickle.dump({"segments": [{"blocks": [
                    {"state": "active_allocated", "size": int(30 * gib), "frames": [inner_act, trainer]},
                ]}]}, f)
            subprocess.run(
                [sys.executable, str(OOM_DIGEST), "--log", str(log), "--snapshot", str(snap), "--out", str(out)],
                check=True,
            )
            d = json.loads(out.read_text())
            self.assertEqual(d["category_breakdown_gib"], {"activations_and_temp": 30.0})

    def test_oom_digest_leak_snapshot_diff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            early = Path(td) / "early.json"
            late = Path(td) / "late.json"
            out = Path(td) / "digest.json"
            gib = 1024**3
            early.write_text(json.dumps({
                "segments": [{"blocks": [
                    {"state": "active_allocated", "size": int(2 * gib),
                     "frames": [{"filename": "/workspace/train.py", "line": 91, "name": "append_history"}]},
                ]}],
            }))
            late.write_text(json.dumps({
                "segments": [{"blocks": [
                    {"state": "active_allocated", "size": int(10 * gib),
                     "frames": [{"filename": "/workspace/train.py", "line": 91, "name": "append_history"}]},
                ]}],
            }))
            subprocess.run(
                [sys.executable, str(OOM_DIGEST),
                 "--early-snapshot", str(early), "--late-snapshot", str(late), "--out", str(out)],
                check=True,
            )
            d = json.loads(out.read_text())
            self.assertEqual(d["classification"], "gpu_leak")
            self.assertEqual(d["confidence"], "high")
            self.assertEqual(d["leak_growth_callsites"][0]["frame"], "train.py:91 in append_history")
            self.assertEqual(d["leak_growth_callsites"][0]["growth_gib"], 8.0)

    # Recorded on MI350X: pyt_huggingface_gpt2 with MAD_MODEL_BATCH_SIZE=100000 runs out of memory
    # in the first forward pass while VRAM climbs 21 points. That climb is the step, not a leak.
    STEP0 = REPO / "tools" / "tests" / "fixtures" / "oom_step0_capacity"

    @staticmethod
    def _growing_monitor(path: Path) -> None:
        rows = ["t,gpu,sclk_mhz,temp_c,power_w,util_pct,vram_pct,throttle,ecc_uncorrectable,iowait_pct,proc_rss_mb"]
        rows += [f"{t},0,1800,60,300,80,{60 + t * 5},0,0,0.5,10000" for t in range(6)]
        path.write_text("\n".join(rows) + "\n")

    def test_step0_oom_with_vram_growth_is_capacity_not_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "oom.json"
            subprocess.run([sys.executable, str(DEBUG_TOOLS), "diagnose-oom", "--log", str(self.STEP0 / "log"),
                            "--monitor", str(self.STEP0 / "monitor.csv"), "--out", str(out)], check=True)
            data = json.loads(out.read_text())
            self.assertEqual(data["cause"], "gpu_capacity")
            self.assertEqual(data["numbers"]["steps_before_oom"], 0)
            self.assertGreaterEqual(data["numbers"]["vram_growth_pct"], 15.0)
            self.assertFalse(data["can_test_expandable"])
            digest = json.loads(subprocess.run(
                [sys.executable, str(OOM_DIGEST), "--log", str(self.STEP0 / "log"),
                 "--monitor", str(self.STEP0 / "monitor.csv")], check=True, capture_output=True, text=True).stdout)
            self.assertEqual(digest["classification"], "gpu_capacity")
            self.assertEqual(digest["steps_before_oom"], 0)

    def test_vram_growth_after_many_steps_is_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log, mon, out = Path(td) / "oom.log", Path(td) / "monitor.csv", Path(td) / "oom.json"
            log.write_text(
                "Running tokenizer on dataset: 100%|##| 3760/3760 [00:00<00:00]\n"
                " 27%|##   | 40/150 [01:10<03:12, 1.7s/it]\n"
                "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2.00 GiB. "
                "GPU 0 has a total capacity of 288.00 GiB of which 1.00 GiB is free. "
                "280.00 GiB is allocated by PyTorch, and 0.10 GiB is reserved by PyTorch but unallocated.\n")
            self._growing_monitor(mon)
            subprocess.run([sys.executable, str(DEBUG_TOOLS), "diagnose-oom", "--log", str(log),
                            "--monitor", str(mon), "--out", str(out)], check=True)
            data = json.loads(out.read_text())
            self.assertEqual(data["cause"], "gpu_leak")
            self.assertEqual(data["numbers"]["steps_before_oom"], 40)
            digest = json.loads(subprocess.run(
                [sys.executable, str(OOM_DIGEST), "--log", str(log), "--monitor", str(mon)],
                check=True, capture_output=True, text=True).stdout)
            self.assertEqual((digest["classification"], digest["confidence"]), ("gpu_leak", "medium"))

    def test_vram_growth_without_step_counter_is_low_confidence_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log, mon = Path(td) / "oom.log", Path(td) / "monitor.csv"
            log.write_text("torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2.00 GiB.\n")
            self._growing_monitor(mon)
            digest = json.loads(subprocess.run(
                [sys.executable, str(OOM_DIGEST), "--log", str(log), "--monitor", str(mon)],
                check=True, capture_output=True, text=True).stdout)
            self.assertEqual((digest["classification"], digest["confidence"]), ("gpu_leak", "low"))
            self.assertIsNone(digest["steps_before_oom"])

    def test_triage_without_log_says_symptom_only(self) -> None:
        r = subprocess.run([sys.executable, str(DEBUG_TOOLS), "triage", "--symptom", "CUDA out of memory at step 0",
                            "--kind", "oom"], check=True, capture_output=True, text=True)
        reasons = json.loads(r.stdout)["reasons"]
        self.assertIn("OOM evidence: symptom only (no log given)", reasons)
        self.assertFalse(any("0 log lines" in x for x in reasons))

    def test_sitecustomize_oom_snapshot_hook_dumps_on_oom(self) -> None:
        spec = importlib.util.spec_from_file_location("mad_probe_test", PROBE_FILE)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)

        recorded = {}
        dumped = {}

        fake_mem = types.SimpleNamespace(
            _record_memory_history=lambda max_entries=0: recorded.update(max_entries=max_entries),
            _dump_snapshot=lambda path: dumped.update(path=path),
        )
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True, memory=fake_mem),
        )

        orig_hook = sys.excepthook
        try:
            with tempfile.TemporaryDirectory() as td:
                target = str(Path(td) / "oom_snapshot.pickle")
                ok = mod._install_oom_snapshot(torch_mod=fake_torch, snap_path=target)
                self.assertTrue(ok)
                self.assertEqual(recorded["max_entries"], 100000)

                class OutOfMemoryError(RuntimeError):
                    pass

                # Replace orig_hook capture inside sys.excepthook by invoking with a benign print-free orig
                sys.excepthook(OutOfMemoryError, OutOfMemoryError("HIP out of memory"), None)
                self.assertEqual(dumped["path"], target)
        finally:
            sys.excepthook = orig_hook


if __name__ == "__main__":
    unittest.main()
