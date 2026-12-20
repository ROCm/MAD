"""GPU-free unit tests for mad-debug v2 hang_digest.py, log-tail scoping, and hang stack dumps."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COMMON = REPO / ".claude" / "skills" / "mad-common"
DEBUG_TOOLS = COMMON / "debug-tools.py"
HANG_DIGEST = COMMON / "hang_digest.py"
PROBE_DIR = COMMON / "debug-probe"


class TestHangDigestAndTailScoping(unittest.TestCase):
    def test_diagnose_hang_ignores_startup_rccl_lines_outside_tail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "train.log"
            mon = Path(td) / "monitor.csv"
            out = Path(td) / "hang.json"

            # Benign startup lines mentioning NCCL/RCCL timeout config > 200 lines before the deadlock
            startup = [
                "INFO: NCCL_TIMEOUT=1800, ProcessGroupNCCL timeout configured",
                "INFO: RCCL timeout watchdog initialized",
            ]
            body = [f"step {i}: loss 1.23" for i in range(250)]
            tail = [
                "Current thread 0x00007f01 (most recent call first):",
                '  File "train.py", line 88 in step_fn',
                "threading.Lock acquire(blocking=True) deadlock",
            ]
            log.write_text("\n".join(startup + body + tail) + "\n")
            mon.write_text("t,gpu,sclk_mhz,temp_c,power_w,util_pct,vram_pct,throttle,ecc_uncorrectable,iowait_pct,proc_rss_mb\n"
                           "1,0,1800,60,300,85,50,0,0,1.0,1000\n"
                           "2,0,1800,55,100,0,50,0,0,1.0,1000\n"
                           "3,0,1800,55,100,0,50,0,0,1.0,1000\n"
                           "4,0,1800,55,100,0,50,0,0,1.0,1000\n")

            res = subprocess.run(
                [sys.executable, str(DEBUG_TOOLS), "diagnose-hang",
                 "--log", str(log), "--monitor", str(mon), "--out", str(out)],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(out.read_text())
            self.assertEqual(data["cause"], "host_deadlock", res.stdout)
            self.assertEqual(data["numbers"]["collective_lines"], 0)
            self.assertGreaterEqual(data["numbers"]["lock_lines"], 1)
            self.assertEqual(data["numbers"]["tail_gpu_util_max_pct"], 0.0)

    def test_hang_digest_flight_recorder_and_stacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fr_dir = Path(td) / "fr"
            stacks_dir = Path(td) / "stacks"
            mon = Path(td) / "monitor.csv"
            out = Path(td) / "digest.json"
            fr_dir.mkdir()
            stacks_dir.mkdir()

            # Ranks 0,1,2 stalled in all_reduce seq 412; rank 3 stopped at broadcast seq 411
            for r in (0, 1, 2):
                (fr_dir / f"fr_trace_rank_{r}.json").write_text(json.dumps({
                    "rank": r,
                    "entries": [
                        {"collective_seq_id": 411, "profiling_name": "broadcast", "process_group": "dp", "state": "completed"},
                        {"collective_seq_id": 412, "profiling_name": "all_reduce", "process_group": "dp", "state": "started"},
                    ],
                }))
            (fr_dir / "fr_trace_rank_3.json").write_text(json.dumps({
                "rank": 3,
                "entries": [
                    {"collective_seq_id": 411, "profiling_name": "broadcast", "process_group": "dp", "state": "completed"},
                ],
            }))

            for r in (0, 1, 2):
                (stacks_dir / f"rank_{r}.txt").write_text(
                    'Current thread 0x1:\n'
                    '  File "/usr/local/lib/python3.12/site-packages/torch/distributed/c10d.py", line 99 in all_reduce\n'
                    '  File "/workspace/train.py", line 218 in forward_step\n'
                )
            (stacks_dir / "rank_3.txt").write_text(
                'Current thread 0x2:\n'
                '  File "/workspace/train.py", line 204 in maybe_eval\n'
            )
            mon.write_text("t,gpu,gpu_util\n1,0,0\n2,0,0\n3,0,0\n")

            subprocess.run(
                [sys.executable, str(HANG_DIGEST),
                 "--fr-dir", str(fr_dir), "--stacks", str(stacks_dir),
                 "--monitor", str(mon), "--out", str(out)],
                check=True,
            )
            d = json.loads(out.read_text())
            self.assertEqual(d["classification"], "collective_hang")
            self.assertEqual(d["confidence"], "high")
            self.assertEqual(d["flight_recorder"]["ranks_dumped"], 4)
            self.assertEqual(d["flight_recorder"]["missing_ranks"], [3])
            self.assertIn("all_reduce", d["flight_recorder"]["stalled_op"])
            frames = {g["top_app_frame"]: g["ranks"] for g in d["stacks"]["grouped_by_frame"]}
            self.assertEqual(frames["train.py:218 in forward_step"], [0, 1, 2])
            self.assertEqual(frames["train.py:204 in maybe_eval"], [3])

    def test_hang_digest_gpu_busy_hang(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mon = Path(td) / "monitor.csv"
            out = Path(td) / "digest.json"
            mon.write_text("t,gpu,gpu_util\n1,0,98\n2,0,99\n3,0,100\n4,0,99\n")
            subprocess.run(
                [sys.executable, str(HANG_DIGEST), "--monitor", str(mon), "--out", str(out)],
                check=True,
            )
            d = json.loads(out.read_text())
            self.assertEqual(d["classification"], "gpu_busy_hang")
            self.assertEqual(d["tail_gpu_util_max_pct"], 100.0)

    def test_sitecustomize_hang_stack_dump(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stack_dir = Path(td) / "stacks"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PROBE_DIR)
            env["MAD_DEBUG_HANG_DUMP_SEC"] = "0.2"
            env["MAD_DEBUG_HANG_STACK_DIR"] = str(stack_dir)
            env["RANK"] = "2"
            env.pop("MAD_DEBUG_PROBE", None)
            subprocess.run(
                [sys.executable, "-c", "import time; time.sleep(0.6)"],
                env=env, check=True,
            )
            # Periodic: one numbered dump per interval while the process lives; no empty file at start.
            files = sorted(stack_dir.glob("rank_2_pid_*_dump*.txt"))
            self.assertGreaterEqual(len(files), 2)
            for f in files:
                self.assertGreater(f.stat().st_size, 0, f.name)
            text = files[0].read_text()
            self.assertIn("Thread 0x", text)

    def test_hang_digest_busy_run_with_progress_is_not_a_hang(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "train.log"
            mon = Path(td) / "monitor.csv"
            out = Path(td) / "digest.json"
            # tqdm bar moving: the run was live when the kill came
            log.write_text("\n".join(
                f"10%|#| {step}/100000 [07:{step % 60:02d}<1:00, 24.2it/s]" for step in range(9700, 9720)) + "\n")
            mon.write_text("t,gpu,gpu_util\n" + "".join(f"{i},0,95\n" for i in range(1, 9)))
            subprocess.run(
                [sys.executable, str(HANG_DIGEST), "--log", str(log), "--monitor", str(mon), "--out", str(out)],
                check=True,
            )
            d = json.loads(out.read_text())
            self.assertEqual(d["classification"], "no_hang_progressing")
            self.assertTrue(d["tail_step_progress"])

    # Recorded on MI350X: pyt_huggingface_gpt2 finished in 46 s inside a 3-minute hang sample, so the GPU
    # sat idle at the end. That is a completed run, not a host deadlock.
    COMPLETED = Path(__file__).resolve().parent / "fixtures" / "hang_completed_run"

    def test_completed_run_with_idle_gpu_is_not_a_hang(self) -> None:
        log, mon = self.COMPLETED / "log", self.COMPLETED / "monitor.csv"
        r = subprocess.run([sys.executable, str(DEBUG_TOOLS), "diagnose-hang", "--log", str(log), "--monitor", str(mon)],
                           check=True, capture_output=True, text=True)
        data = json.loads(r.stdout)
        self.assertEqual(data["cause"], "unknown_hang")
        self.assertTrue(data["title"].startswith("No hang"))
        self.assertTrue(data["numbers"]["run_completed"])
        r = subprocess.run([sys.executable, str(HANG_DIGEST), "--log", str(log), "--monitor", str(mon)],
                           check=True, capture_output=True, text=True)
        digest = json.loads(r.stdout)
        self.assertEqual(digest["classification"], "no_hang_completed")
        self.assertTrue(digest["run_completed"])

    def test_idle_gpu_without_performance_line_is_still_host_deadlock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "log"
            text = (self.COMPLETED / "log").read_text()
            log.write_text("\n".join(l for l in text.splitlines() if not l.startswith("performance:")) + "\n")
            mon = self.COMPLETED / "monitor.csv"
            r = subprocess.run([sys.executable, str(DEBUG_TOOLS), "diagnose-hang", "--log", str(log), "--monitor", str(mon)],
                               check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(r.stdout)["cause"], "host_deadlock")
            r = subprocess.run([sys.executable, str(HANG_DIGEST), "--log", str(log), "--monitor", str(mon)],
                               check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(r.stdout)["classification"], "host_deadlock")

    def test_hang_digest_skips_probe_dump_thread_and_dedupes_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stacks_dir = Path(td) / "stacks"
            out = Path(td) / "digest.json"
            stacks_dir.mkdir()
            # The probe's own dump thread is printed first (it writes the file); the training thread follows.
            (stacks_dir / "rank_0_pid_7_dump001.txt").write_text(
                'Current thread 0x1 (most recent call first):\n'
                '  File "/mad_debug_probe/sitecustomize.py", line 209 in _dump_loop\n'
                '  File "/usr/lib/python3.12/threading.py", line 355 in wait\n'
                '\n'
                'Thread 0x2 (most recent call first):\n'
                '  File "/usr/lib/python3.12/threading.py", line 1010 in run\n'
                '  File "/workspace/train.py", line 99 in training_step\n'
            )
            (stacks_dir / "rank_0_pid_8_dump001.txt").write_text(
                'Current thread 0x3 (most recent call first):\n'
                '  File "/mad_debug_probe/sitecustomize.py", line 209 in _dump_loop\n'
                '\n'
                'Thread 0x4 (most recent call first):\n'
                '  File "/workspace/train.py", line 99 in training_step\n'
            )
            subprocess.run(
                [sys.executable, str(HANG_DIGEST), "--stacks", str(stacks_dir), "--out", str(out)],
                check=True,
            )
            groups = json.loads(out.read_text())["stacks"]["grouped_by_frame"]
            self.assertEqual(groups, [{"ranks": [0], "top_app_frame": "train.py:99 in training_step"}])

    def test_hang_digest_stacks_keep_latest_dump_per_process(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stacks_dir = Path(td) / "stacks"
            out = Path(td) / "digest.json"
            stacks_dir.mkdir()
            (stacks_dir / "rank_0_pid_7_dump001.txt").write_text(
                'Current thread 0x1:\n  File "/workspace/train.py", line 10 in early_step\n')
            (stacks_dir / "rank_0_pid_7_dump002.txt").write_text(
                'Current thread 0x1:\n  File "/workspace/train.py", line 99 in late_step\n')
            subprocess.run(
                [sys.executable, str(HANG_DIGEST), "--stacks", str(stacks_dir), "--out", str(out)],
                check=True,
            )
            groups = json.loads(out.read_text())["stacks"]["grouped_by_frame"]
            frames = [g["top_app_frame"] for g in groups]
            self.assertEqual(frames, ["train.py:99 in late_step"])


if __name__ == "__main__":
    unittest.main()
