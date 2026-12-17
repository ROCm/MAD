"""GPU-free tests for the mad-debug session helpers.

Covers the in-process probe (with a fake torch), gpu-monitor.sh (with a fake
amd-smi) and nd-session.sh (with a fake claude). Run from the repo root:

    python3 -m unittest discover -s tools/tests -p 'test_debug_session.py' -v
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MADCOMMON = REPO / ".claude" / "skills" / "mad-common"
FIXTURES = REPO / "tools" / "tests" / "fixtures" / "debug"


def load_probe():
    spec = importlib.util.spec_from_file_location("probe_under_test", MADCOMMON / "debug-probe" / "sitecustomize.py")
    mod = importlib.util.module_from_spec(spec)
    assert "MAD_DEBUG_PROBE" not in os.environ
    spec.loader.exec_module(mod)  # no env var -> probe not installed
    return mod


def fake_torch(loader_iter_cls):
    """A torch stand-in with just the attributes the probe touches."""
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    hooks = []
    optim = types.ModuleType("torch.optim")
    optim.optimizer = types.SimpleNamespace(register_optimizer_step_post_hook=hooks.append)
    torch.optim = optim
    utils = types.ModuleType("torch.utils")
    data = types.ModuleType("torch.utils.data")
    dataloader = types.ModuleType("torch.utils.data.dataloader")
    dataloader._BaseDataLoaderIter = loader_iter_cls
    data.dataloader = dataloader
    utils.data = data
    torch.utils = utils
    sys.modules["torch.utils"] = utils
    sys.modules["torch.utils.data"] = data
    sys.modules["torch.utils.data.dataloader"] = dataloader
    torch.hooks = hooks
    return torch


class LoaderIter:
    def __next__(self):
        time.sleep(0.02)
        return 1


class Shaped:
    def __init__(self, *shape):
        self.shape = shape


class ShapedLoaderIter:
    def __next__(self):
        time.sleep(0.001)
        return {"input_ids": Shaped(4, 256), "labels": Shaped(4, 256)}


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.probe = load_probe()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.saved_env = {k: os.environ.get(k) for k in ("MAD_DEBUG_TOKENS_PER_STEP", "RANK")}
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        for k, v in self.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_writes_one_row_per_step_with_tokens_and_waits(self):
        torch = fake_torch(LoaderIter)
        out = self.tmp / "probe.jsonl"
        self.probe.install(torch, str(out))
        os.environ["MAD_DEBUG_TOKENS_PER_STEP"] = "4096"
        os.environ["RANK"] = "3"
        hook = torch.hooks[0]
        it = LoaderIter()
        for _ in range(3):
            it.__next__()
            hook(None, (), {})
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([r["step"] for r in rows], [1, 2, 3])
        self.assertEqual(rows[0]["tokens"], 4096)
        self.assertEqual(rows[0]["rank"], 3)
        self.assertGreater(rows[0]["dataloader_wait_s"], 0.0)
        self.assertEqual(rows[1]["recompiles"], 0)
        self.assertNotIn("alloc_mb", rows[0])  # no CUDA in the fake

    def test_tokens_come_from_the_batch_when_the_env_var_is_unset(self):
        torch = fake_torch(ShapedLoaderIter)
        out = self.tmp / "probe.jsonl"
        self.probe.install(torch, str(out))
        os.environ.pop("MAD_DEBUG_TOKENS_PER_STEP", None)
        it = ShapedLoaderIter()
        it.__next__()
        torch.hooks[0](None, (), {})
        self.assertEqual(json.loads(out.read_text())["tokens"], 4 * 256)

    def test_the_env_var_wins_over_the_batch(self):
        torch = fake_torch(ShapedLoaderIter)
        out = self.tmp / "probe.jsonl"
        self.probe.install(torch, str(out))
        os.environ["MAD_DEBUG_TOKENS_PER_STEP"] = "100"
        ShapedLoaderIter().__next__()
        torch.hooks[0](None, (), {})
        self.assertEqual(json.loads(out.read_text())["tokens"], 100)

    def test_tokens_are_null_when_unset(self):
        torch = fake_torch(LoaderIter)
        out = self.tmp / "probe.jsonl"
        self.probe.install(torch, str(out))
        os.environ.pop("MAD_DEBUG_TOKENS_PER_STEP", None)
        torch.hooks[0](None, (), {})
        self.assertIsNone(json.loads(out.read_text())["tokens"])

    def test_a_write_error_disables_the_probe_without_stopping_training(self):
        torch = fake_torch(LoaderIter)
        bad = self.tmp / "missing-dir" / "probe.jsonl"  # parent does not exist
        state = self.probe.install(torch, str(bad))
        torch.hooks[0](None, (), {})   # must not raise
        self.assertTrue(state.disabled)
        torch.hooks[0](None, (), {})   # and stays quiet afterwards

    def test_gc_pauses_are_accumulated(self):
        torch = fake_torch(LoaderIter)
        out = self.tmp / "probe.jsonl"
        state = self.probe.install(torch, str(out))
        state.gc_callback("start", {})
        time.sleep(0.01)
        state.gc_callback("stop", {})
        torch.hooks[0](None, (), {})
        self.assertGreater(json.loads(out.read_text())["gc_pause_s"], 0.0)


def fake_bin(dir_: Path, name: str, body: str) -> None:
    p = dir_ / name
    p.write_text("#!/bin/bash\n" + body)
    p.chmod(0o755)


class GpuMonitorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        fake_bin(bin_dir, "amd-smi", f"cat {FIXTURES / 'amd_smi_metric.json'}\n")
        self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
                        MAD_DEBUG_DIR=str(self.tmp / "runs"))
        self.addCleanup(self._stop_all)

    def _run(self, *args):
        return subprocess.run(["bash", str(MADCOMMON / "gpu-monitor.sh"), *args],
                              env=self.env, capture_output=True, text=True, timeout=60)

    def _stop_all(self):
        self._run("stop", "t1")

    def test_start_samples_then_stop_ends_the_sampler(self):
        r = self._run("start", "t1", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        deadline = time.time() + 15
        csv = self.tmp / "runs" / "t1" / "monitor.csv"
        while time.time() < deadline and not (csv.exists() and len(csv.read_text().splitlines()) >= 2):
            time.sleep(0.3)
        self.assertTrue(csv.exists())
        header = csv.read_text().splitlines()[0].split(",")
        self.assertEqual(header[:3], ["t", "gpu", "sclk_mhz"])
        self.assertIn("GPU_MONITOR_STATUS=running", self._run("status", "t1").stdout)
        r = self._run("stop", "t1")
        self.assertIn("GPU_MONITOR_STATUS=stopped", r.stdout)

    def test_bad_interval_and_run_id_are_refused(self):
        self.assertNotEqual(self._run("start", "t2", "0").returncode, 0)
        self.assertNotEqual(self._run("start", "../evil", "5").returncode, 0)


class NdSessionTest(unittest.TestCase):
    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.repo, True)
        (self.repo / "models.json").write_text("[]")
        (self.repo / "run.sh").write_text("#!/bin/bash\necho hi\n")
        bin_dir = self.repo / "bin"
        bin_dir.mkdir()
        # The fake claude writes the artifact that a finished investigation leaves behind.
        fake_bin(bin_dir, "claude",
                 "mkdir -p tools/numeric-doctor/artifacts/fake-run\n"
                 "echo '{\"verdict\":\"fixed\"}' > tools/numeric-doctor/artifacts/fake-run/result.json\n"
                 "echo '{\"result\":\"ok\"}'\n")
        self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
                        MAD_DEBUG_DIR=str(self.repo / ".mad-debug"),
                        MAD_GPU_LOCK=str(self.repo / "gpu.lock"))
        self.check = self.repo / "check_run.sh"
        self.check.write_text("#!/bin/bash\necho \"check $1\"\necho \"$FAKE_CHECK\"\n")
        self.env["ND_CHECK_RUN"] = str(self.check)
        self.env["FAKE_CHECK"] = "CHECK_RUN=NO_CARD"

    def _run(self, *args, timeout=120):
        return subprocess.run(["bash", str(MADCOMMON / "nd-session.sh"), *args],
                              cwd=self.repo, env=self.env, capture_output=True, text=True, timeout=timeout)

    def test_session_runs_and_reports_succeeded_with_artifact(self):
        r = self._run("start", "nd1", "run.sh", "NaN loss", "5", "600")
        self.assertEqual(r.returncode, 0, r.stderr)
        w = self._run("wait", "nd1", "120")
        self.assertIn("ND_SESSION_STATUS=succeeded", w.stdout, w.stdout + w.stderr)
        self.assertIn("artifact=", w.stdout)
        self.assertIn("fake-run", w.stdout)
        self.assertIn("check=CHECK_RUN=NO_CARD", w.stdout)
        cmd = (self.repo / ".mad-debug" / "nd1" / "cmd").read_text()
        self.assertIn("--max-budget-usd 5", cmd)
        self.assertIn("Skill", cmd)

    def test_a_failing_check_means_failed_even_with_a_result(self):
        self.env["FAKE_CHECK"] = "CHECK_RUN=FAIL"
        self._run("start", "nd4", "run.sh", "NaN loss", "5", "600")
        w = self._run("wait", "nd4", "120")
        self.assertIn("ND_SESSION_STATUS=failed", w.stdout)

    def test_session_without_result_json_is_failed(self):
        fake = self.repo / "bin" / "claude"
        fake.write_text("#!/bin/bash\necho done\n")
        r = self._run("start", "nd2", "run.sh", "NaN loss", "5", "600")
        self.assertEqual(r.returncode, 0, r.stderr)
        w = self._run("wait", "nd2", "120")
        self.assertIn("ND_SESSION_STATUS=failed", w.stdout)
        self.assertIn("returned before the investigation finished", w.stdout)

    def test_bad_budget_is_refused(self):
        r = self._run("start", "nd3", "run.sh", "NaN loss", "lots", "600")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("budget-usd must be a number", r.stderr)


if __name__ == "__main__":
    unittest.main()
