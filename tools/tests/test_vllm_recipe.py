"""GPU-free tests for scripts/vllm/run_vllm.py command construction and recipe mode.

``run_serving`` is pinned to the exact commands it runs today, so the recipe
(``--recipe``), which shares the same planner, cannot drift from a real run.

    python3 -m unittest discover -s tools/tests -p 'test_vllm_recipe.py'
"""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

VLLM_DIR = Path(__file__).resolve().parents[2] / "scripts" / "vllm"
sys.path.insert(0, str(VLLM_DIR))

import run_vllm  # noqa: E402

REPO = "Qwen/Qwen3-8B"

SERVING_CONFIG = {
    "model": "Qwen3-8B",
    "tp": "1",
    "inp": "1024",
    "out": "512",
    "dtype": "float16",
    "max_concurrency": "4",
    "env": "VLLM_ROCM_USE_AITER=1",
    "extra_args": " --kv-cache-dtype fp8",
    "bench_args": {"--request-rate": 2},
}

RESULT_JSON = "Qwen3-8B_serving_1_1024_512_40_4.json"

SERVER_CMD = (
    "VLLM_ROCM_USE_AITER=1 vllm serve Qwen/Qwen3-8B --dtype float16 -tp 1 "
    "--no-enable-prefix-caching --trust-remote-code --disable-uvicorn-access-log "
    "  --kv-cache-dtype fp8"
)

BENCH_CMD = (
    "vllm bench serve --model Qwen/Qwen3-8B --percentile-metrics ttft,tpot,itl,e2el "
    "--dataset-name random --ignore-eos --temperature 0 --trust-remote-code "
    "--max-concurrency 4 --num-prompts 40 --random-input-len 1024 "
    "--random-output-len 512 --request-rate inf "
    f"--save-result --result-filename {RESULT_JSON} --request-rate 2"
)


RESULT_PAYLOAD = {
    "total_token_throughput": 1,
    "output_throughput": 2,
    "median_ttft_ms": 3,
    "median_tpot_ms": 4,
    "median_itl_ms": 5,
    "median_e2el_ms": 6,
}


class InTempDir(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(os.chdir, self._cwd)


class TestRunServingCommands(InTempDir):
    """What ``run_serving`` executes, pinned before the planner was extracted."""

    def _run_serving(self, config):
        Path(RESULT_JSON).write_text(json.dumps(RESULT_PAYLOAD))
        calls = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(("run", cmd))
            return subprocess.CompletedProcess(cmd, 0)

        def fake_popen(cmd, *args, **kwargs):
            calls.append(("popen", cmd))
            return MagicMock(pid=1)

        with patch.object(subprocess, "run", fake_run), patch.object(
            subprocess, "Popen", fake_popen
        ), patch.object(run_vllm, "_kill_server"):
            results = run_vllm.run_serving(REPO, dict(config))
        return calls, results

    def test_server_and_benchmark_commands(self):
        calls, _ = self._run_serving(SERVING_CONFIG)

        self.assertEqual(calls[0], ("popen", SERVER_CMD))
        self.assertEqual(calls[-1], ("run", BENCH_CMD))

    def test_result_rows_record_both_commands(self):
        _, results = self._run_serving(SERVING_CONFIG)

        self.assertEqual({r["cmd"] for r in results}, {f"{SERVER_CMD};{BENCH_CMD}"})
        self.assertEqual(results[0]["num_prompts"], "40")

    def test_num_prompts_from_the_config_is_kept(self):
        config = dict(SERVING_CONFIG, num_prompts="7")
        Path("Qwen3-8B_serving_1_1024_512_7_4.json").write_text(
            json.dumps(RESULT_PAYLOAD)
        )

        with patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess("", 0)
        ), patch.object(subprocess, "Popen", return_value=MagicMock(pid=1)), patch.object(
            run_vllm, "_kill_server"
        ):
            results = run_vllm.run_serving(REPO, config)

        self.assertIn("--num-prompts 7 ", results[0]["cmd"])


class TestPlanServing(unittest.TestCase):
    def test_plans_the_commands_run_serving_executes(self):
        plan = run_vllm.plan_serving(REPO, SERVING_CONFIG)

        self.assertEqual(plan["server_cmd"], SERVER_CMD)
        self.assertEqual(plan["bench_cmd"], BENCH_CMD)
        self.assertEqual(plan["output_json"], RESULT_JSON)
        self.assertEqual(plan["num_prompts"], "40")

    def test_does_not_change_the_config(self):
        config = dict(SERVING_CONFIG)

        run_vllm.plan_serving(REPO, config)

        self.assertEqual(config, SERVING_CONFIG)

    def test_warmup_command_is_what_a_real_run_executes(self):
        config = dict(SERVING_CONFIG, warmup=True)

        plan = run_vllm.plan_serving(REPO, config)

        self.assertEqual(config, dict(SERVING_CONFIG, warmup=True))
        argv = shlex.split(plan["warmup_cmd"])
        self.assertEqual(argv[:2], ["python3", "-c"])
        self.assertIn("range(4)", argv[2])
        seen = []

        def fake_run(cmd, *args, **kwargs):
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(subprocess, "run", fake_run):
            run_vllm._warmup(REPO, config)

        self.assertEqual(seen[0][0], sys.executable)
        self.assertEqual(seen[0][1:], argv[1:])


CONFIG_YAML = """\
- benchmark: serving
  hf_pipeline_tag: text-generation
  model: Qwen/Qwen3-8B
  tp: 1
  inp: 1024
  out: 512
  dtype: auto
  max_concurrency: 1 4
  arch_overrides:
    gfx942:
      dtype: float16
"""

PERF_YAML = """\
- model: Qwen/Qwen3-8B
  extra_args:
    --kv-cache-dtype: fp8
  env:
    VLLM_ROCM_USE_AITER: 1
"""


class RecipeMode(InTempDir):
    """Runs ``run_vllm.main()`` in a scratch directory with every subprocess barred."""

    def setUp(self):
        super().setUp()
        self.config_dir = Path("cfg")
        self.config_dir.mkdir()
        self.config = self.config_dir / "extended.yaml"
        self.config.write_text(CONFIG_YAML)
        (self.config_dir / "perf.yaml").write_text(PERF_YAML)
        env = patch.dict(
            os.environ, {"MAD_SYSTEM_GPU_ARCHITECTURE": "gfx942"}, clear=False
        )
        env.start()
        self.addCleanup(env.stop)

    def _main(self, *argv):
        with patch.object(sys, "argv", ["run_vllm.py", *argv]):
            run_vllm.main()

    def _recipe(self, *extra, config=None, model="Qwen/Qwen3-8B"):
        def forbidden(*args, **kwargs):
            raise AssertionError(f"recipe mode must not run {args[:1]}")

        with patch.object(subprocess, "run", forbidden), patch.object(
            subprocess, "Popen", forbidden
        ):
            self._main(
                "--config",
                str(config or self.config),
                "--model",
                model,
                "--recipe",
                "recipe.json",
                *extra,
            )
        return json.loads(Path("recipe.json").read_text())

    def test_one_entry_per_expanded_config_with_the_real_commands(self):
        recipes = self._recipe("--benchmark", "serving")

        self.assertEqual([r["max_concurrency"] for r in recipes], ["1", "4"])
        first = recipes[0]
        self.assertTrue(first["supported"])
        self.assertEqual(first["model"], "Qwen/Qwen3-8B")
        self.assertEqual(first["benchmark"], "serving")
        self.assertEqual(first["dtype"], "float16")  # arch_overrides for gfx942
        self.assertEqual(first["env"], {"VLLM_ROCM_USE_AITER": 1})  # from perf.yaml
        self.assertTrue(first["server_cmd"].startswith("VLLM_ROCM_USE_AITER=1 vllm serve"))
        self.assertIn("--kv-cache-dtype fp8", first["server_cmd"])
        self.assertIn("--dtype float16", first["server_cmd"])
        self.assertIn("--num-prompts 10 ", first["bench_cmd"] + " ")
        self.assertEqual(
            first["result_filename"], "Qwen3-8B_serving_1_1024_512_10_1.json"
        )
        self.assertIn(f"--result-filename {first['result_filename']}", first["bench_cmd"])

    def test_leaves_no_trace(self):
        self._recipe()

        self.assertEqual(
            sorted(p.name for p in self.config_dir.iterdir()),
            ["extended.yaml", "perf.yaml"],  # no perf_config.yaml written
        )
        self.assertEqual(list(Path(".").glob("perf_*.csv")), [])

    def test_dcp_is_applied_like_a_real_run(self):
        recipes = self._recipe("--dcp", "1")

        self.assertIn("--decode-context-parallel-size 1", recipes[0]["server_cmd"])

    def test_benchmarks_a_recipe_cannot_cover_are_marked(self):
        config = self.config_dir / "acc.yaml"
        config.write_text(CONFIG_YAML.replace("benchmark: serving", "benchmark: accuracy"))

        (entry, *_) = self._recipe(config=config)

        self.assertFalse(entry["supported"])
        self.assertEqual(entry["benchmark"], "accuracy")
        self.assertIn("serving", entry["reason"])
        self.assertNotIn("server_cmd", entry)

    def test_warmup_is_in_the_recipe_only_when_the_run_warms_up(self):
        self.assertNotIn("warmup_cmd", self._recipe()[0])

        argv = shlex.split(self._recipe("--warmup")[0]["warmup_cmd"])

        self.assertEqual(argv[:2], ["python3", "-c"])
        self.assertIn("range(1)", argv[2])  # the first expanded config's concurrency

    def test_profile_cannot_be_combined_with_recipe(self):
        with self.assertRaises(SystemExit) as raised:
            self._recipe("--profile")

        self.assertEqual(raised.exception.code, 2)

    def test_recipe_matches_what_a_real_run_executes(self):
        extra = "    --load-format: dummy\n"
        self.config.write_text(CONFIG_YAML + "  extra_args:\n" + extra)
        recipes = self._recipe()

        executed = []

        def fake_run(cmd, *args, **kwargs):
            executed.append(cmd)
            if isinstance(cmd, str) and cmd.startswith("vllm bench serve"):
                name = cmd.split("--result-filename ")[1].split()[0]
                Path(name).write_text(json.dumps(RESULT_PAYLOAD))
            return subprocess.CompletedProcess(cmd, 0)

        def fake_popen(cmd, *args, **kwargs):
            executed.append(cmd)
            return MagicMock(pid=1)

        with patch.object(subprocess, "run", fake_run), patch.object(
            subprocess, "Popen", fake_popen
        ), patch.object(run_vllm, "_kill_server"):
            self._main(
                "--config", str(self.config), "--model", "Qwen/Qwen3-8B",
                "--benchmark", "serving",
            )

        wanted = []
        for recipe in recipes:
            wanted += [recipe["server_cmd"], recipe["bench_cmd"]]
        real = [
            c for c in executed
            if c.startswith(("vllm serve", "VLLM_", "vllm bench serve"))
        ]
        self.assertEqual(real, wanted)


if __name__ == "__main__":
    unittest.main()
