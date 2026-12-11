#!/usr/bin/env python3
"""The SGLang accuracy runner must wait on, and evaluate against, the port its server was told to listen on.

A recipe may set `--port` in `extra_args` (the vLLM recipes for DeepSeek and others use 8100). The runner used to wait
on http://localhost:8000 regardless, so such a server was never found and the run failed after the 90 minute wait.
"""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.modules.setdefault("psutil", mock.MagicMock())   # imported by the runner for process handling; unused here

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accuracy_runner_sglang as runner  # noqa: E402


class ServerPortTest(unittest.TestCase):
    def test_a_dict_with_port_gives_that_port(self):
        self.assertEqual(runner.server_port({"--port": 8100, "--tp": 8}), 8100)
        self.assertEqual(runner.server_port({"--port": "8100"}), 8100)

    def test_an_already_converted_string_is_read_too(self):
        self.assertEqual(runner.server_port("--foo 1 --port 8100 --bar"), 8100)
        self.assertEqual(runner.server_port("--port=8100"), 8100)

    def test_no_port_gives_the_default(self):
        for args in (None, {}, "", {"--tp": 8}, "--foo 1"):
            self.assertEqual(runner.server_port(args), 8000)
        self.assertEqual(runner.server_port({}, default=30000), 30000)

    def test_the_last_port_wins_like_the_command_line_does(self):
        self.assertEqual(runner.server_port("--port 8000 --port 8100"), 8100)

    def test_an_unusable_value_falls_back_to_the_default(self):
        for args in ({"--port": True}, {"--port": "abc"}, {"--port": 0}, {"--port": 70000}, "--port abc", "--port"):
            self.assertEqual(runner.server_port(args), 8000)

    def test_a_flag_that_only_contains_port_is_not_the_port(self):
        self.assertEqual(runner.server_port("--report-port 9999 --max-port 7777"), 8000)
        self.assertEqual(runner.server_port({"--rpc-port": 9999}), 8000)


class EvaluationUsesThePortTest(unittest.TestCase):
    CONFIG = {"model": "org/m", "tp": 8, "dtype": "auto"}

    def _run(self, port=None, eval_config=None):
        config = dict(self.CONFIG)
        args = (port,) if port is not None else ()
        with mock.patch.object(runner.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "lm_eval")):
            try:
                runner.run_lm_eval("org/m", config, eval_config or {"framework": "lm_eval"}, *args)
            except subprocess.CalledProcessError:
                pass   # this runner lets a failed lm_eval raise; the command was recorded in config["cmd"] before it ran
        return config["cmd"]

    def test_base_url_defaults_to_the_servers_port(self):
        self.assertIn("base_url=http://localhost:8100/v1/completions", self._run(8100))

    def test_base_url_defaults_to_8000_without_a_port(self):
        self.assertIn("base_url=http://localhost:8000/v1/completions", self._run())

    def test_an_explicit_base_url_in_the_evaluation_still_wins(self):
        cmd = self._run(8100, {"framework": "lm_eval", "base_url": "http://other:1234/v1/completions"})
        self.assertIn("base_url=http://other:1234/v1/completions", cmd)


class ServerWaitUsesThePortTest(unittest.TestCase):
    def _run_accuracy(self, extra_args):
        config = {"model": "org/m", "tp": 8, "dtype": "auto", "extra_args": extra_args,
                  "evaluations": [{"framework": "lm_eval"}]}
        waited, seen = [], {}

        def fake_wait(server, url, **kwargs):
            waited.append(url)
            return True

        def fake_lm_eval(model, cfg, eval_config, *rest):
            seen["rest"] = rest
            return [{"performance": 1}]

        with mock.patch.object(runner.subprocess, "Popen", return_value=mock.Mock(pid=4242)), \
                mock.patch.object(runner, "run_lm_eval", side_effect=fake_lm_eval):
            runner.run_accuracy_sglang("org/m", config, fake_wait, lambda server: None)
        return waited, seen, config

    def test_a_recipe_port_replaces_the_fixed_one_and_is_waited_on_and_evaluated(self):
        waited, seen, config = self._run_accuracy({"--port": 30000})
        self.assertEqual(waited, ["http://localhost:30000/v1/models"])
        self.assertEqual(seen["rest"], (30000,))
        self.assertEqual(config["cmd"].count("--port"), 1)       # not the fixed 8000 and the recipe's: one flag
        self.assertIn("--port 30000", config["cmd"])
        self.assertNotIn("--port 8000", config["cmd"])

    def test_without_a_port_in_the_recipe_the_server_keeps_8000(self):
        waited, seen, config = self._run_accuracy({"--tp": 8})
        self.assertEqual(waited, ["http://localhost:8000/v1/models"])
        self.assertEqual(seen["rest"], (8000,))
        self.assertEqual(config["cmd"].count("--port"), 1)
        self.assertIn("--port 8000", config["cmd"])


if __name__ == "__main__":
    unittest.main()
