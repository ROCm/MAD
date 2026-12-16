"""render_dockerfile.py reads reference Dockerfiles from the checkout it is run in."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RENDERER = (
    ROOT / ".claude" / "skills" / "mad-generate-dockerfile" / "scripts" / "render_dockerfile.py"
)


def load_renderer():
    spec = importlib.util.spec_from_file_location("render_dockerfile", RENDERER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReferenceBaseImageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.renderer = load_renderer()
        self.cwd = os.getcwd()
        self.addCleanup(os.chdir, self.cwd)

    def test_reads_the_base_image_from_the_checkout_it_is_run_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / "docker"
            docker.mkdir()
            (docker / "pyt_vllm.ubuntu.amd.Dockerfile").write_text(
                "# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}\n"
                "ARG BASE_DOCKER=rocm/example:from-the-run-directory\n"
                "FROM $BASE_DOCKER\n"
            )
            os.chdir(tmp)
            self.assertEqual(
                self.renderer.reference_base_image("vllm"),
                "rocm/example:from-the-run-directory",
            )

    def test_falls_back_to_the_checkout_the_script_sits_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            self.assertEqual(self.renderer.repo_root(), str(ROOT))
            self.assertTrue(self.renderer.reference_base_image("vllm"))

    def test_an_unknown_framework_has_no_default_base_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            self.assertIsNone(self.renderer.reference_base_image("no-such-framework"))


if __name__ == "__main__":
    unittest.main()
