"""Offline checks for scripts/common/rocm/rocm_sglang.py, .github/scripts/framework_release.py and
docker/sglang.ubuntu.amd.Dockerfile: the SGLang equivalent of test_rocm.py. The base picks the image;
what the build installs are the release's components, overlaid by the named image, overlaid by build
arguments; the Dockerfile, the cards and the releases agree; and the Dockerfile spells out its commands,
reads every value rocm_sglang.py writes, and names no model. No docker, no network.

Each test reads a copy of compat/ in a temporary directory, whose SGLang entries are replaced by the
fixed ones below (compat_with_sglang), so a new SGLang release in compat/ changes no test.

  python3 -m unittest discover -s scripts/common/rocm/tests
"""
import contextlib
import copy
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import rocm as rocm_module  # noqa: E402
import rocm_sglang  # noqa: E402

sys.path.insert(0, os.path.join(rocm_module.MAD, ".github", "scripts"))
import framework_release  # noqa: E402

ROCM_RELEASE = "10.0"
MI35X_IMAGE = "sglang-0.5.22-mi35x"
MI30X_IMAGE = "sglang-0.5.22-mi30x"
MI35X_BASE = "lmsysorg/sglang:v0.5.22-rocm10-mi35x@sha256:1438dd8b9000adaefb5828edb1cc5713992815d4296f4ad1a1e98dee4e9c7e5f"
MI30X_BASE = "lmsysorg/sglang:v0.5.22-rocm10-mi30x@sha256:5658cd0d8de0c68de10d2e349296f55ceff98053182fa87b2a7e942e5e7f3c2a"
NEWER_BASE = "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:d7a39c6a632637e2a058ee96125deda3bc2972596bb2639cc0d101f68f3b366e"
SGLANG_COMPONENTS = {"typer": "min-0.17.0@pypi", "pytorch-fid": "latest@pypi", "pillow": "latest@pypi"}
SGLANG_VALUES = {"TYPER_BUILD": "min-0.17.0@pypi", "TYPER_REQUIREMENT": "typer>=0.17.0", "PYTORCH_FID_BUILD": "latest@pypi",
                 "PYTORCH_FID_REQUIREMENT": "pytorch-fid", "PILLOW_BUILD": "latest@pypi", "PILLOW_REQUIREMENT": "pillow"}
SGLANG_CARD = {"name": "pyt_sglang_card", "dockerfile": "../../docker/sglang", "dockercontext": ".", "docker_build_arg": {}}

# What compat/rocm-10.0.yaml gets under `frameworks:` to record SGLang: what the build adds to every
# SGLang image, and one image per GPU family of SGLang 0.5.22.

SGLANG_RELEASE_TEXT = f"""  sglang:
    components: {{typer: min-0.17.0@pypi, pytorch-fid: latest@pypi, pillow: latest@pypi}}
    images:
      {MI35X_IMAGE}:
        base: {MI35X_BASE}
        python: "3.12"
        gpus: [gfx950]
      {MI30X_IMAGE}:
        base: {MI30X_BASE}
        python: "3.12"
        gpus: [gfx942]
"""

# What compat/rocm.yaml gets to record the builds those components name.

SGLANG_COMPONENTS_TEXT = """
components:
  typer:
    min-0.17.0@pypi:
      requirement: typer>=0.17.0
  pytorch-fid:
    latest@pypi:
      requirement: pytorch-fid
  pillow:
    latest@pypi:
      requirement: pillow
"""


def compat_with_sglang(root):
    """Overview: makes, under `root`, the part of a MAD checkout that rocm_sglang.py reads, with SGLang
    recorded in compat/: the release files of compat/ with SGLANG_RELEASE_TEXT as the SGLang of release
    10.0 and SGLANG_COMPONENTS_TEXT in rocm.yaml, the SGLang Dockerfile, and one card that builds it.

    Input parameters:
        root: an empty temporary directory, str

    Output parameters:
        matrix_path: the rocm.yaml of the copy (root/compat/rocm.yaml), str
    """
    shutil.copytree(os.path.join(rocm_module.MAD, "compat"), os.path.join(root, "compat"))
    os.makedirs(os.path.join(root, "docker"))
    shutil.copy(os.path.join(rocm_module.MAD, rocm_sglang.DOCKERFILE), os.path.join(root, "docker"))
    os.makedirs(os.path.join(root, "scripts", "sglang"))
    pathlib.Path(root, "scripts", "sglang", "models.json").write_text(json.dumps([SGLANG_CARD]))

    # SGLang's block is the last one of each file, so what compat/ records for it is cut off first.

    release_path = pathlib.Path(root, "compat", f"rocm-{ROCM_RELEASE}.yaml")
    release_path.write_text(release_path.read_text().split("  sglang:\n")[0] + SGLANG_RELEASE_TEXT)
    matrix_path = pathlib.Path(root, "compat", "rocm.yaml")
    matrix_path.write_text(matrix_path.read_text().split("\ncomponents:\n")[0] + SGLANG_COMPONENTS_TEXT)
    return str(matrix_path)


class CompatWithSGLang(unittest.TestCase):
    """A test case whose compat/ records SGLang: `root` is the temporary MAD checkout, `matrix_path` its
    compat/rocm.yaml and `matrix` what load_matrix reads from it."""

    def setUp(self):
        """Overview: gives each test its own copy of compat/ with SGLang recorded, and SGLang's entry in
        each table of rocm.py, both removed after the test.

        Input parameters:
            self: the test case, CompatWithSGLang

        Output parameters:
            none: sets self.root, self.matrix_path and self.matrix
        """
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for table, sglang_entry in rocm_sglang.TABLES:
            table_with_sglang = mock.patch.dict(table, sglang_entry)
            table_with_sglang.start()
            self.addCleanup(table_with_sglang.stop)
        self.matrix_path = compat_with_sglang(self.root)
        self.matrix = rocm_module.load_matrix(self.matrix_path)


class Selection(CompatWithSGLang):
    def test_the_base_picks_the_stack(self):
        """Overview: an SGLang image is its own stack: the base alone, by digest or by tag, selects its
        image under its ROCm release, and the build adds typer, pytorch-fid and pillow.

        Input parameters:
            self: the test case, Selection

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        for base, image_name in ((MI35X_BASE, MI35X_IMAGE), (MI35X_BASE.split("@")[0], MI35X_IMAGE), (MI30X_BASE, MI30X_IMAGE)):
            self.assertEqual(rocm_module.release_for(self.matrix, "sglang", base=base), ROCM_RELEASE, base)
            selection = rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "", base=base)
            self.assertEqual((selection["image"], selection["base"], selection["overridden"]), (image_name, base, []), base)
            self.assertEqual(dict(rocm_module.variables(selection)), SGLANG_VALUES, base)
        self.assertEqual(rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "", image=MI30X_IMAGE)["base"], MI30X_BASE)   # IMAGE alone: its own base
        self.assertIsNone(rocm_module.release_for(self.matrix, "sglang", base="vllm/vllm-openai-rocm:v0.34.0"))     # a vLLM image is no SGLang image
        images = self.matrix["releases"][ROCM_RELEASE]["frameworks"]["sglang"]["images"]
        self.assertEqual(rocm_module.supports([images[MI35X_IMAGE]]), ("3.12", ["gfx950"], None))                     # what it says, no wheel read
        self.assertEqual(rocm_module.supports([images[MI30X_IMAGE]]), ("3.12", ["gfx942"], None))

    def test_verified_only_for_a_gpu_it_is_built_for(self):
        """Overview: no SGLang image is verified until `verified` has its entry; then a build of that
        image is verified for a GPU of its `gpus` only, and with no build argument.

        Input parameters:
            self: the test case, Selection

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        self.assertIsNone(rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "gfx950", base=MI35X_BASE)["verified"])
        self.matrix["verified"].append({"rocm": ROCM_RELEASE, "framework": "sglang", "image": MI35X_IMAGE, "evidence": "a run"})
        for gpu_name, is_verified in (("gfx950", True), ("", True), ("gfx942", False)):
            selection = rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, gpu_name, base=MI35X_BASE)
            self.assertEqual(selection["verified"] is not None, is_verified, gpu_name)
        self.assertEqual(rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "gfx950", base=MI35X_BASE)["expect"], {"python": "3.12"})
        self.assertIsNone(rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "gfx942", base=MI30X_BASE)["verified"])    # the entry is another image's
        self.assertIsNone(rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "gfx950", base=MI35X_BASE, overrides={"TYPER": "typer==0.17.4"})["verified"])

    def test_it_builds_only_on_its_own_base(self):
        """Overview: an SGLang image records no wheels, so IMAGE on a plain OS or on another SGLang
        image is refused, and a plain OS without IMAGE needs the stack named.

        Input parameters:
            self: the test case, Selection

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        for other_base in ("ubuntu:22.04", MI30X_BASE):
            with self.assertRaisesRegex(rocm_module.RocmError, "builds only on its own base: pass BASE_DOCKER=" + re.escape(MI35X_BASE) + "$"):
                rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "gfx950", image=MI35X_IMAGE, base=other_base)
        with self.assertRaisesRegex(rocm_module.RocmError, "holds no sglang.*" + re.escape(f"IMAGE=<{MI35X_IMAGE}|{MI30X_IMAGE}>")):
            rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "gfx950", base="ubuntu:22.04")

    def test_a_base_no_image_names_builds_as_it_ships(self):
        """Overview: an SGLang image that compat/ does not record (a newer release, a build for one
        model) builds as it ships, not verified, and typer, pytorch-fid and pillow still install.

        Input parameters:
            self: the test case, Selection

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        newer_tag = NEWER_BASE.split("@")[0]
        selection = rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "gfx950", base=newer_tag, base_has_framework=True)
        self.assertEqual((selection["base"], selection["image"], selection["verified"]), (newer_tag, None, None))
        self.assertEqual(dict(rocm_module.variables(selection)), SGLANG_VALUES)
        self.assertIn("as it ships", rocm_module.status(selection))
        self.assertTrue(rocm_module.status(selection).startswith("NOT VERIFIED"))
        self.assertEqual(rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "", base=MI30X_BASE, base_has_framework=True)["image"], MI30X_IMAGE)   # a recorded base still picks its image

    def test_build_arguments_override(self):
        """Overview: TYPER, PYTORCH_FID and PILLOW each replace one component with a pip requirement, a
        wheel URL or `none`; an empty build argument is no override.

        Input parameters:
            self: the test case, Selection

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        wheel_url = "https://example.com/pytorch_fid-0.3.0-py3-none-any.whl"
        selection = rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "", base=MI35X_BASE, overrides={"TYPER": "typer==0.17.4", "PYTORCH_FID": wheel_url, "PILLOW": "none"})
        selection_values = dict(rocm_module.variables(selection))
        self.assertEqual((selection_values["TYPER_REQUIREMENT"], selection_values["PYTORCH_FID_URL"], selection_values["PILLOW_BUILD"]), ("typer==0.17.4", wheel_url, "none"))
        self.assertEqual((selection_values["TYPER_PACKAGE"], selection_values["TYPER_VERSION"]), ("typer", "0.17.4"))
        self.assertNotIn("PILLOW_REQUIREMENT", selection_values)
        self.assertEqual(len(selection["overridden"]), 3)
        self.assertTrue(rocm_module.status(selection).startswith("NOT VERIFIED"))
        selection = rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "", base=MI35X_BASE, overrides={"TYPER": ""})
        self.assertEqual((dict(rocm_module.variables(selection)), selection["overridden"]), (SGLANG_VALUES, []))

    def test_refusals(self):
        """Overview: a release or an image compat/ does not record, a build argument of another
        Dockerfile, a build from source, and a component that names no build are each refused.

        Input parameters:
            self: the test case, Selection

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        refused_cases = (
            (dict(rocm="9.9"), "ROCm release '9.9' is not in compat/rocm.yaml"),
            (dict(image="sglang-0.1"), "image 'sglang-0.1' is not one of release 10.0's sglang images"),
            (dict(base=MI35X_BASE, overrides={"VLLM": "vllm==0.34.0"}), "VLLM: not a build argument of the sglang Dockerfile"),
            (dict(base=MI35X_BASE, overrides={"TYPER": "git+https://x/typer.git@abc"}), "a source build; the Dockerfile's step installs requirement or url"),
        )
        for select_arguments, reason in refused_cases:
            select_arguments = dict(select_arguments)
            rocm_release = select_arguments.pop("rocm", ROCM_RELEASE)
            with self.subTest(reason=reason), self.assertRaisesRegex(rocm_module.RocmError, re.escape(reason)):
                rocm_module.select(self.matrix, "sglang", rocm_release, "", **select_arguments)
        self.matrix["releases"][ROCM_RELEASE]["frameworks"]["sglang"]["components"]["typer"] = "0.0.0@nowhere"
        with self.assertRaisesRegex(rocm_module.RocmError, "typer 0.0.0@nowhere is not a build in compat/rocm.yaml components"):
            rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "", base=MI35X_BASE)


class TheValues(CompatWithSGLang):
    def test_plain_shell_variables_the_step_reads(self):
        """Overview: the files `rocm_sglang.py resolve` writes give the component step its three
        requirements as shell variables, pin nothing unless a build argument does, and say NOT VERIFIED.

        Input parameters:
            self: the test case, TheValues

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        output_directory = os.path.join(self.root, "out")
        selection = rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "gfx950", base=MI35X_BASE)
        rocm_module.write(selection, output_directory)
        environment_text = rocm_module.env_text(selection)
        environment_file = os.path.join(output_directory, "rocm.env")
        self.assertEqual(pathlib.Path(environment_file).read_text(), environment_text)
        shell_result = subprocess.run(f'. {environment_file}; echo "$TYPER_REQUIREMENT|$PYTORCH_FID_REQUIREMENT|$PILLOW_REQUIREMENT"', shell=True, capture_output=True, text=True, check=True)
        self.assertEqual(shell_result.stdout.strip(), "typer>=0.17.0|pytorch-fid|pillow")
        self.assertIn(f"# sglang on ROCm 10.0 for gfx950, IMAGE={MI35X_IMAGE}\n# base {MI35X_BASE}\n# NOT VERIFIED", environment_text)
        self.assertEqual(pathlib.Path(output_directory, "pip-constraints.txt").read_text(), "")                 # the base's constraints stay
        self.assertEqual(sorted(os.listdir(output_directory)), ["checks.sh", "pip-constraints.txt", "rocm.env", "verified.json", "wheels.html"])
        self.assertEqual(subprocess.run(f"bash -n {os.path.join(output_directory, 'checks.sh')}", shell=True).returncode, 0)
        self.assertTrue(rocm_module.verify(output_directory).startswith("NOT VERIFIED"))

        # A build argument that pins one version constrains every later install to it.

        rocm_module.write(rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "", base=MI35X_BASE, overrides={"TYPER": "typer==0.17.4"}), output_directory)
        self.assertEqual(pathlib.Path(output_directory, "pip-constraints.txt").read_text(), "typer==0.17.4\n")

    def test_verified_at_the_end_by_what_the_image_holds(self):
        """Overview: a verified selection says so only once the end of the build finds the image's
        Python in the image; another Python makes it NOT VERIFIED.

        Input parameters:
            self: the test case, TheValues

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        output_directory = os.path.join(self.root, "out")
        self.matrix["verified"].append({"rocm": ROCM_RELEASE, "framework": "sglang", "image": MI35X_IMAGE, "evidence": "a run"})
        selection = rocm_module.select(self.matrix, "sglang", ROCM_RELEASE, "", base=MI35X_BASE.split("@")[0])               # by tag
        rocm_module.write(selection, output_directory)
        self.assertTrue(rocm_module.status(selection).startswith("VERIFIED if the image holds its stack"))
        with mock.patch.object(rocm_module, "contents", return_value={"python": "3.12", "torch": "2.13.0"}):
            self.assertEqual(rocm_module.verify(output_directory), "VERIFIED: a run")
        self.assertIn("# VERIFIED: a run", pathlib.Path(output_directory, "rocm.env").read_text())
        with mock.patch.object(rocm_module, "contents", return_value={"python": "3.10"}):                           # the tag now holds another Python
            self.assertEqual(rocm_module.verify(output_directory), "NOT VERIFIED: the image differs from the verified one: python 3.10 (its stack: 3.12)")
        self.assertIn("# NOT VERIFIED", pathlib.Path(output_directory, "rocm.env").read_text())


class ANewRelease(CompatWithSGLang):
    def test_added_as_an_image_that_is_not_verified(self):
        """Overview: add_image writes the base, the Python and the GPUs of a new image into the file of
        its release, and no wheels; the new image builds, not verified; the others stay as they were.

        Input parameters:
            self: the test case, ANewRelease

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        release_path = rocm_module.add_image(self.matrix_path, ROCM_RELEASE, "sglang-1.0.0-mi35x", NEWER_BASE, "3.12", [], "sglang", ["gfx950"])
        self.assertEqual(os.path.basename(release_path), "rocm-10.0.yaml")
        matrix = rocm_module.load_matrix(self.matrix_path)
        framework_release = matrix["releases"][ROCM_RELEASE]["frameworks"]["sglang"]
        self.assertEqual(framework_release["images"]["sglang-1.0.0-mi35x"], {"base": NEWER_BASE, "python": "3.12", "gpus": ["gfx950"]})
        self.assertEqual(list(framework_release["images"]), [MI35X_IMAGE, MI30X_IMAGE, "sglang-1.0.0-mi35x"])
        self.assertEqual(framework_release["components"], SGLANG_COMPONENTS)
        del framework_release["images"]["sglang-1.0.0-mi35x"]
        self.assertEqual(matrix["releases"], self.matrix["releases"])                                              # every other image, of every framework, unchanged
        matrix = rocm_module.load_matrix(self.matrix_path)
        self.assertEqual(rocm_module.check(matrix, self.root, "sglang"), [])
        selection = rocm_module.select(matrix, "sglang", ROCM_RELEASE, "gfx950", base=NEWER_BASE)
        self.assertEqual((selection["image"], selection["verified"], dict(rocm_module.variables(selection))), ("sglang-1.0.0-mi35x", None, SGLANG_VALUES))
        for gpu_names, reason in (([], "is not a list of GPUs"), (["mi35x"], "is not a list of GPUs")):
            with self.assertRaisesRegex(rocm_module.RocmError, reason):
                rocm_module.add_image(self.matrix_path, ROCM_RELEASE, "sglang-1.0.0-mi30x", NEWER_BASE.replace("mi35x", "mi30x"), "3.12", [], "sglang", gpu_names)
        with self.assertRaisesRegex(rocm_module.RocmError, "release 10.0 already has sglang image sglang-1.0.0-mi35x"):
            rocm_module.add_image(self.matrix_path, ROCM_RELEASE, "sglang-1.0.0-mi35x", NEWER_BASE, "3.12", [], "sglang", ["gfx950"])

    def test_the_command_line_runs_rocm_py_for_sglang(self):
        """Overview: `rocm_sglang.py add-image` runs the command of rocm.py with sglang as the framework:
        it records the image by its GPUs, and asks for them when they are left out.

        Input parameters:
            self: the test case, ANewRelease

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        command = f"{sys.executable} {rocm_sglang.__file__} add-image --matrix {self.matrix_path} --rocm 10.0 --name sglang-1.0.0-mi35x --base {NEWER_BASE} --python 3.12"
        self.assertIn("--gpus", subprocess.run(command, shell=True, capture_output=True, text=True).stderr.splitlines()[-1])
        subprocess.run(f"{command} --gpus gfx950", shell=True, capture_output=True, check=True)
        images = rocm_module.load_matrix(self.matrix_path)["releases"][ROCM_RELEASE]["frameworks"]["sglang"]["images"]
        self.assertEqual(images["sglang-1.0.0-mi35x"], {"base": NEWER_BASE, "python": "3.12", "gpus": ["gfx950"]})

    def test_a_release_on_a_new_rocm_goes_into_its_own_file(self):
        """Overview: an image built on a ROCm release that has no file yet gets that file, listed in
        compat/rocm.yaml, with the components of the latest SGLang release carried over; a release
        file that has no SGLang is left to a person.

        Input parameters:
            self: the test case, ANewRelease

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        newer_base = "lmsysorg/sglang:v1.1.0-rocm10-mi35x@sha256:0"
        release_path = rocm_module.add_image(self.matrix_path, "10.2", "sglang-1.1.0-mi35x", newer_base, "3.13", [], "sglang", ["gfx950"])
        self.assertEqual(os.path.basename(release_path), "rocm-10.2.yaml")                                         # its own file, listed in rocm.yaml
        self.assertIn('"10.2": rocm-10.2.yaml', pathlib.Path(self.matrix_path).read_text())
        rocm_module.add_image(self.matrix_path, "10.2", "sglang-1.1.0-mi30x", newer_base.replace("mi35x", "mi30x"), "3.13", [], "sglang", ["gfx942"])
        matrix = rocm_module.load_matrix(self.matrix_path)
        self.assertEqual(set(matrix["releases"]) - set(self.matrix["releases"]), {"10.2"})
        for rocm_release, release in self.matrix["releases"].items():                                              # the others unchanged
            self.assertEqual(matrix["releases"][rocm_release], release)
        self.assertEqual(matrix["releases"]["10.2"], {"bases": [], "frameworks": {"sglang": {"components": SGLANG_COMPONENTS, "images": {
            "sglang-1.1.0-mi35x": {"base": newer_base, "python": "3.13", "gpus": ["gfx950"]},
            "sglang-1.1.0-mi30x": {"base": newer_base.replace("mi35x", "mi30x"), "python": "3.13", "gpus": ["gfx942"]}}}}})
        self.assertEqual(rocm_module.check(matrix, self.root, "sglang"), [])
        self.assertEqual(rocm_module.release_for(matrix, "sglang", base=newer_base), "10.2")
        self.assertEqual(rocm_module.release_for(matrix, "sglang", base=MI35X_BASE), "10.0")
        self.assertEqual(dict(rocm_module.variables(rocm_module.select(matrix, "sglang", "10.2", "", base=newer_base))), SGLANG_VALUES)
        rocm_module.add_image(self.matrix_path, "10.1", "sglang-1.2.0-mi35x", "lmsysorg/sglang:v1.2.0-rocm10-mi35x@sha256:0", "3.13", [], "sglang", ["gfx950"])
        frameworks = rocm_module.load_matrix(self.matrix_path)["releases"]["10.1"]["frameworks"]                    # a release that had no SGLang
        self.assertEqual(frameworks["vllm"], self.matrix["releases"]["10.1"]["frameworks"]["vllm"])
        self.assertEqual((frameworks["sglang"]["components"], list(frameworks["sglang"]["images"])), (SGLANG_COMPONENTS, ["sglang-1.2.0-mi35x"]))

    def test_its_wheels_are_recorded_and_not_installed(self):
        """Overview: add_image records the files and the commits of an SGLang stack; the build installs
        none of them, the end of the build compares the installed versions, and a package whose version
        is its commit is not compared.

        Input parameters:
            self: the test case, ANewRelease

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        commit = "e7d2453f25e5aaeea72a3a40b284ba453e026624"
        wheels = [{"package": "rocm-sdk-core", "version": "10.0.0", "ties": [], "url": "https://x/rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl"},
                  {"package": "amd-aiter", "version": "0.1.30", "ties": ["rocm-sdk-core"], "url": f"git+https://github.com/ROCm/aiter.git@{commit}"},
                  {"package": "mooncake", "version": commit, "ties": [], "url": f"git+https://github.com/kvcache-ai/Mooncake.git@{commit}"}]
        rocm_module.add_image(self.matrix_path, ROCM_RELEASE, "sglang-1.0.0-mi35x", NEWER_BASE, "3.12", wheels, "sglang", ["gfx950"])
        matrix = rocm_module.load_matrix(self.matrix_path)
        self.assertEqual(matrix["releases"][ROCM_RELEASE]["frameworks"]["sglang"]["images"]["sglang-1.0.0-mi35x"]["wheels"], wheels)
        self.assertEqual(rocm_module.check(matrix, self.root, "sglang"), [])
        self.assertEqual(dict(rocm_module.variables(rocm_module.select(matrix, "sglang", ROCM_RELEASE, "gfx950", base=NEWER_BASE))), SGLANG_VALUES)
        self.assertEqual(rocm_module.stack(matrix, "sglang", ROCM_RELEASE, "sglang-1.0.0-mi35x"), {"rocm-sdk": "10.0.0", "amd-aiter": "0.1.30", "python": "3.12"})
        short_commit = [dict(wheels[1], url="git+https://github.com/ROCm/aiter.git@e7d2453")]
        self.assertIn("is not git+https://<repo>@<full commit>", rocm_module.image_ties(ROCM_RELEASE, {"python": "3.12", "gpus": ["gfx950"], "wheels": short_commit}, "sglang")[0])

    def test_its_stack_read_from_the_image_gives_its_entry(self):
        """Overview: `rocm_sglang.py stack` in an image: the stack of an SGLang image is its Python, on
        its own base only; an image that holds it gives its `verified` entry.

        Input parameters:
            self: the test case, ANewRelease

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        import yaml
        self.assertEqual(rocm_module.stack_check(self.matrix, "sglang", MI35X_IMAGE, held={"python": "3.12"}), ("10.0", []))
        self.assertEqual(rocm_module.stack_check(self.matrix, "sglang", MI35X_IMAGE, base=MI35X_BASE.split("@")[0], held={"python": "3.12"})[1], [])
        self.assertEqual(rocm_module.stack_check(self.matrix, "sglang", MI35X_IMAGE, base="ubuntu:22.04", held={"python": "3.12"})[1],
                         ["built on ubuntu:22.04, which release 10.0 does not list (bases: none)"])
        self.assertEqual(rocm_module.stack_check(self.matrix, "sglang", MI30X_IMAGE, held={"python": "3.10"})[1], ["python 3.10 (its stack: 3.12)"])
        with self.assertRaisesRegex(rocm_module.RocmError, "no release in compat/rocm.yaml has sglang image sglang-9"):
            rocm_module.stack_check(self.matrix, "sglang", "sglang-9")
        verified_entry = yaml.safe_load(rocm_module.verified_entry(ROCM_RELEASE, "sglang", MI35X_IMAGE, "a run"))[0]
        self.assertEqual(verified_entry, {"rocm": "10.0", "framework": "sglang", "image": MI35X_IMAGE, "evidence": "a run"})
        self.matrix["verified"].append(verified_entry)
        self.assertEqual(rocm_module.check(self.matrix, self.root, "sglang"), [])


class TheWorkflowReadsTheRegistry(CompatWithSGLang):
    """The update workflow's entries: each image's digest from Docker Hub, and its ROCm release, its
    Python and its GPUs from its image config (.github/scripts/framework_release.py), without pulling it."""

    def test_the_image_config_says_its_rocm_its_python_and_its_gpus(self):
        """Overview: describe_image reads the ROCm release from GPU_ARCH, the GPUs from GPU_ARCH_LIST
        and the Python from the environment (else from the build's PYTHON_VERSION); an image config
        that does not say them stops the script.

        Input parameters:
            self: the test case, TheWorkflowReadsTheRegistry

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        environment = ["PATH=/opt/venv/bin:/usr/bin", "ROCM_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel", "GPU_ARCH=gfx950-rocm1000", "GPU_ARCH_LIST=gfx950"]
        with mock.patch.object(framework_release, "image_config", return_value={"config": {"Env": environment}}):
            self.assertEqual(framework_release.describe_image("sglang", "v0.5.22-rocm10-mi35x"), ("10.0", "3.12", ["gfx950"]))
        build_history = [{"created_by": "ARG PYTHON_VERSION=3.10"}, {"created_by": "RUN pip install sglang"}]
        with mock.patch.object(framework_release, "image_config", return_value={"config": {"Env": ["GPU_ARCH=gfx950-rocm720", "GPU_ARCH_LIST=gfx942;gfx950"]}, "history": build_history}):
            self.assertEqual(framework_release.describe_image("sglang", "muse-spark-open"), ("7.2", "3.10", ["gfx942", "gfx950"]))
        with mock.patch.object(framework_release, "image_config", return_value={"config": {"Env": environment[:2]}}), self.assertRaisesRegex(SystemExit, "it needs a person"):
            framework_release.describe_image("sglang", "v0.5.22-rocm10-mi35x")

    def test_the_images_compat_does_not_record_are_listed(self):
        """Overview: the script prints the latest version, whether compat/ records its images, and the
        names of those it does not, and writes one line per such image with what add-image needs; a
        version whose images compat/ records writes nothing.

        Input parameters:
            self: the test case, TheWorkflowReadsTheRegistry

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        output_directory = os.path.join(self.root, "release")
        image_tags = "v0.5.22-rocm10-mi35x v0.5.22-rocm10-mi30x v1.0.0-rocm10-mi35x v1.0.0-rocm10-mi30x v1.1.0rc1-rocm10-mi35x".split()
        tags_page = json.dumps({"results": [{"name": image_tag, "digest": "sha256:0"} for image_tag in image_tags], "next": None})
        command_line = f"framework_release.py --framework sglang --matrix {self.matrix_path} --out {output_directory}".split()
        with mock.patch.object(framework_release, "get", return_value=tags_page), \
                mock.patch.object(framework_release, "describe_image", return_value=("10.0", "3.12", ["gfx950"])), \
                mock.patch.object(framework_release, "discover_stack", return_value=[]):
            printed = io.StringIO()
            with mock.patch.object(sys, "argv", command_line), contextlib.redirect_stdout(printed):
                self.assertEqual(framework_release.main(), 0)
            images_path = os.path.join(output_directory, "IMAGES")
            self.assertEqual(printed.getvalue().splitlines(), ["tag=v1.0.0", "recorded=false", "names=sglang-1.0.0-mi35x, sglang-1.0.0-mi30x", f"images={images_path}"])
            self.assertEqual(pathlib.Path(images_path).read_text().splitlines(),
                             ["sglang-1.0.0-mi35x lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:0 10.0 3.12 gfx950 " + os.path.join(output_directory, "sglang-1.0.0-mi35x.yaml"),
                              "sglang-1.0.0-mi30x lmsysorg/sglang:v1.0.0-rocm10-mi30x@sha256:0 10.0 3.12 gfx950 " + os.path.join(output_directory, "sglang-1.0.0-mi30x.yaml")])
            printed = io.StringIO()
            with mock.patch.object(sys, "argv", command_line + "--tag v0.5.22".split()), contextlib.redirect_stdout(printed):
                self.assertEqual(framework_release.main(), 0)
            self.assertEqual(printed.getvalue().splitlines(), ["tag=v0.5.22", "recorded=true"])
            with mock.patch.object(sys, "argv", command_line + "--tag v9.9.9".split()), contextlib.redirect_stdout(printed), self.assertRaisesRegex(SystemExit, "on Docker Hub"):
                framework_release.main()


class TheCheck(CompatWithSGLang):
    def card_problems(self, **card_fields):
        """Overview: runs the check on the temporary MAD checkout whose only SGLang card is SGLANG_CARD
        with some of its fields replaced.

        Input parameters:
            self: the test case, TheCheck
            card_fields: the fields of the card to replace (dockercontext, docker_build_arg, ...), dict

        Output parameters:
            problems: what `check` reports, list of str
        """
        pathlib.Path(self.root, "scripts", "sglang", "models.json").write_text(json.dumps([dict(SGLANG_CARD, **card_fields)]))
        return rocm_module.check(self.matrix, self.root, "sglang")

    def test_compat_with_sglang_agrees(self):
        """Overview: the Dockerfile, the card and compat/ with SGLang recorded agree; the images and the
        `verified` entries of another framework (vLLM, global_univ2) are not this check's.

        Input parameters:
            self: the test case, TheCheck

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        self.assertEqual(rocm_module.check(self.matrix, self.root, "sglang"), [])
        self.assertIn("vllm", self.matrix["releases"][ROCM_RELEASE]["frameworks"])

    def test_what_an_image_must_say(self):
        """Overview: the check reports an image whose `gpus` is no list of GPUs, that records another stack's wheel,
        whose base is not pinned by digest or is another image's, and a component that names no build.

        Input parameters:
            self: the test case, TheCheck

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        vllm_wheel = {"package": "vllm", "version": "0.34.0", "ties": [], "url": "https://x/vllm-0.34.0-py3-none-any.whl"}
        image_cases = (({"gpus": "gfx950"}, "gpus 'gfx950' is not a list of GPUs"), ({"gpus": None}, "gpus None is not a list of GPUs"),
                       ({"wheels": [vllm_wheel]}, "vllm: no step of the sglang Dockerfile installs it"),
                       ({"base": "lmsysorg/sglang:latest"}, "base lmsysorg/sglang:latest is not pinned by digest"),
                       ({"base": MI30X_BASE}, f"share the base {MI30X_BASE.split('@')[0]}"))
        for image_fields, reason in image_cases:
            matrix = copy.deepcopy(self.matrix)
            matrix["releases"][ROCM_RELEASE]["frameworks"]["sglang"]["images"][MI35X_IMAGE].update(image_fields)
            with self.subTest(reason=reason):
                self.assertTrue(any(reason in problem for problem in rocm_module.check(matrix, self.root, "sglang")))
        matrix = copy.deepcopy(self.matrix)
        matrix["releases"][ROCM_RELEASE]["frameworks"]["sglang"]["components"]["typer"] = "0.0.0@nowhere"
        self.assertTrue(any("typer 0.0.0@nowhere is not a build" in problem for problem in rocm_module.check(matrix, self.root, "sglang")))

    def test_one_entry_per_image(self):
        """Overview: a `verified` entry is the image and the evidence; a second entry for an image, a
        field of the image's, and an image its release does not record are each reported.

        Input parameters:
            self: the test case, TheCheck

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        verified_entry = {"rocm": ROCM_RELEASE, "framework": "sglang", "image": MI35X_IMAGE, "evidence": "a run"}
        entry_cases = (([verified_entry], []), ([verified_entry, dict(verified_entry, evidence="another run")], ["two entries; one, with every run in its evidence"]),
                       ([dict(verified_entry, gfx=["gfx950"])], ["an entry has exactly evidence, framework, image, rocm"]),
                       ([dict(verified_entry, image="sglang-9")], ["image 'sglang-9' is not one of release 10.0's sglang images"]),
                       ([dict(verified_entry, rocm="10.1")], ["release 10.1 has no sglang defaults"]))
        for entries, reasons in entry_cases:
            matrix = copy.deepcopy(self.matrix)
            matrix["verified"] += entries
            problems = rocm_module.check(matrix, self.root, "sglang")
            self.assertEqual(len(problems), len(reasons), problems)
            self.assertTrue(all(reason in problem for reason, problem in zip(reasons, problems)), problems)

    def test_a_card_gives_the_context_and_a_base_that_selects_a_stack(self):
        """Overview: a card that builds the SGLang Dockerfile needs "dockercontext": "."; its base may
        be another recorded image or an SGLang image compat/ does not record, and IMAGE must be the
        image of its base.

        Input parameters:
            self: the test case, TheCheck

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        self.assertEqual(self.card_problems(), [])
        self.assertTrue(any("dockercontext" in problem for problem in self.card_problems(dockercontext="")))
        self.assertEqual(self.card_problems(docker_build_arg={"BASE_DOCKER": MI30X_BASE}), [])
        self.assertEqual(self.card_problems(docker_build_arg={"BASE_DOCKER": MI30X_BASE, "IMAGE": MI30X_IMAGE}), [])
        self.assertEqual(self.card_problems(docker_build_arg={"BASE_DOCKER": NEWER_BASE}), [])                    # as it ships
        problems = self.card_problems(docker_build_arg={"IMAGE": MI30X_IMAGE})                                    # on the default (mi35x) base
        self.assertTrue(any("scripts/sglang/models.json: pyt_sglang_card (gfx942): IMAGE=" in problem and "builds only on its own base" in problem for problem in problems), problems)
        self.assertEqual(self.card_problems(dockerfile="../../docker/pyt_sglang", dockercontext=""), [])           # another Dockerfile's card

    def test_the_dockerfile_default_base_is_an_image_of_compat(self):
        """Overview: the default BASE_DOCKER of the Dockerfile is the base of a recorded image, by the
        same digest, and the Dockerfile declares a build argument for each component.

        Input parameters:
            self: the test case, TheCheck

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        dockerfile_path = pathlib.Path(self.root, rocm_sglang.DOCKERFILE)
        dockerfile_text = dockerfile_path.read_text()
        edit_cases = (("BASE_DOCKER=lmsysorg/sglang:v0.5.22-rocm10-mi35x@", "BASE_DOCKER=lmsysorg/sglang:v0.5.21-rocm10-mi35x@", "no release in compat/rocm.yaml has its default base"),
                      ("mi35x@sha256:1", "mi35x@sha256:2", "has no image with that base"),
                      ("ARG TYPER= PYTORCH_FID= PILLOW=", "ARG TYPER= PILLOW=", "no build argument PYTORCH_FID (for pytorch-fid)"))
        for old_text, new_text, reason in edit_cases:
            self.assertIn(old_text, dockerfile_text)
            dockerfile_path.write_text(dockerfile_text.replace(old_text, new_text, 1))
            with self.subTest(reason=reason):
                self.assertTrue(any(reason in problem for problem in rocm_module.check(self.matrix, self.root, "sglang")))


class TheDockerfile(unittest.TestCase):
    def setUp(self):
        """Overview: reads the commands of docker/sglang.ubuntu.amd.Dockerfile: its lines that are
        neither empty nor comments.

        Input parameters:
            self: the test case, TheDockerfile

        Output parameters:
            none: sets self.code
        """
        dockerfile_lines = pathlib.Path(rocm_module.MAD, rocm_sglang.DOCKERFILE).read_text().splitlines(True)
        self.code = "".join(line for line in dockerfile_lines if line.strip() and not line.lstrip().startswith("#"))

    def test_it_names_no_model_and_pins_no_component(self):
        """Overview: the Dockerfile names no model and no fork, and installs no component by a
        requirement of its own: every requirement comes from compat/.

        Input parameters:
            self: the test case, TheDockerfile

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        for word in ("muse", "kimi", "glm", "deepseek", "github.com/rocm", "typer>=", "pip install pytorch-fid", "pip install pillow"):
            self.assertNotIn(word, self.code.lower(), word)

    def test_every_step_is_valid_bash(self):
        """Overview: the shell of each RUN, its continuation lines joined, parses as bash.

        Input parameters:
            self: the test case, TheDockerfile

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        run_scripts, current_script = [], None
        for line in self.code.splitlines():
            if current_script is None and line.startswith("RUN "):
                current_script = line[4:]
            elif current_script is not None:
                current_script += "\n" + line
            if current_script is not None and not line.rstrip().endswith("\\"):
                run_scripts.append(current_script)
                current_script = None
        self.assertEqual(len(run_scripts), 4)
        for run_script in run_scripts:
            syntax_result = subprocess.run("bash -n", shell=True, input=run_script, capture_output=True, text=True)
            self.assertEqual(syntax_result.returncode, 0, (syntax_result.stderr, run_script[:200]))

    def test_each_value_rocm_sglang_py_writes_is_read_by_the_step(self):
        """Overview: each build argument reaches rocm_sglang.py, the loop of the step passes over the
        components in the order of COMPONENTS, and a pass reads, in bash, the variable of each kind of
        build the component may be (<PREFIX>_URL, <PREFIX>_REQUIREMENT), named from its prefix.

        Input parameters:
            self: the test case, TheDockerfile

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        variable_suffixes = {"url": "URL", "requirement": "REQUIREMENT"}
        self.assertIn('SHELL ["/bin/bash", "-eo", "pipefail", "-c"]', self.code)
        loop_prefixes = re.search(r"for component_prefix in ([A-Z_ ]+); do", self.code).group(1).split()
        self.assertEqual(loop_prefixes, [prefix for prefix, _ in rocm_sglang.COMPONENTS.values()])
        for component, (prefix, build_kinds) in rocm_sglang.COMPONENTS.items():
            self.assertIn(f'--set {prefix}="${prefix}"', self.code, prefix)
            for build_kind in build_kinds:
                variable_name = f"component_{build_kind}_variable"
                self.assertIn(f'{variable_name}="${{component_prefix}}_{variable_suffixes[build_kind]}"', self.code, (component, build_kind))
                self.assertIn(f'pip install --no-cache-dir "${{!{variable_name}}}"', self.code, (component, build_kind))

    def test_the_image_is_set_up_as_the_cards_expect(self):
        """Overview: the Dockerfile builds on BASE_DOCKER as root in /workspace, reads every release
        file of compat/ through rocm_sglang.py, and declares no pip constraint of its own, so the ENV
        PIP_CONSTRAINT of an SGLang image (which pins its torch) stays in force.

        Input parameters:
            self: the test case, TheDockerfile

        Output parameters:
            none: a failed assertion raises AssertionError
        """
        for expected_text in ("USER root", "FROM ${BASE_DOCKER}", "WORKDIR $WORKSPACE_DIR", "COPY compat/rocm.yaml compat/rocm-*.yaml /opt/mad/compat/",
                              "COPY scripts/common/rocm/rocm.py scripts/common/rocm/rocm_sglang.py /opt/mad/", "/opt/mad/rocm_sglang.py resolve", "/opt/mad/rocm_sglang.py verify"):
            self.assertIn(expected_text, self.code)
        self.assertNotRegex(self.code, r"(?m)^(ENV|ARG) .*PIP_")
        self.assertIn('export PIP_CONSTRAINT="${PIP_CONSTRAINT:+$PIP_CONSTRAINT }/opt/mad/pip-constraints.txt"', self.code)


if __name__ == "__main__":
    unittest.main()
