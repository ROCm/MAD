"""Offline checks for scripts/common/rocm/rocm.py and the framework Dockerfiles: the values a build
installs are the release's defaults, overlaid by the named image, overlaid by build arguments; every
Dockerfile, card, recipe and release agree; and the Dockerfiles spell out their commands, read every
value rocm.py writes, and name no model. No docker, no network.

  python3 -m unittest discover -s scripts/common/rocm/tests
"""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import rocm as R  # noqa: E402

M = R.load_matrix(R.MATRIX)
REL = "10.0"
V33 = "vllm/vllm-openai-rocm:v0.33.0@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba"
V34 = "vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1"
WHEELS = ["amd-aiter", "amdsmi", "flash-attn", "flydsl", "mooncake", "rocm-sdk", "tilelang", "torch", "torch-c-dlpack-ext", "torchaudio", "torchvision", "triton", "vllm"]


def url_of(image, package):
    """The url of a package among an image's wheels."""
    return next(w["url"] for w in image["wheels"] if w["package"] == package)


def builds(sel):
    return {c: label for c, (label, entry) in sel["components"].items() if entry is not None}


def values(sel):
    return dict(R.variables(sel))


def read(path):
    with open(path) as f:
        return f.read()


class TempDir(unittest.TestCase):
    def tmp(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        return d


class Selection(unittest.TestCase):
    def test_the_base_picks_the_stack(self):
        """A vLLM release image is its own stack: the base alone selects it, by digest or by tag."""
        for base, image in ((V33, "vllm-0.33"), (V34, "vllm-0.34"), (V34.split("@")[0], "vllm-0.34")):
            sel = R.select(M, "vllm", REL, "", base=base)
            self.assertEqual(sel["image"], image, base)
            self.assertEqual(sorted(builds(sel)), WHEELS)                        # each step skips what the base has
            self.assertEqual(sel["verified"]["image"], image)                    # confirmed at the end of the build
            self.assertIn("checked at the end", R.status(sel))

    def test_each_wheel_is_its_exact_files(self):
        """No index: each step installs its packages' recorded urls, the version read from its own
        package's file name, a device wheel for each GPU the image's files support."""
        for image, aiter, vllm in (("vllm-0.33", "0.1.26", "0.33.0"), ("vllm-0.34", "0.1.28.post1", "0.34.0")):
            img = M["releases"][REL]["frameworks"]["vllm"]["images"][image]
            v = values(R.select(M, "vllm", REL, "", image=image))
            self.assertEqual((v["AITER_VERSION"], v["VLLM_VERSION"]), (aiter, vllm + "+rocm100"))
            self.assertEqual(v["VLLM_FILES"], url_of(img, "vllm"))
            sdk = v["ROCM_SDK_FILES"].split()
            self.assertEqual(sdk[0], url_of(img, "rocm"))
            self.assertEqual(len([u for u in sdk if "rocm_sdk_device_" in u]), 9)
            torch = v["TORCH_FILES"].split()                                     # gfx1100 needs its family's too
            self.assertTrue(any("amd_torch_device_gfx1100-" in u for u in torch) and any("amd_torch_device_gfx110x-" in u for u in torch))
            self.assertEqual(sum(len(v[k].split()) for k in v if k.endswith("_FILES")), len(img["wheels"]))
            self.assertFalse([k for k in v if k.endswith(("_INDEX", "_REQUIREMENT"))])


    def test_the_wheels_on_a_plain_os(self):
        """On a base of its release (ubuntu:22.04), for a GPU it supports: its wheels install, verified."""
        sel = R.select(M, "vllm", REL, "gfx942", image="vllm-0.34", base="ubuntu:22.04")
        self.assertEqual(sorted(builds(sel)), WHEELS)
        self.assertEqual(sel["verified"]["image"], "vllm-0.34")
        self.assertNotIn("amd-mori", sel["expect"])                              # in the release image only
        self.assertEqual((sel["expect"]["python"], sel["expect"]["flydsl"]), ("3.12", "0.4.2"))
        for gfx in ("gfx950", "gfx90a"):                                         # supported GPUs
            self.assertIsNotNone(R.select(M, "vllm", REL, gfx, image="vllm-0.34", base="ubuntu:22.04")["verified"])
        self.assertIsNone(R.select(M, "vllm", REL, "gfx1250", image="vllm-0.34", base="ubuntu:22.04")["verified"])
        self.assertIsNone(R.select(M, "vllm", REL, "gfx942", image="vllm-0.34", base="ubuntu:24.04")["verified"])

    def test_another_stacks_image_is_refused(self):
        """IMAGE=vllm-0.34 on the default (0.33) base would install 0.34's wheels into 0.33's image."""
        with self.assertRaisesRegex(R.RocmError, "another stack's image.*BASE_DOCKER=" + V34.replace("+", "\\+")):
            R.select(M, "vllm", REL, "", image="vllm-0.34", base=V33)

    def test_a_plain_base_needs_the_stack_named(self):
        with self.assertRaisesRegex(R.RocmError, "IMAGE=<vllm-0.33|vllm-0.34>"):
            R.select(M, "vllm", REL, "gfx942", base="ubuntu:22.04")

    def test_a_base_no_image_names_builds_as_it_ships(self):
        """A vLLM image rocm.yaml does not record (a nightly, an older release) keeps what it holds."""
        nightly = "vllm/vllm-openai-rocm:v0.29.0"
        sel = R.select(M, "vllm", REL, "", base=nightly, base_has_framework=True)
        self.assertEqual(builds(sel), {})                                       # nothing installs
        self.assertEqual((sel["base"], sel["image"], sel["verified"]), (nightly, None, None))
        self.assertIn("as it ships", R.status(sel))
        self.assertTrue(R.status(sel).startswith("NOT VERIFIED"))
        sel = R.select(M, "vllm", REL, "", base=nightly, base_has_framework=True,
                       overrides={"AITER": "amd-aiter==0.1.29"})                # a build argument still applies
        self.assertEqual(values(sel)["AITER_VERSION"], "0.1.29")
        self.assertEqual(set(builds(sel)), {"amd-aiter"})
        # A recorded image's base still picks its stack, and a base without vLLM still needs IMAGE.
        self.assertEqual(R.select(M, "vllm", REL, "", base=V34, base_has_framework=True)["image"], "vllm-0.34")
        with self.assertRaisesRegex(R.RocmError, "holds no vllm.*IMAGE=<"):
            R.select(M, "vllm", REL, "gfx942", base="ubuntu:22.04", base_has_framework=False)

    def test_flydsl_moves_with_aiter(self):
        """Each image pins the FlyDSL its AITER is built for; another AITER names the FlyDSL it needs."""
        self.assertEqual(values(R.select(M, "vllm", REL, "", base=V33))["FLYDSL_VERSION"], "0.4.0")
        self.assertEqual(values(R.select(M, "vllm", REL, "", base=V34))["FLYDSL_VERSION"], "0.4.2")
        sel = R.select(M, "vllm", REL, "gfx942", base=V34, overrides={"AITER": "git+https://github.com/ROCm/aiter.git@1a2b3c4d",
                                                                "FLYDSL": "flydsl==0.5.5"})
        v = values(sel)
        self.assertEqual((v["AITER_COMMIT"], v["FLYDSL_VERSION"]), ("1a2b3c4d", "0.5.5"))
        self.assertIn(("flydsl", "0.5.5"), R._pins(sel))                         # and constrains every later install
        self.assertTrue(R.status(sel).startswith("NOT VERIFIED"))
        self.assertIn("FLYDSL=flydsl==0.5.5 (build argument)", sel["overridden"])

    def test_one_wheel_overridden(self):
        sel = R.select(M, "vllm", REL, "", base=V34, overrides={"AITER": "amd-aiter==0.1.29"})
        v = values(sel)
        self.assertEqual((v["AITER_PACKAGE"], v["AITER_VERSION"]), ("amd-aiter", "0.1.29"))
        self.assertEqual(v["VLLM_VERSION"], "0.34.0+rocm100")                    # the rest is the image's
        self.assertIsNone(sel["verified"])
        self.assertIn(("amd-aiter", "0.1.29"), R._pins(sel))

    def test_a_component_left_out(self):
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["images"]["no-aiter"] = {"extends": "vllm-0.34",
                                                                         "components": {"amd-aiter": None}}
        sel = R.select(m, "vllm", REL, "", image="no-aiter")
        self.assertEqual(sel["base"], V34)                                       # the image it extends
        self.assertEqual(sorted(builds(sel)), sorted(set(WHEELS) - {"amd-aiter"}))   # null leaves one out
        self.assertEqual(sel["components"]["amd-aiter"], ("none", None))

    def test_build_arguments_override(self):
        sel = R.select(M, "vllm", REL, "gfx942", base=V33, overrides={
            "VLLM": "https://example.com/vllm-1.0-cp312-linux_x86_64.whl",       # a wheel
            "AITER": "git+https://github.com/ROCm/aiter.git@abc1234",            # a commit, built for the GPU
            "TRITON": "triton==3.9.0",                                           # a pip requirement
            "TORCH": ""})                                                        # empty: no override
        v = values(sel)
        self.assertEqual(v["VLLM_URL"], "https://example.com/vllm-1.0-cp312-linux_x86_64.whl")
        self.assertEqual((v["AITER_REPO"], v["AITER_COMMIT"]), ("https://github.com/ROCm/aiter.git", "abc1234"))
        self.assertEqual(v["TRITON_REQUIREMENT"], "triton==3.9.0")
        self.assertEqual(v["TORCH_VERSION"], "2.13.0+rocm10.0.0")                # empty: the image's
        self.assertIsNone(sel["verified"])                                       # overridden: not verified
        self.assertEqual(len(sel["overridden"]), 3)
        v = values(R.select(M, "vllm", REL, "", base=V33, overrides={"TRITON": "none"}))
        self.assertEqual(v["TRITON_BUILD"], "none")
        self.assertNotIn("TRITON_REQUIREMENT", v)

    def test_the_gpu_is_needed_only_for_what_is_built_for_one(self):
        R.select(M, "vllm", REL, "", base=V33, overrides={"VLLM": "https://example.com/v.whl"})
        with self.assertRaisesRegex(R.RocmError, "amd-aiter build from source"):
            R.select(M, "vllm", REL, "", base=V33, overrides={"AITER": "git+https://x/aiter.git@abc"})
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"]["base"] = {"gfx942": "a@sha256:1", "gfx950": "b@sha256:2"}
        with self.assertRaisesRegex(R.RocmError, "differs per GPU"):
            R.select(m, "vllm", REL, "", image="vllm-0.34")
        self.assertEqual(R.select(m, "vllm", REL, "gfx950", image="vllm-0.34")["base"], "b@sha256:2")

    def test_a_new_release_is_not_verified_until_added(self):
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.99"] = {
            "extends": "vllm-0.34", "base": "vllm/vllm-openai-rocm:v0.99.0@sha256:0"}
        self.assertIsNone(R.select(m, "vllm", REL, "", base="vllm/vllm-openai-rocm:v0.99.0")["verified"])
        m["verified"].append({"rocm": REL, "framework": "vllm", "image": "vllm-0.99",
                              "base": "vllm/vllm-openai-rocm:v0.99.0@sha256:0", "evidence": "the image",
                              "contents": {"vllm": "0.34.0+rocm100"}})
        self.assertEqual(R.select(m, "vllm", REL, "", base="vllm/vllm-openai-rocm:v0.99.0")["verified"]["evidence"],
                         "the image")

    def test_refusals(self):
        refused = [
            dict(rocm="9.9"),                                                    # no such release
            dict(image="vllm-0.1"),                                              # no such image
            dict(overrides={"NOPE": "x"}),                                       # not a build argument
            dict(overrides={"MORI": "x"}),                                       # no MoRI step (multi-node)
            dict(gfx="gfx942", overrides={"TORCH": "git+https://x/pytorch.git@abc"}),      # torch installs wheels only
        ]
        for kw in refused:
            kw = dict(kw)
            rocm, gfx = kw.pop("rocm", REL), kw.pop("gfx", "")
            with self.subTest(**{k: str(v) for k, v in kw.items()}), self.assertRaises(R.RocmError):
                R.select(M, "vllm", rocm, gfx, base=V33, **kw)
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"]["wheels"].append(
            {"package": "lmcache", "version": "1.0", "ties": [], "url": "https://x/lmcache-1.0-py3-none-any.whl"})
        with self.assertRaises(R.RocmError):                                     # no step for it
            R.select(m, "vllm", REL, "", image="vllm-0.34")


class Disaggregated(unittest.TestCase):
    """The disaggregated-serving Dockerfiles' images: release 7.2's vllm_disagg and sglang_disagg, and the
    DI layer on a vLLM release stack."""

    def sel(self, image, gfx="gfx942", m=None, **kw):
        return R.select(m or M, "vllm_disagg", "7.2", gfx, image=image, **kw)

    def test_a_named_image(self):
        sel = self.sel("wide-ep")
        self.assertEqual(builds(sel)["vllm"], "1ba8a2a9@wide-ep")
        self.assertEqual(builds(sel)["vllm-router"], "82dc9811@di")
        self.assertTrue(sel["base"].startswith("rocm/vllm-dev:ci_base-0fcd9b99"))
        self.assertTrue(sel["verified"])
        self.assertIn("IMAGE=wide-ep", R.env_text(sel))

    def test_an_image_extends_another_and_lists_only_what_differs(self):
        k = builds(self.sel("kimi-k3"))
        self.assertEqual((k["vllm"], k["mori"]), ("862bfd8c@k3", "fe12a11a@di"))   # its own
        self.assertEqual((k["vllm-router"], k["ucx"]), ("82dc9811@di", "da3fac2a@di"))   # wide-ep's
        glm = self.sel("glm-5.1")
        self.assertNotIn("ucx", builds(glm))                                     # null leaves it out
        self.assertTrue(glm["base"].startswith("rocm/vllm-dev:ci_base-dedbf6be"))   # its own base

    def test_deleting_an_override_returns_to_the_parent(self):
        m = copy.deepcopy(M)
        del m["releases"]["7.2"]["frameworks"]["vllm_disagg"]["images"]["kimi-k3"]["components"]["vllm"]
        self.assertEqual(builds(self.sel("kimi-k3", m=m))["vllm"], "1ba8a2a9@wide-ep")

    def test_pins_and_checks_add_up_from_release_to_image(self):
        x = self.sel("kimi-k3")["extras"]
        rel = M["releases"]["7.2"]["frameworks"]["vllm_disagg"]
        self.assertEqual(x["pip_constraints"], rel["pip_constraints"] + ["setuptools<80"])
        self.assertEqual(x["checks"][:len(rel["checks"])], rel["checks"])
        self.assertEqual(x["build_env"], {"NVCC_THREADS": "8"})

    def test_verified_is_keyed_by_the_image(self):
        self.assertTrue(self.sel("glm-5.1")["verified"])
        m = copy.deepcopy(M)
        m["verified"] = [v for v in m["verified"] if v["image"] != "glm-5.1"]
        self.assertIsNone(self.sel("glm-5.1", m=m)["verified"])                  # no entry for the image
        self.assertIsNone(self.sel("wide-ep", overrides={"VLLM": "https://x/v.whl"})["verified"])

    def test_the_di_layer_extends_the_vllm_stack(self):
        """A DI image of a later release extends the vLLM stack (vllm/vllm-0.34): that stack's base and
        Python, stated once under vllm, and only its own DI packages installed by its steps."""
        sel = R.select(M, "vllm_disagg", "10.0", "gfx942", image="vllm-0.34")
        self.assertEqual(sel["base"], V34)
        self.assertEqual(sorted(builds(sel)), ["cupy", "lmcache", "mori", "nixl", "vllm-router"])
        v = values(sel)
        self.assertEqual((v["MORI_VERSION"], v["NIXL_PACKAGE"], v["NIXL_VERSION"]), ("1.2.3.post1", "nixl-rocm", "1.5.0"))
        self.assertEqual(v["NIXL_UCX_COMMIT"], "2ff0b47ce7626584cb9b56c647d08f712c6c3edf")   # the UCX inside its wheel
        self.assertNotIn("TORCH_FILES", v)                                     # the stack's wheels: the base's
        held = R.stack(M, "vllm_disagg", "10.0", "vllm-0.34")                  # checked at the end of the build
        self.assertEqual((held["torch"], held["mori"], held["python"]), ("2.13.0+rocm10.0.0", "1.2.3.post1", "3.12"))
        m = copy.deepcopy(M)
        m["verified"].append({"rocm": "10.0", "framework": "vllm_disagg", "image": "vllm-0.34", "evidence": "a run"})
        self.assertTrue(R.select(m, "vllm_disagg", "10.0", "gfx942", image="vllm-0.34")["verified"])
        on_os = R.select(m, "vllm_disagg", "10.0", "gfx942", image="vllm-0.34", base="ubuntu:22.04")
        self.assertIsNone(on_os["verified"])                                   # its base is the stack's image only

    def test_a_di_image_ties_to_the_stack_it_extends(self):
        m = copy.deepcopy(M)
        img = m["releases"]["10.0"]["frameworks"]["vllm_disagg"]["images"]["vllm-0.34"]
        self.assertEqual(R.check(m), [])
        img["wheels"][0]["ties"] = ["sglang"]
        self.assertIn("ties to sglang, which is not a package of the image", " ".join(R.check(m)))
        img["wheels"][0]["ties"] = []
        img["wheels"][0]["url"] = img["wheels"][0]["url"].replace("cp312", "cp314")
        self.assertIn("is not for Python 3.12", " ".join(R.check(m)))         # the stack's Python

    def test_sglang_is_built_on_each_gpus_release_image(self):
        s942 = R.select(M, "sglang_disagg", "7.2", "gfx942", image="sglang-di")
        s950 = R.select(M, "sglang_disagg", "7.2", "gfx950", image="sglang-di")
        self.assertIn("mi30x", s942["base"]); self.assertIn("mi35x", s950["base"])
        self.assertIn("mori", builds(s942)); self.assertNotIn("mori", builds(s950))   # gfx950's base ships MoRI
        self.assertTrue(s942["verified"] and s950["verified"])

    def test_refusals(self):
        with self.assertRaisesRegex(R.RocmError, "not one of release 7.2's vllm_disagg images"):
            self.sel("no-such-image")
        with self.assertRaises(R.RocmError):                                     # single node has no DI images
            R.select(M, "vllm", "7.2", "gfx942", image="wide-ep")
        m = copy.deepcopy(M)
        m["releases"]["7.2"]["frameworks"]["vllm_disagg"]["images"]["wide-ep"]["extends"] = "kimi-k3"
        with self.assertRaisesRegex(R.RocmError, "loops"):
            self.sel("kimi-k3", m=m)


class TheValues(TempDir):
    def test_plain_shell_variables_the_steps_read(self):
        out = self.tmp()
        sel = R.select(M, "vllm", REL, "", image="vllm-0.34")
        R.write(sel, out)
        env = os.path.join(out, "rocm.env")
        r = subprocess.run(["bash", "-c", f'. {env}; echo "$TORCH_FILES|$VLLM_PACKAGE|$VLLM_VERSION"'],
                           capture_output=True, text=True, check=True)
        torch, package, version = r.stdout.strip().split("|")
        self.assertTrue(torch.split()[0].endswith("torch-2.13.0%2Brocm10.0.0-cp312-cp312-manylinux_2_34_x86_64.whl"))
        self.assertIn("amd_torch_device_gfx950-2.13.0", torch)                  # each supported GPU's
        self.assertEqual((package, version), ("vllm", "0.34.0+rocm100"))
        # Every pinned wheel constrains every later install, so no dependency swaps one.
        constraints = read(os.path.join(out, "pip-constraints.txt")).split()
        self.assertIn("torch==2.13.0+rocm10.0.0", constraints)
        self.assertIn("triton==3.8.0+git669b31ac", constraints)
        self.assertEqual(len(constraints), len(WHEELS))
        # Every exact file on the page pip reads, so a wheel requiring another of the stack gets its file.
        page = read(os.path.join(out, "wheels.html"))
        files = [u for _, (_, e) in sel["components"].items() if e and e.get("files") for u in e["files"]]
        self.assertEqual(page.count("<a href="), len(files))
        self.assertIn(f'<a href="{torch.split()[0]}">', page)
        self.assertEqual(subprocess.run(["bash", "-n", os.path.join(out, "checks.sh")]).returncode, 0)

    def test_verified_at_the_end_by_what_the_image_holds(self):
        out = self.tmp()
        sel = R.select(M, "vllm", REL, "", base=V34.split("@")[0])               # by tag
        R.write(sel, out)
        held = dict(sel["expect"])
        real = R.contents
        self.addCleanup(setattr, R, "contents", real)
        R.contents = lambda: held
        self.assertTrue(R.verify(out).startswith("VERIFIED: release image: pyt_vllm_qwen3-8b"))
        self.assertTrue(R.status(sel).startswith("VERIFIED if the image holds its stack"))
        self.assertIn("# VERIFIED: release image: pyt_vllm_qwen3-8b", read(os.path.join(out, "rocm.env")))
        held["amd-aiter"] = "0.1.30"                                             # the tag now holds another AITER
        line = R.verify(out)
        self.assertTrue(line.startswith("NOT VERIFIED") and "amd-aiter 0.1.30 (its stack: 0.1.28.post1)" in line, line)
        self.assertIn("# NOT VERIFIED", read(os.path.join(out, "rocm.env")))


def problems_but_k31(m):
    """R.check without the recipes that name kimi-k3.1-pro: an image on vLLM 0.35, so not in the
    rocm.yaml of before 0.35 the tests start from, while the recipes on disk name it."""
    return [p for p in R.check(m) if "kimi-k3.1-pro" not in p]


def before_0_35():
    """compat/ as it was before vLLM 0.35 (release 10.1) was recorded, in a temporary directory: what adding
    it starts from. Returns its rocm.yaml."""
    d = tempfile.mkdtemp()
    for f in os.listdir(os.path.dirname(R.MATRIX)):
        if f.startswith("rocm") and f.endswith(".yaml") and f != "rocm-10.1.yaml":
            shutil.copy(os.path.join(os.path.dirname(R.MATRIX), f), d)
    path = os.path.join(d, "rocm.yaml")
    text = read(path)
    text = text.replace('  "10.1": rocm-10.1.yaml\n', "")
    text = re.sub(r'  - \{rocm: "10\.1".*?\}\n', "", text, flags=re.S)                # and its verified entries
    with open(path, "w") as f:
        f.write(text)
    assert "10.1" not in R.load_matrix(path)["releases"]
    return path


class TheWorkflowReadsTheImage(TempDir):
    """The update workflow's entries: urls discovered upstream, versions and ties as rocm.py inspect reads
    them in the release image (.github/scripts/vllm_release.py --inspected)."""

    def test_the_images_versions_and_ties_win(self):
        try:
            sys.path.insert(0, os.path.join(R.MAD, ".github", "scripts"))
            import vllm_release as V
        except ImportError as e:                                              # packaging: the workflow installs it
            self.skipTest(str(e))
        img = M["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"]
        found = [dict(w, ties=[]) for w in img["wheels"]]                    # discovered: no ties, a guessed version
        mooncake = next(w for w in found if w["package"] == "mooncake-transfer-engine-rocm")
        mooncake["version"] = "0.3.15"
        path = os.path.join(self.tmp(), "inspected.yaml")
        with open(path, "w") as f:
            f.write('python: "3.12"\nwheels:\n' + "".join(f"  - {R.wheel_line(w)}\n" for w in img["wheels"]))
        find = V.find
        self.addCleanup(setattr, V, "find", find)
        V.find = lambda package, version, python, indexes: f"https://x/{package}-{version}.whl"
        out = {w["package"]: w for w in V.merge_inspected(found, path, "3.12", ["https://x/"])}
        self.assertEqual(out["vllm"], next(w for w in img["wheels"] if w["package"] == "vllm"))   # the image's ties
        self.assertEqual((out["mooncake-transfer-engine-rocm"]["version"], out["mooncake-transfer-engine-rocm"]["url"]),
                         ("0.3.14", "https://x/mooncake-transfer-engine-rocm-0.3.14.whl"))    # its version's file
        with self.assertRaises(SystemExit):
            V.merge_inspected(found, path, "3.14", ["https://x/"])             # another Python: not this image


class TheDockerCommand(unittest.TestCase):
    """rocm.py docker: the docker build command for an image, from compat/, as the build selects it."""

    def test_an_image_on_its_own_base(self):
        cmd, line = R.docker_command(M, "vllm", "vllm-0.34")
        self.assertEqual(cmd.split(), ["docker", "build", "-f", "docker/vllm.ubuntu.amd.Dockerfile", "-t", "mad/vllm:vllm-0.34",
                                       "\\", "--build-arg", f"BASE_DOCKER={V34}", "\\", "--build-arg", "IMAGE=vllm-0.34", "\\", "."])
        self.assertTrue(line.startswith("VERIFIED"))

    def test_on_a_plain_os_and_with_a_build_argument(self):
        cmd, line = R.docker_command(M, "vllm", "vllm-0.34", base="ubuntu:22.04")      # a base release 10.0 supports
        self.assertIn("--build-arg BASE_DOCKER=ubuntu:22.04", cmd)
        self.assertNotIn("PYTHON_VERSION", cmd)                                          # 3.12: the Dockerfile's
        self.assertTrue(line.startswith("VERIFIED"))
        cmd, line = R.docker_command(M, "vllm", "vllm-0.35", base="ubuntu:22.04")
        self.assertIn("--build-arg PYTHON_VERSION=3.14", cmd)
        self.assertTrue(line.startswith("NOT VERIFIED"))                                 # 10.1 lists no bases
        aiter = {"AITER": "git+https://github.com/ROCm/aiter.git@abc"}
        with self.assertRaisesRegex(R.RocmError, "pass --gfx"):                          # a source build is for one GPU
            R.docker_command(M, "vllm", "vllm-0.34", overrides=aiter)
        cmd, line = R.docker_command(M, "vllm", "vllm-0.34", gfx="gfx942", overrides=aiter)
        self.assertIn("--build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx942", cmd)
        self.assertIn("--build-arg AITER=git+https://github.com/ROCm/aiter.git@abc", cmd)
        self.assertTrue(line.startswith("NOT VERIFIED"))
        with self.assertRaisesRegex(R.RocmError, "another stack's image"):
            R.docker_command(M, "vllm", "vllm-0.34", base=V33.split("@")[0])


class TheDockerCommandForDI(unittest.TestCase):
    def test_the_di_images(self):
        cmd, _ = R.docker_command(M, "vllm_disagg", "kimi-k3.1-pro", gfx="gfx942")    # on the vLLM 0.35 stack
        self.assertIn("-f docker/vllm_disagg.ubuntu.amd.Dockerfile", cmd)
        self.assertIn("--build-arg BASE_DOCKER=vllm/vllm-openai-rocm:v0.35.0@sha256:", cmd)
        self.assertIn("--ulimit nofile=1048576:1048576", cmd)                          # the router, from source
        cmd, line = R.docker_command(M, "sglang_disagg", "sglang-di", gfx="gfx950")
        self.assertNotIn("BASE_DOCKER", cmd)                                            # its Dockerfile picks the base per GPU
        self.assertTrue(line.startswith("VERIFIED"))


class TheFiles(TempDir):
    """compat/rocm.yaml lists each ROCm release as its own file, rocm-<rocm>.yaml (a sliding window: retiring
    a release is its file and its line), and keeps what is known to work."""

    def test_each_release_is_its_own_file(self):
        top = R._yaml(R.MATRIX)
        self.assertEqual(top["releases"], {r: f"rocm-{r}.yaml" for r in top["releases"]})
        for rocm in top["releases"]:
            self.assertEqual(M["releases"][rocm], R._yaml(os.path.join(os.path.dirname(R.MATRIX), f"rocm-{rocm}.yaml")))
        self.assertEqual(R.layout(R.MATRIX), [])

    def test_a_release_not_in_its_file_or_a_file_not_listed_is_refused(self):
        d = self.tmp()
        for f in os.listdir(os.path.dirname(R.MATRIX)):
            if f.startswith("rocm") and f.endswith(".yaml"):
                shutil.copy(os.path.join(os.path.dirname(R.MATRIX), f), d)
        path = os.path.join(d, "rocm.yaml")
        with open(path, "w") as f:
            f.write(read(R.MATRIX).replace('"10.1": rocm-10.1.yaml', '"10.1": {bases: []}'))
        self.assertEqual(R.layout(path), ['compat/rocm.yaml: release 10.1 is its own file: "10.1": rocm-10.1.yaml',
                                          "compat/rocm-10.1.yaml: no release in compat/rocm.yaml lists it"])


class ANewRelease(unittest.TestCase):
    def image(self, image):
        return M["releases"][REL]["frameworks"]["vllm"]["images"].get(image) or \
            M["releases"]["10.1"]["frameworks"]["vllm"]["images"][image]

    def wheels(self, image, **swap):
        """An image's wheels, with the entry of each package in swap updated."""
        return [dict(w, **swap.get(w["package"].replace("-", "_"), {})) for w in self.image(image)["wheels"]]

    def test_added_as_an_image_that_is_not_verified(self):
        """add-image writes the base and the wheels (one exact url per package); the new image builds,
        not verified; the others stay as they were."""
        base = "vllm/vllm-openai-rocm:v0.36.0@sha256:0"
        wheels = self.wheels("vllm-0.34", vllm={"version": "0.36.0+rocm100",
                             "url": "https://wheels.vllm.ai/rocm/abc/rocm100-wheels/vllm-0.36.0%2Brocm100-cp312-cp312-manylinux_2_34_x86_64.whl"})
        path = before_0_35()
        self.addCleanup(shutil.rmtree, os.path.dirname(path))
        R.add_image(path, REL, "vllm-0.36", base, "3.12", wheels)
        m = R.load_matrix(path)
        self.assertEqual(m["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.36"],
                         {"base": base, "python": "3.12", "wheels": wheels})
        sel = R.select(m, "vllm", REL, "", image="vllm-0.36")
        self.assertEqual((sel["base"], sel["verified"], values(sel)["VLLM_VERSION"]), (base, None, "0.36.0+rocm100"))
        self.assertEqual(problems_but_k31(m), [])
        before = R.load_matrix(before_0_35())
        for name, image in before["releases"][REL]["frameworks"]["vllm"]["images"].items():   # the others unchanged
            self.assertEqual(m["releases"][REL]["frameworks"]["vllm"]["images"][name], image)
        with self.assertRaisesRegex(R.RocmError, "already has vllm image vllm-0.36"):
            R.add_image(path, REL, "vllm-0.36", base, "3.12", wheels)
        torch = url_of(self.image("vllm-0.34"), "torch")
        for bad, why in ((wheels + ["torch==2.13.0"], "an entry is {package, version, ties, url}"),
                         (wheels + [{"package": "lmcache", "version": "1.0", "ties": [], "url": "https://x/lmcache-1.0-py3-none-any.whl"}],
                          "lmcache: no step of the vllm Dockerfile installs it"),
                         (self.wheels("vllm-0.34", torch={"url": torch.replace("cp312", "cp314")}), "is not for Python 3.12"),
                         (self.wheels("vllm-0.34", torch={"version": "2.12.0+rocm10.0.0"}), r"is not version 2\.12\.0\+rocm10\.0\.0"),
                         (self.wheels("vllm-0.34", flash_attn={"ties": ["lmcache"]}), "ties to lmcache, which is not a package of the image")):
            with self.assertRaisesRegex(R.RocmError, why):
                R.add_image(before_0_35(), REL, "vllm-0.36", base, "3.12", bad)

    def test_a_release_on_a_new_rocm_goes_into_its_own_release(self):
        """vLLM 0.35 is built on ROCm 10.1 and Python 3.14 (its files say so): it is recorded under release
        10.1 (made for it, no bases yet), and the images on 10.0 stay where they are."""
        base = "vllm/vllm-openai-rocm:v0.35.0@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7"
        wheels = self.wheels("vllm-0.35")
        with self.assertRaisesRegex(R.RocmError, "the ROCm SDK is 10.1.0, not release 10.0"):
            R.add_image(before_0_35(), REL, "vllm-0.35", base, "3.14", wheels)    # not on 10.0
        path = before_0_35()
        self.addCleanup(shutil.rmtree, os.path.dirname(path))
        rel = R.add_image(path, "10.1", "vllm-0.35", base, "3.14", wheels)
        self.assertEqual(os.path.basename(rel), "rocm-10.1.yaml")              # its own file, listed in rocm.yaml
        self.assertIn('"10.1": rocm-10.1.yaml', read(path))
        m = R.load_matrix(path)
        before = R.load_matrix(before_0_35())
        self.assertEqual(set(m["releases"]) - set(before["releases"]), {"10.1"})
        for rocm, rel in before["releases"].items():                            # the others unchanged
            self.assertEqual(m["releases"][rocm], rel)
        self.assertEqual(m["releases"]["10.1"]["bases"], [])
        py, gpus, rocm = R.supports([m["releases"]["10.1"]["frameworks"]["vllm"]["images"]["vllm-0.35"]])
        self.assertEqual((py, len(gpus), rocm), ("3.14", 9, "10.1"))
        self.assertEqual(problems_but_k31(m), [])
        self.assertEqual(R.release_for(m, "vllm", base="vllm/vllm-openai-rocm:v0.35.0"), "10.1")
        self.assertEqual(R.release_for(m, "vllm", image="vllm-0.35"), "10.1")
        self.assertEqual(R.release_for(m, "vllm", base=V34), "10.0")
        self.assertIsNone(R.release_for(m, "vllm", base="ubuntu:22.04"))
        sel = R.select(m, "vllm", "10.1", "", base="vllm/vllm-openai-rocm:v0.35.0", python="3.14")
        self.assertEqual((sel["image"], values(sel)["TORCH_VERSION"]), ("vllm-0.35", "2.13.0+rocm10.1.0"))
        with self.assertRaisesRegex(R.RocmError, "Python 3.14, but this build has Python 3.12: pass --build-arg PYTHON_VERSION=3.14"):
            R.select(m, "vllm", "10.1", "gfx942", base="ubuntu:22.04", image="vllm-0.35", python="3.12")

    def test_its_stack_read_from_the_image_gives_its_entry(self):
        """`rocm.py stack` in an image: an entry naming only what differs (no stack copied), or what differs
        from the image's stack."""
        y = __import__("yaml")
        v = y.safe_load(R.verified_entry(REL, "vllm", "vllm-0.34", "a run"))[0]
        self.assertEqual(v, {"rocm": "10.0", "framework": "vllm", "image": "vllm-0.34", "evidence": "a run"})
        own = R.stack(M, "vllm", REL, "vllm-0.34")
        self.assertEqual((own["python"], own["torch"], own["amdsmi"]), ("3.12", "2.13.0+rocm10.0.0", "27.0.0+6b0e43f3"))
        self.assertEqual(R.stack_check(M, "vllm", "vllm-0.34", held=dict(own)), ("10.0", []))
        self.assertEqual(R.stack_check(M, "vllm", "vllm-0.34", base="ubuntu:22.04", held=dict(own))[1], [])
        self.assertEqual(R.stack_check(M, "vllm", "vllm-0.34", base="ubuntu:24.04", held=dict(own))[1],
                         ["built on ubuntu:24.04, which release 10.0 does not list (bases: ubuntu:22.04)"])
        _, diff = R.stack_check(M, "vllm", "vllm-0.34", held=dict(own, flydsl="0.5.5"))
        self.assertEqual(diff, ["flydsl 0.5.5 (its stack: 0.4.2)"])
        with self.assertRaisesRegex(R.RocmError, "no release in compat/rocm.yaml has vllm image vllm-9"):
            R.stack_check(M, "vllm", "vllm-9")


class TheWheels(unittest.TestCase):
    """Every wheel of an image has its exact files; what ties them is checked offline (each file its
    version, the image's Python, the release's ROCm) and by rocm.py links over the network."""

    def image(self):
        return copy.deepcopy(M["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"])

    def test_the_recorded_files_agree_offline(self):
        img = lambda: copy.deepcopy(M["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"])
        self.assertEqual(R.image_ties(REL, img()), [])
        i = img(); i["wheels"] = [dict(w, url=w["url"].replace("cp312", "cp314")) if w["package"] == "vllm" else w for w in i["wheels"]]
        self.assertIn("is not for Python 3.12", " ".join(R.image_ties(REL, i)))
        i = img(); i["wheels"] = [w for w in i["wheels"] if w["package"] != "torch"]
        self.assertIn("torch's own package (torch) is missing", " ".join(R.image_ties(REL, i)))  # its device wheels alone
        i = img(); i["wheels"].append(next(w for w in i["wheels"] if w["package"] == "triton"))
        self.assertIn("triton twice", " ".join(R.image_ties(REL, i)))
        self.assertIn("the ROCm SDK is 10.0.0, not release 10.1", " ".join(R.image_ties("10.1", img())))
        self.assertIn("torch 2.13.0+rocm10.0.0 is not built for ROCm 10.1", " ".join(R.image_ties("10.1", img())))


    def test_links_say_exactly_what_is_broken(self):
        """A file that is not there, and a wheel that pins another version than the image has, each name
        the image, the package and the url."""
        m = copy.deepcopy(M)
        img = m["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"]
        broken = url_of(img, "rocm-sdk-device-gfx950")
        head, meta = R._head, R._remote_metadata
        self.addCleanup(setattr, R, "_head", head)
        self.addCleanup(setattr, R, "_remote_metadata", meta)
        R._head = lambda url: (404, url) if url == broken else (200, url)
        pins = {"/vllm-": "Requires-Dist: torch==2.13.0+rocm10.0.0\nRequires-Dist: amd-aiter==0.1.29\n",
                "/torch-": "Requires-Dist: rocm[libraries]==10.0.0\nRequires-Dist: amd-torch-device-gfx950 == 2.13.0; extra == \"x\"\n",
                "/amd_aiter-": "Requires-Dist: flydsl==0.4.2\n"}
        R._remote_metadata = lambda url: next(v for k, v in pins.items() if k in url)
        rows = R.links(m, image="vllm-0.34")
        bad = [r for r in rows if not r[3].startswith("ok")]
        self.assertEqual(bad, [("vllm-0.34", "amd-aiter", "vllm pins amd-aiter==0.1.29", "MISMATCH: the image has 0.1.28.post1",
                                url_of(img, "vllm")),
                               ("vllm-0.34", "rocm-sdk-device-gfx950", "10.0.0", "BROKEN (404)", broken)])
        self.assertEqual(sorted(r[4] for r in rows if " pins " not in r[2]), sorted(w["url"] for w in img["wheels"]))   # every url, once
        self.assertIn(("vllm-0.34", "rocm", "torch pins rocm==10.0.0", "ok", url_of(img, "torch")), rows)
        # A pin its ties leave out: the entry does not say what the file is tied to.
        next(w for w in img["wheels"] if w["package"] == "torch")["ties"] = ["triton"]
        self.assertIn(("vllm-0.34", "rocm", "torch pins rocm==10.0.0", "NOT A TIE: torch pins rocm, but its ties leave out rocm",
                       url_of(img, "torch")), R.links(m, image="vllm-0.34"))


class TheCheck(TempDir):
    def test_the_repository_agrees(self):
        self.assertEqual(R.check(M), [])

    def root(self, cards=None, dockerfile_edit=None):
        root = self.tmp()
        dirs = sorted(d for d in os.listdir(os.path.join(R.MAD, "scripts"))
                      if os.path.isfile(os.path.join(R.MAD, "scripts", d, "models.json")))
        for d in [f"scripts/{d}" for d in dirs] + ["docker"]:
            shutil.copytree(os.path.join(R.MAD, d), os.path.join(root, d))
        if cards is not None:
            for d in dirs:
                with open(os.path.join(root, "scripts", d, "models.json"), "w") as f:
                    json.dump(cards if d == "vllm" else [], f)
        if dockerfile_edit:
            path = os.path.join(root, R.DOCKERFILES["vllm"])
            text = dockerfile_edit(read(path))                  # read before opening for writing empties it
            with open(path, "w") as f:
                f.write(text)
        return root

    def problems(self, **card):
        base = {"name": "c", "dockerfile": "../../docker/vllm", "dockercontext": ".",
                "docker_build_arg": {}}
        base.update(card)
        return R.check(M, root=self.root([base]))

    def test_a_good_card(self):
        self.assertEqual(self.problems(), [])

    def test_a_named_image_card_must_pass_its_base(self):
        p = self.problems(docker_build_arg={"IMAGE": "vllm-0.34"})                # on the default (0.33) base
        self.assertTrue(any("another stack's image" in x for x in p), p)
        self.assertEqual(self.problems(docker_build_arg={"BASE_DOCKER": V34}), [])
        self.assertEqual(self.problems(docker_build_arg={"IMAGE": "vllm-0.34", "BASE_DOCKER": V34}), [])

    def test_a_wheel_that_is_no_exact_file_is_reported(self):
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"]["wheels"].append("torch==2.13.0")
        self.assertTrue(any("an entry is {package, version, ties, url}" in x for x in R.check(m)))

    def test_a_card_builds_the_image_its_model_runs_on(self):
        root = self.root([])
        base = M["releases"]["7.2"]["frameworks"]["vllm_disagg"]["images"]["wide-ep"]["base"]
        card = {"name": "k", "dockerfile": "../../docker/vllm_disagg", "dockercontext": ".",
                "env_vars": {"MODEL_NAME": "Kimi-K3"}, "docker_build_arg": {"BASE_DOCKER": base}}
        for image, ok in ((None, False), ("wide-ep", False), ("kimi-k3", True)):
            if image:
                card["docker_build_arg"]["IMAGE"] = image
            with open(os.path.join(root, "scripts", "vllm_dissag", "models.json"), "w") as f:
                json.dump([card], f)
            p = R.check(M, root=root)
            self.assertEqual(p == [], ok, (image, p))
            if not ok:
                self.assertTrue(any("set docker_build_arg IMAGE=kimi-k3" in x for x in p), p)

    def test_one_entry_per_image(self):
        """An entry is the image and the evidence: what it supports (Python, GPUs, its release's bases) and
        holds (its stack) is the image's. A second entry for an image, or a field of the image's, is refused."""
        entry = lambda **k: dict({"rocm": "10.0", "framework": "vllm", "image": "vllm-0.34", "evidence": "x"}, **k)
        def problems(*extra):
            m = copy.deepcopy(M)
            m["verified"] = [v for v in m["verified"] if v["image"] != "vllm-0.34"] + list(extra)
            return " ".join(R.check(m))
        self.assertEqual(problems(entry()), "")
        self.assertIn("two entries; one, with every run in its evidence", problems(entry(), entry(evidence="y")))
        for field in ({"gfx": ["gfx942"]}, {"base": "ubuntu:22.04"}, {"python": "3.12"}, {"contents": {}}):
            self.assertIn("an entry has exactly evidence, framework, image, rocm", problems(entry(**field)))

    def test_a_recipe_names_an_image_of_its_framework(self):
        root = self.root()
        path = os.path.join(root, "scripts", "vllm_dissag", "models.yaml")
        shutil.copy(os.path.join(R.MAD, "scripts", "vllm_dissag", "models.yaml"), path)
        with open(path, "a") as f:
            f.write("\nNo-Image-Model:\n  image: vllm-0.33\n")                # a single-node image only
        self.assertTrue(any("No-Image-Model: image 'vllm-0.33' is not a vllm_disagg image" in x
                            for x in R.check(M, root=root)))

    def test_context(self):
        p = self.problems(dockercontext="")
        self.assertTrue(any("dockercontext" in x for x in p), p)

    def test_a_missing_build_and_a_build_no_step_installs(self):
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"]["components"] = {"vllm": "0.0.0@nowhere", "amd-aiter": "x@run"}
        m["components"] = {"amd-aiter": {"x@run": {"run": ["true"]}}}
        p = R.check(m)
        self.assertTrue(any("0.0.0@nowhere" in x for x in p), p)
        self.assertTrue(any("x@run is a run build" in x for x in p), p)

    def test_the_dockerfile_default_base_is_the_releases(self):
        root = self.root(dockerfile_edit=lambda t: t.replace("BASE_DOCKER=vllm/vllm-openai-rocm:v0.33.0@", "BASE_DOCKER=vllm/vllm-openai-rocm:v0.32.0@", 1))
        self.assertTrue(any("no release in compat/rocm.yaml has its default base" in x for x in R.check(M, root=root)))
        root = self.root(dockerfile_edit=lambda t: t.replace("v0.33.0@sha256:4", "v0.33.0@sha256:5", 1))   # another digest
        self.assertTrue(any("default base for gfx942" in x for x in R.check(M, root=root)))

    def test_every_base_is_pinned_by_digest_and_one_per_image(self):
        m = copy.deepcopy(M)
        img = m["releases"][REL]["frameworks"]["vllm"]["images"]["vllm-0.34"]
        img["base"] = "vllm/vllm-openai-rocm:latest"
        self.assertTrue(any("not pinned by digest" in x for x in R.check(m)))
        img["base"] = {"gfx942": "a@sha256:1", "gfx950": "b@sha256:2"}
        self.assertTrue(any("one BASE_DOCKER" in x for x in R.check(m)))


    def test_one_image_per_base(self):
        m = copy.deepcopy(M)
        imgs = m["releases"][REL]["frameworks"]["vllm"]["images"]
        imgs["copy"] = dict(imgs["vllm-0.34"])
        self.assertTrue(any("share the base" in x for x in R.check(m)))

class TheDockerfiles(unittest.TestCase):
    def code(self, fw):
        return "".join(l for l in read(os.path.join(R.MAD, R.DOCKERFILES[fw])).splitlines(True)
                       if l.strip() and not l.lstrip().startswith("#"))

    def runs(self, fw):
        """Each RUN's shell, continuation lines joined."""
        out, cur = [], None
        for line in self.code(fw).splitlines():
            if cur is None and line.startswith("RUN "):
                cur = line[4:]
            elif cur is not None:
                cur += "\n" + line
            if cur is not None and not line.rstrip().endswith("\\"):
                out.append(cur)
                cur = None
        return out

    def test_they_name_no_model_and_pin_no_component(self):
        for fw in R.DOCKERFILES:
            text = self.code(fw).lower()
            for word in ("muse", "kimi", "glm", "deepseek", "github.com/rocm"):
                self.assertNotIn(word, text, (fw, word))

    def test_every_step_is_valid_bash(self):
        for fw in R.DOCKERFILES:
            for i, run in enumerate(self.runs(fw)):
                r = subprocess.run(["bash", "-n", "-c", run], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, (fw, i, r.stderr, run[:200]))

    def test_each_value_rocm_py_writes_is_read_by_a_step(self):
        names = {"source": ("REPO", "COMMIT"), "url": ("URL",), "requirement": ("REQUIREMENT",), "files": ("FILES", "VERSION")}
        for fw, table in R.COMPONENTS.items():
            code = self.code(fw)
            for comp, (prefix, forms) in table.items():
                self.assertIn(f'--set {prefix}="${prefix}"', code, (fw, prefix))   # the build argument reaches rocm.py
                for form in forms:
                    for n in names[form]:
                        self.assertRegex(code, rf"\$\{{?{prefix}_{n}\b", (fw, comp, form))

    def test_the_image_is_set_up_as_the_cards_expect(self):
        for fw in R.DOCKERFILES:
            code = self.code(fw)
            self.assertIn("USER root", code)
            self.assertNotRegex(code, r"\bTARGET\b")                            # one image per Dockerfile
        code = self.code("vllm")
        self.assertIn("FROM ${BASE_DOCKER}", code)                              # the base argument develop's Dockerfiles use
        self.assertIn("WORKDIR $WORKSPACE_DIR", code)                           # /workspace, as before
        self.assertNotRegex(code, r"(?m)^ENV (PIP_|VLLM_TARGET|PYTORCH_ROCM_ARCH|MAX_JOBS)")   # build settings stay out

    def test_the_disaggregated_images_are_set_up_as_they_were_validated(self):
        di = self.code("vllm_disagg")
        order = [di.index(f"{p}_COMMIT") for p in ("MORI", "AITER", "VLLM", "ROUTER", "UCX", "RIXL", "ROCSHMEM", "DEEPEP")]
        self.assertEqual(order, sorted(order))                                   # build order
        self.assertIn("ENV WORKSPACE_DIR=/workspace", di)
        self.assertIn("WORKDIR /app", di)
        self.assertIn("ENTRYPOINT []", di)
        self.assertIn("/opt/vllm_cache", di)
        sg = self.code("sglang_disagg")
        self.assertIn("WORKDIR /sgl-workspace", sg)
        for gfx in R.GPUS:
            self.assertIn(f"ARG BASE_DOCKER_{gfx.upper()}=", sg)                 # one SGLang image per GPU

    def test_the_release_builds_have_steps(self):
        for rocm, rel in M["releases"].items():
            for fw, d in (rel.get("frameworks") or {}).items():
                for layer in [d] + list((d.get("images") or {}).values()):
                    self.assertEqual(set(layer.get("components") or {}) - set(R.COMPONENTS[fw]), set(), (rocm, fw))

    def test_a_step_skips_what_the_base_has(self):
        """Each wheel step compares the installed version first, so a named image on its own base
        installs nothing."""
        code = self.code("vllm")
        for comp, (prefix, forms) in R.COMPONENTS["vllm"].items():
            if "files" in forms:
                self.assertRegex(code, rf'pip show [^|]*\| sed -n [^)]*\)" = "\$\{{?{prefix}_VERSION', comp)


if __name__ == "__main__":
    unittest.main()
