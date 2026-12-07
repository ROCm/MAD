"""Offline checks for scripts/common/image/image.py and the framework Dockerfiles: a selection is the
release's defaults, overlaid by the model's recipe, overlaid by build arguments; every card, recipe and
release agree; and the Dockerfiles stay readable and name no model. No docker, no network.

  python3 -m unittest discover -s scripts/common/image/tests
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import image as I  # noqa: E402

M = I._yaml(I.MATRIX)
VLLM = I._yaml(os.path.join(I.MAD, I.RECIPES["vllm"]))
SGLANG = I._yaml(os.path.join(I.MAD, I.RECIPES["sglang"]))


def builds(sel):
    return {c: label for c, (label, entry) in sel["components"].items() if entry is not None}


class TempDir(unittest.TestCase):
    def tmp(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        return d


class Selection(unittest.TestCase):
    def test_the_release_defaults(self):
        sel = I.select(M, VLLM, "vllm", "7.2", "gfx942", target="vllm-di")
        self.assertEqual(builds(sel)["vllm"], "1ba8a2a9@wide-ep")
        self.assertEqual(builds(sel)["amd-aiter"], "0.1.16.post3@aiter-release")
        self.assertTrue(sel["base"].startswith("rocm/vllm-dev:ci_base-0fcd9b99"))
        self.assertTrue(sel["verified"])

    def test_a_model_overrides_what_it_needs_and_keeps_the_rest(self):
        sel = I.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di")
        self.assertEqual(builds(sel)["vllm"], "862bfd8c@k3")
        self.assertEqual(builds(sel)["mori"], "fe12a11a@di")
        self.assertEqual(builds(sel)["vllm-router"], "82dc9811@di")          # the release's
        self.assertEqual(sel["img"]["pip_constraints"], ["setuptools<80"])

    def test_a_model_can_leave_components_out_and_name_its_base(self):
        sel = I.select(M, VLLM, "vllm", "7.2", "gfx942", model="GLM-5.1-FP8", target="vllm-di")
        self.assertNotIn("ucx", builds(sel))
        self.assertEqual(sel["components"]["ucx"], ("none", None))
        self.assertTrue(sel["base"].startswith("rocm/vllm-dev:ci_base-dedbf6be"))

    def test_removing_an_override_returns_to_the_release(self):
        recipes = copy.deepcopy(VLLM)
        del recipes["Kimi-K3"]["image"]["components"]["vllm"]
        sel = I.select(M, recipes, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di")
        self.assertEqual(builds(sel)["vllm"], "1ba8a2a9@wide-ep")

    def test_build_arguments_beat_the_model(self):
        sel = I.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di", overrides={
            "amd-aiter": "0.1.16.post3@aiter-release",                         # a build key
            "flydsl": "flydsl==0.3.1",                                           # a pip requirement
            "vllm": "git+https://github.com/vllm-project/vllm.git@abc1234",     # same steps, another commit
            "deepep": "none",
            "mori": "https://example.com/mori-1.2.4-cp312-linux_x86_64.whl"})
        b = sel["components"]
        self.assertEqual(b["amd-aiter"][0], "0.1.16.post3@aiter-release")
        self.assertEqual(b["flydsl"][1], {"run": ["pip install flydsl==0.3.1"]})
        self.assertEqual(b["vllm"][1]["source"]["commit"], "abc1234")
        self.assertEqual(b["vllm"][1]["source"]["steps"], M["components"]["vllm"]["862bfd8c@k3"]["source"]["steps"])
        self.assertIsNone(b["deepep"][1])
        self.assertEqual(b["mori"][1], {"url": "https://example.com/mori-1.2.4-cp312-linux_x86_64.whl"})
        self.assertIsNone(sel["verified"])                                       # overridden: not verified
        self.assertEqual(len(sel["overridden"]), 5)

    def test_a_commit_override_borrows_source_steps_when_the_selection_is_a_wheel(self):
        sel = I.select(M, VLLM, "vllm", "7.2", "gfx942", target="vllm-di",
                       overrides={"amd-aiter": "git+https://github.com/ROCm/aiter.git@abc1234"})
        entry = sel["components"]["amd-aiter"][1]
        self.assertEqual((entry["source"]["repo"], entry["source"]["commit"]), ("https://github.com/ROCm/aiter.git", "abc1234"))
        self.assertTrue(entry["source"]["steps"])

    def test_a_release_can_build_differently_on_one_gpu(self):
        m = copy.deepcopy(M)
        m["releases"]["7.2"]["frameworks"]["vllm"]["gfx950"] = {"components": {"vllm": "862bfd8c@k3"}}
        self.assertEqual(builds(I.select(m, VLLM, "vllm", "7.2", "gfx950"))["vllm"], "862bfd8c@k3")
        self.assertEqual(builds(I.select(m, VLLM, "vllm", "7.2", "gfx942"))["vllm"], "1ba8a2a9@wide-ep")
        self.assertEqual(builds(I.select(m, VLLM, "vllm", "7.2", "gfx950", model="GLM-5.1-FP8"))["vllm"],
                         "094820b5@glm51")                                       # the model still wins

    def test_constraints_env_and_checks_add_up_across_release_gpu_and_model(self):
        m = copy.deepcopy(M)
        fw = m["releases"]["7.2"]["frameworks"]["vllm"]
        fw["build_env"] = {"A": "1"}
        fw["gfx950"] = {"pip_constraints": ["setuptools<80"], "build_env": {"B": "2"}, "checks": ["true"]}
        img = I.select(m, VLLM, "vllm", "7.2", "gfx950", model="Kimi-K3")["img"]
        self.assertEqual(img["pip_constraints"], ["setuptools<80"])               # once, though the model has it too
        self.assertEqual(img["build_env"], {"A": "1", "B": "2", "NVCC_THREADS": "8"})
        self.assertEqual(img["checks"][0], "true")
        self.assertEqual(len(img["checks"]), 1 + len(VLLM["Kimi-K3"]["image"]["checks"]))

    def test_a_build_for_another_gpu_is_left_out(self):
        self.assertIn("mori", builds(I.select(M, SGLANG, "sglang", "7.2", "gfx942", target="sglang-di")))
        self.assertNotIn("mori", builds(I.select(M, SGLANG, "sglang", "7.2", "gfx950", target="sglang-di")))

    def test_the_base_follows_the_gpu_where_the_framework_has_one_per_gpu(self):
        b942 = I.select(M, SGLANG, "sglang", "7.2", "gfx942")["base"]
        b950 = I.select(M, SGLANG, "sglang", "7.2", "gfx950")["base"]
        self.assertIn("mi30x", b942)
        self.assertIn("mi35x", b950)

    def test_verified_or_not(self):
        self.assertTrue(I.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di")["verified"])
        self.assertIsNone(I.select(M, VLLM, "vllm", "7.2", "gfx950", model="Kimi-K3", target="vllm-di")["verified"])
        other = I.select(M, VLLM, "vllm", "7.2", "gfx942", target="vllm-di", base="some/other-base")
        self.assertIsNone(other["verified"])
        self.assertIn("NOT VERIFIED", I.summary(other))

    def test_refusals(self):
        with self.assertRaises(I.ImageError):
            I.select(M, VLLM, "vllm", "7.2", "")                                  # no GPU
        with self.assertRaises(I.ImageError):
            I.select(M, VLLM, "vllm", "9.9", "gfx942")                            # no such release
        with self.assertRaises(I.ImageError):
            I.select(M, VLLM, "vllm", "7.2", "gfx942", model="No-Such-Model")
        m = copy.deepcopy(M)
        m["components"]["mori"]["fe12a11a@di"]["source"]["patches"] = [{"file": "x.patch"}]
        with self.assertRaises(I.ImageError):
            I.select(m, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3")


class TheFiles(TempDir):
    def test_one_script_per_selected_component_and_valid_bash(self):
        out = self.tmp()
        sel = I.select(M, VLLM, "vllm", "7.2", "gfx950", model="Kimi-K3", target="vllm-di")
        I.write(M, sel, out)
        self.assertEqual(sorted(os.listdir(os.path.join(out, "components"))),
                         sorted(c + ".sh" for c in builds(sel)))
        aiter = open(os.path.join(out, "components", "amd-aiter.sh")).read()
        self.assertIn("checkout --detach 68e42f5f461556596ae294200f1a3f13378c8582", aiter)
        self.assertIn("export GPU_ARCHS=gfx950", aiter)                          # {gpu_arch} filled in
        self.assertEqual(open(os.path.join(out, "pip-constraints.txt")).read(), "setuptools<80\n")
        self.assertEqual(open(os.path.join(out, "env.sh")).read(), "export NVCC_THREADS=8\n")
        for name in ["install", "checks"] + [os.path.join("components", f) for f in os.listdir(os.path.join(out, "components"))]:
            r = subprocess.run(["bash", "-n", os.path.join(out, name)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, (name, r.stderr))

    def test_extras_are_what_no_step_names(self):
        out = self.tmp()
        recipes = copy.deepcopy(VLLM)
        recipes["Kimi-K3"]["image"]["components"]["googletest"] = "1.14.0@di"
        named = ("mori", "amd-aiter", "flydsl", "vllm", "vllm-router", "ucx", "rixl", "rocshmem", "deepep")
        I.write(M, I.select(M, recipes, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di", named=named), out)
        self.assertEqual(open(os.path.join(out, "extras")).read(), "googletest\n")

    def test_install_runs_a_selected_component_and_skips_the_rest(self):
        out = self.tmp()
        sel = I.select(M, VLLM, "vllm", "7.2", "gfx942", model="GLM-5.1-FP8", target="vllm-di")
        I.write(M, sel, out)
        r = subprocess.run(["bash", os.path.join(out, "install"), "ucx"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("not selected", r.stdout)

    def test_the_record(self):
        out = self.tmp()
        sel = I.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di")
        I.write(M, sel, out)
        plan = json.load(open(os.path.join(out, "plan.json")))
        plan["feature_rules"]["has.pyyaml"] = {"min": {"pyyaml": "1.0"}}         # installed where tests run
        plan["components"]["pyyaml"] = {"build": "x"}
        with open(os.path.join(out, "plan.json"), "w") as f:
            json.dump(plan, f)
        rec_path = os.path.join(out, "image.json")
        I.record(out, out=rec_path)
        rec = json.load(open(rec_path))
        self.assertIn("router.moriio_dp_size", rec["features"])                  # from the router build
        self.assertIn("has.pyyaml", rec["features"])                             # from the installed version
        self.assertTrue(rec["installed"]["pyyaml"])
        self.assertEqual(rec["model"], "Kimi-K3")
        self.assertTrue(rec["verified"])


class TheCheck(TempDir):
    def test_the_repository_agrees(self):
        self.assertEqual(I.check(M), [])

    def card_root(self, card):
        root = self.tmp()
        shutil.copytree(os.path.join(I.MAD, "scripts", "vllm_dissag"), os.path.join(root, "scripts", "vllm_dissag"))
        shutil.copytree(os.path.join(I.MAD, "scripts", "sglang_disagg"), os.path.join(root, "scripts", "sglang_disagg"))
        with open(os.path.join(root, "scripts", "vllm_dissag", "models.json"), "w") as f:
            json.dump([card], f)
        with open(os.path.join(root, "scripts", "sglang_disagg", "models.json"), "w") as f:
            json.dump([], f)
        return root

    def problems(self, **card):
        base = {"name": "c", "dockerfile": "../../docker/vllm", "dockercontext": ".",
                "docker_build_arg": {"TARGET": "vllm-di"}, "env_vars": {"MODEL_NAME": "DeepSeek-V3"}}
        base.update(card)
        return I.check(M, root=self.card_root(base))

    def test_a_good_card(self):
        self.assertEqual(self.problems(), [])

    def test_a_model_with_an_image_must_be_named(self):
        p = self.problems(env_vars={"MODEL_NAME": "Kimi-K3"})
        self.assertTrue(any("set docker_build_arg MODEL to Kimi-K3" in x for x in p), p)

    def test_recipes_sharing_one_image_block_share_one_model(self):
        self.assertEqual(self.problems(env_vars={"MODEL_NAME": "Kimi-K3-MXFP4"},
                                       docker_build_arg={"TARGET": "vllm-di", "MODEL": "Kimi-K3"}), [])
        p = self.problems(env_vars={"MODEL_NAME": "Kimi-K3-MXFP4"},
                          docker_build_arg={"TARGET": "vllm-di", "MODEL": "GLM-5.1-FP8",
                                            "BASE_IMAGE": VLLM["GLM-5.1-FP8"]["image"]["base"]})
        self.assertTrue(any("set docker_build_arg MODEL to Kimi-K3" in x for x in p), p)

    def test_a_model_with_its_own_base_must_pass_it(self):
        p = self.problems(env_vars={"MODEL_NAME": "GLM-5.1-FP8"},
                          docker_build_arg={"TARGET": "vllm-di", "MODEL": "GLM-5.1-FP8"})
        self.assertTrue(any("BASE_IMAGE=rocm/vllm-dev:ci_base-dedbf6be" in x for x in p), p)

    def test_target_and_context(self):
        p = self.problems(dockercontext="", docker_build_arg={"TARGET": "nope"})
        self.assertTrue(any("dockercontext" in x for x in p) and any("TARGET" in x for x in p), p)

    def test_a_missing_build(self):
        m = copy.deepcopy(M)
        m["releases"]["7.2"]["frameworks"]["vllm"]["components"]["vllm"] = "0.0.0@nowhere"
        self.assertTrue(any("0.0.0@nowhere" in x for x in I.check(m)))


class TheDockerfiles(unittest.TestCase):
    def code(self, name):
        with open(os.path.join(I.MAD, "docker", f"{name}.ubuntu.amd.Dockerfile")) as f:
            return [l for l in f if l.strip() and not l.lstrip().startswith("#")]

    def test_they_name_no_model_and_pin_no_component(self):
        for fw in ("vllm", "sglang"):
            text = "".join(self.code(fw)).lower()
            for word in ("kimi", "glm", "deepseek", "fe12a11a", "68e42f5f", "862bfd8c"):
                self.assertNotIn(word, text, (fw, word))

    def test_each_component_has_its_own_step_in_build_order(self):
        steps = [l.split()[-1] for l in self.code("vllm") if "/opt/mad/image/install " in l and "--extras" not in l]
        self.assertEqual(steps, ["mori", "amd-aiter", "flydsl", "vllm", "vllm-router", "ucx", "googletest",
                                 "rixl", "rocshmem", "deepep"])
        release = M["releases"]["7.2"]["frameworks"]["vllm"]["components"]
        self.assertEqual(set(steps), set(release))                               # nothing selected goes unbuilt

    def test_the_named_list_is_the_install_steps(self):
        for fw in ("vllm", "sglang"):
            code = self.code(fw)
            steps = [l.split()[-1] for l in code if "/opt/mad/image/install " in l and "--extras" not in l]
            named = next(l for l in code if "--named " in l).split("--named ")[1].split()[0].split(",")
            self.assertEqual(steps, named, fw)
            self.assertTrue(any("/opt/mad/image/install --extras" in l for l in code), fw)

    def test_the_default_bases_are_the_releases(self):
        vllm = "".join(self.code("vllm"))
        self.assertIn(f"ARG BASE_IMAGE={M['releases']['7.2']['frameworks']['vllm']['base']}\n", vllm)
        sglang = "".join(self.code("sglang"))
        for gfx, base in M["releases"]["7.2"]["frameworks"]["sglang"]["base"].items():
            self.assertIn(f"ARG BASE_IMAGE_{gfx.upper()}={base}\n", sglang)


if __name__ == "__main__":
    unittest.main()
