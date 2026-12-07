"""Offline checks for scripts/common/rocm/rocm.py and the framework Dockerfiles: the values a build
installs are the release's defaults, overlaid by the model's recipe, overlaid by build arguments; every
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

M = R._yaml(R.MATRIX)
VLLM = R._yaml(os.path.join(R.MAD, R.RECIPES["vllm"]))
SGLANG = R._yaml(os.path.join(R.MAD, R.RECIPES["sglang"]))
RELEASE_PINS = M["releases"]["7.2"]["frameworks"]["vllm"].get("pip_constraints") or []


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
    def test_the_release_defaults(self):
        sel = R.select(M, VLLM, "vllm", "7.2", "gfx942", target="vllm-di")
        self.assertEqual(builds(sel)["vllm"], "1ba8a2a9@wide-ep")
        self.assertEqual(builds(sel)["amd-aiter"], "0.1.16.post3@aiter-release")
        self.assertTrue(sel["base"].startswith("rocm/vllm-dev:ci_base-0fcd9b99"))
        self.assertTrue(sel["verified"])

    def test_a_model_overrides_what_it_needs_and_keeps_the_rest(self):
        sel = R.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di")
        self.assertEqual(builds(sel)["vllm"], "862bfd8c@k3")
        self.assertEqual(builds(sel)["mori"], "fe12a11a@di")
        self.assertEqual(builds(sel)["vllm-router"], "82dc9811@di")          # the release's
        self.assertEqual(sel["extras"]["pip_constraints"], RELEASE_PINS + ["setuptools<80"])

    def test_a_model_can_leave_components_out_and_name_its_base(self):
        sel = R.select(M, VLLM, "vllm", "7.2", "gfx942", model="GLM-5.1-FP8", target="vllm-di")
        self.assertNotIn("ucx", builds(sel))
        self.assertEqual(sel["components"]["ucx"], ("none", None))
        self.assertTrue(sel["base"].startswith("rocm/vllm-dev:ci_base-dedbf6be"))

    def test_removing_an_override_returns_to_the_release(self):
        recipes = copy.deepcopy(VLLM)
        del recipes["Kimi-K3"]["image"]["components"]["vllm"]
        sel = R.select(M, recipes, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di")
        self.assertEqual(builds(sel)["vllm"], "1ba8a2a9@wide-ep")

    def test_build_arguments_beat_the_model(self):
        sel = R.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di", overrides={
            "AITER": "0.1.16.post3@aiter-release",                               # a build key
            "FLYDSL": "flydsl==0.3.1",                                           # a pip requirement
            "VLLM": "git+https://github.com/vllm-project/vllm.git@abc1234",     # another commit
            "DEEPEP": "none",
            "ROUTER": ""})                                                       # empty: no override
        v = values(sel)
        self.assertEqual(v["AITER_URL"], M["components"]["amd-aiter"]["0.1.16.post3@aiter-release"]["url"])
        self.assertEqual(v["FLYDSL_REQUIREMENT"], "flydsl==0.3.1")
        self.assertEqual((v["VLLM_REPO"], v["VLLM_COMMIT"]), ("https://github.com/vllm-project/vllm.git", "abc1234"))
        self.assertEqual(v["DEEPEP_BUILD"], "none")
        self.assertNotIn("DEEPEP_COMMIT", v)
        self.assertEqual(v["ROUTER_BUILD"], "82dc9811@di")
        self.assertIsNone(sel["verified"])                                       # overridden: not verified
        self.assertEqual(len(sel["overridden"]), 4)

    def test_a_vllm_wheel(self):
        v = values(R.select(M, VLLM, "vllm", "7.2", "gfx942", overrides={"VLLM": "https://example.com/vllm-1.0-cp312-linux_x86_64.whl"}))
        self.assertEqual(v["VLLM_URL"], "https://example.com/vllm-1.0-cp312-linux_x86_64.whl")
        self.assertNotIn("VLLM_COMMIT", v)

    def test_a_release_can_build_differently_on_one_gpu(self):
        m = copy.deepcopy(M)
        m["releases"]["7.2"]["frameworks"]["vllm"]["gfx950"] = {"components": {"vllm": "862bfd8c@k3"}}
        self.assertEqual(builds(R.select(m, VLLM, "vllm", "7.2", "gfx950"))["vllm"], "862bfd8c@k3")
        self.assertEqual(builds(R.select(m, VLLM, "vllm", "7.2", "gfx942"))["vllm"], "1ba8a2a9@wide-ep")
        self.assertEqual(builds(R.select(m, VLLM, "vllm", "7.2", "gfx950", model="GLM-5.1-FP8"))["vllm"],
                         "094820b5@glm51")                                       # the model still wins

    def test_constraints_env_and_checks_add_up_across_release_gpu_and_model(self):
        m = copy.deepcopy(M)
        fw = m["releases"]["7.2"]["frameworks"]["vllm"]
        fw["build_env"] = {"A": "1"}
        fw["gfx950"] = {"pip_constraints": ["setuptools<80"], "build_env": {"B": "2"}, "checks": ["true"]}
        x = R.select(m, VLLM, "vllm", "7.2", "gfx950", model="Kimi-K3")["extras"]
        self.assertEqual(x["pip_constraints"], RELEASE_PINS + ["setuptools<80"])  # once, though the model has it too
        self.assertEqual(x["build_env"], {"A": "1", "B": "2", "NVCC_THREADS": "8"})
        release_checks = fw.get("checks") or []
        self.assertEqual(x["checks"][:len(release_checks) + 1], release_checks + ["true"])   # release, GPU, then model
        self.assertEqual(len(x["checks"]), len(release_checks) + 1 + len(VLLM["Kimi-K3"]["image"]["checks"]))

    def test_a_build_for_another_gpu_is_left_out(self):
        self.assertIn("mori", builds(R.select(M, SGLANG, "sglang", "7.2", "gfx942", target="sglang-di")))
        v = values(R.select(M, SGLANG, "sglang", "7.2", "gfx950", target="sglang-di"))
        self.assertEqual(v["MORI_BUILD"], "158c7e83@sglang (not on gfx950)")
        self.assertNotIn("MORI_COMMIT", v)

    def test_the_base_follows_the_gpu_where_the_framework_has_one_per_gpu(self):
        self.assertIn("mi30x", R.select(M, SGLANG, "sglang", "7.2", "gfx942")["base"])
        self.assertIn("mi35x", R.select(M, SGLANG, "sglang", "7.2", "gfx950")["base"])

    def test_verified_or_not(self):
        self.assertTrue(R.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di")["verified"])
        self.assertIsNone(R.select(M, VLLM, "vllm", "7.2", "gfx950", model="Kimi-K3", target="vllm-di")["verified"])
        other = R.select(M, VLLM, "vllm", "7.2", "gfx942", target="vllm-di", base="some/other-base")
        self.assertIsNone(other["verified"])
        self.assertIn("NOT VERIFIED", R.env_text(other))

    def test_refusals(self):
        refused = [
            dict(gfx=""),                                                        # no GPU
            dict(rocm="9.9"),                                                    # no such release
            dict(model="No-Such-Model"),
            dict(overrides={"NOPE": "x"}),                                       # not a build argument
            dict(overrides={"MORI": "https://example.com/mori.whl"}),            # the MoRI step builds source only
            dict(overrides={"UCX": "ucx==1.0"}),
        ]
        for kw in refused:
            args = dict(rocm="7.2", gfx="gfx942") | kw
            with self.subTest(**{k: str(v) for k, v in kw.items()}), self.assertRaises(R.RocmError):
                R.select(M, VLLM, "vllm", args.pop("rocm"), args.pop("gfx"), **args)
        recipes = copy.deepcopy(VLLM)
        recipes["Kimi-K3"]["image"]["components"]["lmcache"] = "x@y"            # no step for it
        with self.assertRaises(R.RocmError):
            R.select(M, recipes, "vllm", "7.2", "gfx942", model="Kimi-K3")
        m = copy.deepcopy(M)
        m["components"]["mori"]["fe12a11a@di"]["source"]["patches"] = [{"file": "x.patch"}]
        with self.assertRaises(R.RocmError):
            R.select(m, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3")


class TheValues(TempDir):
    def test_plain_shell_variables_the_steps_read(self):
        out = self.tmp()
        sel = R.select(M, VLLM, "vllm", "7.2", "gfx950", model="Kimi-K3", target="vllm-di")
        R.write(sel, out)
        env = os.path.join(out, "rocm.env")
        r = subprocess.run(["bash", "-c", f'. {env}; echo "$AITER_REPO $AITER_COMMIT $ROUTER_RUST_TOOLCHAIN $DEEPEP_NIC $NVCC_THREADS"'],
                           capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout.split(), ["https://github.com/ROCm/aiter.git", "68e42f5f461556596ae294200f1a3f13378c8582",
                                            "1.88.0", "cx7", "8"])
        self.assertEqual(read(os.path.join(out, "pip-constraints.txt")), "".join(f"{c}\n" for c in RELEASE_PINS + ["setuptools<80"]))
        self.assertEqual(subprocess.run(["bash", "-n", os.path.join(out, "checks.sh")]).returncode, 0)
        self.assertIn("NOT VERIFIED", read(env))                          # Kimi-K3 on gfx950: no run yet

    def test_a_component_left_out_has_no_values(self):
        v = values(R.select(M, VLLM, "vllm", "7.2", "gfx942", model="GLM-5.1-FP8", target="vllm-di"))
        self.assertEqual(v["UCX_BUILD"], "none")
        self.assertFalse([k for k in v if k.startswith("UCX_") and k != "UCX_BUILD"])


class TheCheck(TempDir):
    def test_the_repository_agrees(self):
        self.assertEqual(R.check(M), [])

    def root(self, card=None, dockerfile_edit=None):
        root = self.tmp()
        for d in ("scripts/vllm_dissag", "scripts/sglang_disagg", "docker"):
            shutil.copytree(os.path.join(R.MAD, d), os.path.join(root, d))
        if card is not None:
            with open(os.path.join(root, "scripts", "vllm_dissag", "models.json"), "w") as f:
                json.dump([card], f)
            with open(os.path.join(root, "scripts", "sglang_disagg", "models.json"), "w") as f:
                json.dump([], f)
        if dockerfile_edit:
            path = os.path.join(root, R.DOCKERFILES["vllm"])
            with open(path) as f:
                text = f.read()
            with open(path, "w") as f:
                f.write(dockerfile_edit(text))
        return root

    def problems(self, **card):
        base = {"name": "c", "dockerfile": "../../docker/vllm", "dockercontext": ".",
                "docker_build_arg": {"TARGET": "vllm-di"}, "env_vars": {"MODEL_NAME": "DeepSeek-V3"}}
        base.update(card)
        return R.check(M, root=self.root(base))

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

    def test_a_missing_build_and_a_build_no_step_installs(self):
        m = copy.deepcopy(M)
        m["releases"]["7.2"]["frameworks"]["vllm"]["components"]["vllm"] = "0.0.0@nowhere"
        m["releases"]["7.2"]["frameworks"]["vllm"]["components"]["mori"] = "1.2.3.post1@kvcache"
        m["components"]["mori"]["1.2.3.post1@kvcache"] = {"run": ["true"]}
        p = R.check(m)
        self.assertTrue(any("0.0.0@nowhere" in x for x in p), p)
        self.assertTrue(any("1.2.3.post1@kvcache is a run build" in x for x in p), p)

    def test_the_dockerfile_default_base_is_the_releases(self):
        root = self.root(dockerfile_edit=lambda t: t.replace("ci_base-0fcd9b99", "ci_base-00000000", 1))
        p = R.check(M, root=root)
        self.assertTrue(any("default base for gfx942" in x for x in p), p)

    def test_every_base_is_pinned_by_digest(self):
        m = copy.deepcopy(M)
        m["releases"]["7.2"]["frameworks"]["sglang"]["base"]["gfx950"] = "rocm/sgl-dev:latest"
        self.assertTrue(any("not pinned by digest" in x for x in R.check(m)))


class TheDockerfiles(unittest.TestCase):
    def text(self, fw):
        with open(os.path.join(R.MAD, R.DOCKERFILES[fw])) as f:
            return f.read()

    def code(self, fw):
        return "".join(l for l in self.text(fw).splitlines(True) if l.strip() and not l.lstrip().startswith("#"))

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
            for word in ("kimi", "glm", "deepseek", "fe12a11a", "68e42f5f", "862bfd8c", "github.com/rocm"):
                self.assertNotIn(word, text, (fw, word))

    def test_every_step_is_valid_bash(self):
        for fw in R.DOCKERFILES:
            for i, run in enumerate(self.runs(fw)):
                r = subprocess.run(["bash", "-n", "-c", run], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, (fw, i, r.stderr, run[:200]))

    def test_each_value_rocm_py_writes_is_read_by_a_step(self):
        names = {"source": ("REPO", "COMMIT"), "url": ("URL",), "requirement": ("REQUIREMENT",)}
        for fw, table in R.COMPONENTS.items():
            code = self.code(fw)
            for comp, (prefix, forms) in table.items():
                self.assertIn(f'--set {prefix}="${prefix}"', code, (fw, prefix))   # the build argument reaches rocm.py
                for form in forms:
                    for n in names[form]:
                        self.assertRegex(code, rf"\$\{{?{prefix}_{n}\b", (fw, comp, form))

    def test_the_vllm_steps_are_in_build_order(self):
        code = self.code("vllm")
        order = [code.index(f"{p}_REPO" if p not in ("FLYDSL", "GOOGLETEST") else f"{p}_URL")
                 for p in ("MORI", "AITER", "FLYDSL", "VLLM", "ROUTER", "UCX", "GOOGLETEST", "RIXL", "ROCSHMEM", "DEEPEP")]
        self.assertEqual(order, sorted(order))
        self.assertLess(code.index("AS vllm\n"), code.index("MORI_REPO"))
        self.assertLess(code.index("VLLM_REPO"), code.index("AS vllm-di"))      # single node, then DI on top
        self.assertLess(code.index("AS vllm-di"), code.index("ROUTER_REPO"))

    def test_the_release_builds_have_steps(self):
        for fw in R.DOCKERFILES:
            release = M["releases"]["7.2"]["frameworks"][fw]["components"]
            self.assertEqual(set(release) - set(R.COMPONENTS[fw]), set(), fw)


if __name__ == "__main__":
    unittest.main()
