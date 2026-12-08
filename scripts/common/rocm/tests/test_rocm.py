"""Offline checks for scripts/common/rocm/rocm.py and the framework Dockerfiles: the values a build
installs are the release's defaults, overlaid by the model's recipe, overlaid by build arguments; every
Dockerfile, card, recipe and release agree; and the Dockerfiles spell out their commands, read every
value rocm.py writes, and name no model. No docker, no network.

  python3 -m unittest discover -s scripts/common/rocm/tests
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
import rocm as R  # noqa: E402

M = R._yaml(R.MATRIX)
REL = "10.0"
VLLM = R.load_recipes([os.path.join(R.MAD, p) for p in R.RECIPES["vllm"]])
SGLANG = R.load_recipes([os.path.join(R.MAD, p) for p in R.RECIPES["sglang"]])
MUSE = "Muse-Spark-Open-816B-A42B"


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
    def test_the_release_images_as_they_ship(self):
        sel = R.select(M, VLLM, "vllm", REL, "", target="vllm")
        self.assertEqual(builds(sel), {})                                        # nothing built
        self.assertTrue(sel["base"].startswith("vllm/vllm-openai-rocm:v0.33.0@sha256:"))
        self.assertTrue(sel["verified"])
        sel = R.select(M, SGLANG, "sglang", REL, "", target="sglang")
        self.assertEqual(sorted(builds(sel)), ["pillow", "pytorch-fid", "typer"])
        self.assertTrue(sel["verified"])

    def test_verified_on_any_gpu_unless_the_entry_names_one(self):
        for gfx in ("", "gfx942", "gfx950"):
            self.assertTrue(R.select(M, VLLM, "vllm", REL, gfx, target="vllm")["verified"], gfx)
        self.assertTrue(R.select(M, SGLANG, "sglang", REL, "gfx950", model=MUSE, target="sglang",
                                 base=SGLANG[MUSE]["image"]["base"])["verified"])
        self.assertIsNone(R.select(M, SGLANG, "sglang", REL, "gfx942", model=MUSE, target="sglang",
                                   base=SGLANG[MUSE]["image"]["base"])["verified"])

    def test_a_model_brings_its_own_base(self):
        sel = R.select(M, SGLANG, "sglang", REL, "gfx950", model=MUSE, target="sglang")
        self.assertTrue(sel["base"].startswith("lmsysorg/sglang-rocm:muse-spark-open@sha256:"))
        self.assertEqual(sorted(builds(sel)), ["pillow", "pytorch-fid", "typer"])   # the rest is the release's

    def test_build_arguments_override(self):
        sel = R.select(M, VLLM, "vllm", REL, "gfx942", target="vllm", overrides={
            "VLLM": "https://example.com/vllm-1.0-cp312-linux_x86_64.whl",       # a wheel
            "AITER": "git+https://github.com/ROCm/aiter.git@abc1234",            # a commit, built for the GPU
            "FLYDSL": "flydsl==0.3.1",                                           # a pip requirement
            "MORI": ""})                                                         # empty: no override
        v = values(sel)
        self.assertEqual(v["VLLM_URL"], "https://example.com/vllm-1.0-cp312-linux_x86_64.whl")
        self.assertEqual((v["AITER_REPO"], v["AITER_COMMIT"]), ("https://github.com/ROCm/aiter.git", "abc1234"))
        self.assertEqual(v["FLYDSL_REQUIREMENT"], "flydsl==0.3.1")
        self.assertNotIn("MORI_BUILD", v)
        self.assertIsNone(sel["verified"])                                       # overridden: not verified
        self.assertEqual(len(sel["overridden"]), 3)
        v = values(R.select(M, SGLANG, "sglang", REL, "", target="sglang", overrides={"PILLOW": "none"}))
        self.assertEqual(v["PILLOW_BUILD"], "none")
        self.assertNotIn("PILLOW_REQUIREMENT", v)

    def test_the_gpu_is_needed_only_for_what_is_built_for_one(self):
        R.select(M, VLLM, "vllm", REL, "", target="vllm", overrides={"VLLM": "https://example.com/v.whl"})
        with self.assertRaisesRegex(R.RocmError, "amd-aiter build from source"):
            R.select(M, VLLM, "vllm", REL, "", target="vllm", overrides={"AITER": "git+https://x/aiter.git@abc"})
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["sglang"]["base"] = {"gfx942": "a@sha256:1", "gfx950": "b@sha256:2"}
        with self.assertRaisesRegex(R.RocmError, "differs per GPU"):
            R.select(m, SGLANG, "sglang", REL, "", target="sglang")
        self.assertEqual(R.select(m, SGLANG, "sglang", REL, "gfx950", target="sglang")["base"], "b@sha256:2")

    def test_a_verified_entry_covers_the_base_its_run_used(self):
        """The weekly vLLM bump moves the release's base; the new image is not verified until a run is."""
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["base"] = "vllm/vllm-openai-rocm:v0.99.0@sha256:0"
        self.assertIsNone(R.select(m, VLLM, "vllm", REL, "", target="vllm")["verified"])
        m["verified"].append({"rocm": REL, "framework": "vllm", "target": "vllm",
                              "base": "vllm/vllm-openai-rocm:v0.99.0@sha256:0", "evidence": "a run"})
        self.assertEqual(R.select(m, VLLM, "vllm", REL, "", target="vllm")["verified"]["evidence"], "a run")

    def test_another_base_is_not_verified(self):
        other = R.select(M, VLLM, "vllm", REL, "", target="vllm", base="some/other-base")
        self.assertIsNone(other["verified"])
        self.assertIn("NOT VERIFIED", R.env_text(other))

    def test_refusals(self):
        refused = [
            dict(fw="vllm", rocm="9.9"),                                         # no such release
            dict(fw="vllm", model="No-Such-Model"),
            dict(fw="vllm", overrides={"NOPE": "x"}),                            # not a build argument
            dict(fw="vllm", gfx="gfx942", overrides={"MORI": "https://example.com/mori.whl"}),  # MoRI builds source only
            dict(fw="sglang", overrides={"TYPER": "git+https://x/typer.git@abc"}),              # pip only
        ]
        for kw in refused:
            kw = dict(kw)
            fw, rocm, gfx = kw.pop("fw"), kw.pop("rocm", REL), kw.pop("gfx", "")
            with self.subTest(**{k: str(v) for k, v in kw.items()}, fw=fw), self.assertRaises(R.RocmError):
                R.select(M, VLLM if fw == "vllm" else SGLANG, fw, rocm, gfx, **kw)
        recipes = copy.deepcopy(SGLANG)
        recipes[MUSE]["image"]["components"] = {"lmcache": "x@y"}                # no step for it
        with self.assertRaises(R.RocmError):
            R.select(M, recipes, "sglang", REL, "gfx950", model=MUSE)

    def test_a_model_in_two_recipe_files_is_refused(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        for name in ("a.yaml", "b.yaml"):
            with open(os.path.join(d, name), "w") as f:
                f.write("Same-Model: {}\n")
        with self.assertRaises(R.RocmError):
            R.load_recipes([os.path.join(d, "a.yaml"), os.path.join(d, "b.yaml")])


V72 = R.load_recipes([os.path.join(R.MAD, p) for p in R.RECIPES["vllm"]])


class NamedImages(unittest.TestCase):
    """compat/rocm.yaml releases.<rocm>.frameworks.<fw>.images: one set of builds each, verified as a whole."""

    def sel(self, image, gfx="gfx942", m=None, **kw):
        return R.select(m or M, VLLM, "vllm", "7.2", gfx, target="vllm-di", image=image, **kw)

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
        del m["releases"]["7.2"]["frameworks"]["vllm"]["images"]["kimi-k3"]["components"]["vllm"]
        self.assertEqual(builds(self.sel("kimi-k3", m=m))["vllm"], "1ba8a2a9@wide-ep")

    def test_pins_and_checks_add_up_from_release_to_image(self):
        x = self.sel("kimi-k3")["extras"]
        rel = M["releases"]["7.2"]["frameworks"]["vllm"]
        self.assertEqual(x["pip_constraints"], rel["pip_constraints"] + ["setuptools<80"])
        self.assertEqual(x["checks"][:len(rel["checks"])], rel["checks"])
        self.assertEqual(x["build_env"], {"NVCC_THREADS": "8"})

    def test_verified_is_keyed_by_the_image(self):
        self.assertTrue(self.sel("glm-5.1")["verified"])
        self.assertIsNone(self.sel("glm-5.1", gfx="gfx950")["verified"])         # no run on gfx950
        self.assertIsNone(self.sel("wide-ep", overrides={"VLLM": "https://x/v.whl"})["verified"])

    def test_a_recipe_names_its_image(self):
        sel = R.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3-MXFP4", target="vllm-di")
        self.assertEqual(sel["image"], "kimi-k3")
        with self.assertRaises(R.RocmError):
            R.select(M, VLLM, "vllm", "7.2", "gfx942", model="Kimi-K3", target="vllm-di", image="wide-ep")

    def test_sglang_di_is_built_on_each_gpus_release_image(self):
        s942 = R.select(M, SGLANG, "sglang", "7.2", "gfx942", target="sglang-di", image="sglang-di")
        s950 = R.select(M, SGLANG, "sglang", "7.2", "gfx950", target="sglang-di", image="sglang-di")
        self.assertIn("mi30x", s942["base"]); self.assertIn("mi35x", s950["base"])
        self.assertIn("mori", builds(s942)); self.assertNotIn("mori", builds(s950))   # gfx950's base ships MoRI

    def test_refusals(self):
        with self.assertRaisesRegex(R.RocmError, "not one of release 7.2's vllm images"):
            self.sel("no-such-image")
        m = copy.deepcopy(M)
        imgs = m["releases"]["7.2"]["frameworks"]["vllm"]["images"]
        imgs["wide-ep"]["extends"] = "kimi-k3"
        with self.assertRaisesRegex(R.RocmError, "loops"):
            self.sel("kimi-k3", m=m)


class TheValues(TempDir):
    def test_plain_shell_variables_the_steps_read(self):
        out = self.tmp()
        sel = R.select(M, SGLANG, "sglang", REL, "", target="sglang")
        R.write(sel, out)
        env = os.path.join(out, "rocm.env")
        r = subprocess.run(["bash", "-c", f'. {env}; echo "$TYPER_REQUIREMENT|$PILLOW_REQUIREMENT"'],
                           capture_output=True, text=True, check=True)
        self.assertEqual(r.stdout.strip(), "typer>=0.17.0|pillow")
        self.assertIn("VERIFIED", read(env))
        self.assertEqual(read(os.path.join(out, "pip-constraints.txt")), "")
        self.assertEqual(subprocess.run(["bash", "-n", os.path.join(out, "checks.sh")]).returncode, 0)


class TheCheck(TempDir):
    def test_the_repository_agrees(self):
        self.assertEqual(R.check(M), [])

    def root(self, cards=None, dockerfile_edit=None):
        root = self.tmp()
        for d in ("scripts/vllm", "scripts/sglang", "scripts/vllm_dissag", "scripts/sglang_disagg", "docker"):
            shutil.copytree(os.path.join(R.MAD, d), os.path.join(root, d))
        if cards is not None:
            for d in ("scripts/vllm", "scripts/sglang", "scripts/vllm_dissag", "scripts/sglang_disagg"):
                with open(os.path.join(root, d, "models.json"), "w") as f:
                    json.dump(cards if d == "scripts/sglang" else [], f)
        if dockerfile_edit:
            path = os.path.join(root, R.DOCKERFILES["vllm"])
            with open(path, "w") as f:
                f.write(dockerfile_edit(read(path)))
        return root

    def problems(self, **card):
        base = {"name": "c", "dockerfile": "../../docker/sglang", "dockercontext": ".",
                "docker_build_arg": {"TARGET": "sglang"}}
        base.update(card)
        return R.check(M, root=self.root([base]))

    def test_a_good_card(self):
        self.assertEqual(self.problems(), [])

    def test_a_model_with_its_own_base_must_pass_it(self):
        p = self.problems(docker_build_arg={"TARGET": "sglang", "MODEL": MUSE}, skip_gpu_arch="gfx942")
        self.assertTrue(any("set docker_build_arg BASE_DOCKER_GFX950=lmsysorg/sglang-rocm:muse-spark-open" in x for x in p), p)
        ok = dict(TARGET="sglang", MODEL=MUSE, BASE_DOCKER=SGLANG[MUSE]["image"]["base"])
        self.assertEqual(self.problems(docker_build_arg=ok, skip_gpu_arch="gfx942"), [])   # BASE_DOCKER sets both GPUs

    def test_a_card_builds_the_image_its_model_runs_on(self):
        root = self.root([])
        base = M["releases"]["7.2"]["frameworks"]["vllm"]["base"]
        card = {"name": "k", "dockerfile": "../../docker/vllm", "dockercontext": ".",
                "env_vars": {"MODEL_NAME": "Kimi-K3"},
                "docker_build_arg": {"TARGET": "vllm-di", "ROCM": "7.2", "BASE_DOCKER": base}}
        with open(os.path.join(root, "scripts", "vllm_dissag", "models.json"), "w") as f:
            json.dump([card], f)
        p = R.check(M, root=root)
        self.assertTrue(any("set docker_build_arg IMAGE=kimi-k3" in x for x in p), p)
        card["docker_build_arg"]["IMAGE"] = "kimi-k3"
        with open(os.path.join(root, "scripts", "vllm_dissag", "models.json"), "w") as f:
            json.dump([card], f)
        self.assertEqual(R.check(M, root=root), [])

    def test_target_and_context(self):
        p = self.problems(dockercontext="", docker_build_arg={"TARGET": "nope"})
        self.assertTrue(any("dockercontext" in x for x in p) and any("TARGET" in x for x in p), p)

    def test_a_missing_build_and_a_build_no_step_installs(self):
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["components"] = {"vllm": "0.0.0@nowhere", "mori": "x@run"}
        m["components"]["mori"] = {"x@run": {"run": ["true"]}}
        p = R.check(m)
        self.assertTrue(any("0.0.0@nowhere" in x for x in p), p)
        self.assertTrue(any("x@run is a run build" in x for x in p), p)

    def test_the_dockerfile_default_base_is_the_releases(self):
        root = self.root(dockerfile_edit=lambda t: t.replace("BASE_DOCKER=vllm/vllm-openai-rocm:v0.33.0@", "BASE_DOCKER=vllm/vllm-openai-rocm:v0.32.0@", 1))
        self.assertTrue(any("default base for gfx942" in x for x in R.check(M, root=root)))

    def test_every_base_is_pinned_by_digest_and_one_per_image(self):
        m = copy.deepcopy(M)
        m["releases"][REL]["frameworks"]["vllm"]["base"] = "vllm/vllm-openai-rocm:latest"
        self.assertTrue(any("not pinned by digest" in x for x in R.check(m)))
        m["releases"][REL]["frameworks"]["vllm"]["base"] = {"gfx942": "a@sha256:1", "gfx950": "b@sha256:2"}
        self.assertTrue(any("one BASE_DOCKER" in x for x in R.check(m)))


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
        names = {"source": ("REPO", "COMMIT"), "url": ("URL",), "requirement": ("REQUIREMENT",)}
        for fw, table in R.COMPONENTS.items():
            code = self.code(fw)
            for comp, (prefix, forms) in table.items():
                self.assertIn(f'--set {prefix}="${prefix}"', code, (fw, prefix))   # the build argument reaches rocm.py
                for form in forms:
                    for n in names[form]:
                        self.assertRegex(code, rf"\$\{{?{prefix}_{n}\b", (fw, comp, form))

    def single_node(self, fw):
        code = self.code(fw)
        return code[:code.index(f"AS {fw}-di")]

    def test_the_single_node_image_is_set_up_as_the_cards_expect(self):
        for fw in R.DOCKERFILES:
            code = self.single_node(fw)
            self.assertIn("USER root", code)
            self.assertIn("ARG BASE_DOCKER=", code)                             # the base argument develop's Dockerfiles use
            self.assertIn("WORKDIR $WORKSPACE_DIR", code)                       # /workspace, as before
            self.assertNotRegex(code, r"(?m)^ENV (PIP_|VLLM_TARGET|PYTORCH_ROCM_ARCH|MAX_JOBS)")   # build settings stay out

    def test_di_is_a_layer_on_the_single_node_image(self):
        for fw in R.DOCKERFILES:
            code = self.code(fw)
            self.assertIn(f"FROM {fw} AS {fw}-di", code)
            self.assertLess(code.index(f"AS {fw}\n"), code.index(f"AS {fw}-di"))
        di = self.code("vllm")[self.code("vllm").index("AS vllm-di"):]
        order = [di.index(f"{p}_") for p in ("ROUTER", "UCX", "GOOGLETEST", "RIXL", "ROCSHMEM", "DEEPEP")]
        self.assertEqual(order, sorted(order))                                   # build order
        self.assertIn("WORKDIR /app", di)                                        # as the DI images were validated
        self.assertIn("ENTRYPOINT []", di)

    def test_the_sglang_base_can_differ_per_gpu(self):
        code = self.code("sglang")
        for gfx in R.GPUS:
            self.assertIn(f"ARG BASE_DOCKER_{gfx.upper()}=${{BASE_DOCKER}}", code)  # BASE_DOCKER still sets both

    def test_the_release_builds_have_steps(self):
        for fw in R.DOCKERFILES:
            release = M["releases"][REL]["frameworks"][fw].get("components") or {}
            self.assertEqual(set(release) - set(R.COMPONENTS[fw]), set(), fw)


if __name__ == "__main__":
    unittest.main()
