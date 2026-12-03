"""Offline checks for scripts/common/stack/stack.py and the stacks in compat/rocm.yaml: a stack resolves
into plain scripts for the generic Dockerfile on its own base, features come from rules, every build that
is not upstream's is a declared delta, and the cards on the generic Dockerfile agree with their stacks.
No docker, no network, no madengine.

  python3 -m unittest discover -s scripts/common/stack/tests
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
import stack as S  # noqa: E402

M = S.load()
KIMI = "vllm-kimi-k3"
KIMI_BASE = ("rocm/vllm-dev:ci_base-0fcd9b99cc9d63202da4c858d8ebc6582c9e2491"
             "@sha256:c08a4e70734b41c8f5a876af07d8b3f705cecd262d21e5f6483ad48ca554d298")


class TempDir(unittest.TestCase):
    def tmp(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        return d


class TheMatrix(unittest.TestCase):
    def test_everything_is_consistent(self):
        self.assertEqual(S.check(M), [])

    def test_the_generic_dockerfile_names_no_model_or_component(self):
        with open(os.path.join(S.MAD, S.DOCKERFILE)) as f:
            body = f.read().split("# One Dockerfile for every MAD stack", 1)[1]
        code = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))
        for word in ("vllm", "sglang", "kimi", "mori", "aiter", "deepseek", "ci_base"):
            self.assertNotIn(word, code.lower(), word)


class StackFiles(TempDir):
    """One stack per file in compat/stacks/; the file name is the stack's name."""

    def copy_compat(self):
        root = self.tmp()
        shutil.copytree(os.path.join(S.MAD, "compat"), os.path.join(root, "compat"))
        return os.path.join(root, "compat")

    def test_every_file_is_a_stack_named_by_the_file(self):
        names = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(S.MAD, "compat", "stacks"))
                       if f.endswith(".yaml"))
        self.assertEqual(sorted(M["stacks"]), names)
        self.assertEqual(M["_stack_files"][KIMI], "compat/stacks/vllm-kimi-k3.yaml")
        import yaml
        with open(S.MATRIX) as f:
            self.assertNotIn("stacks", yaml.safe_load(f))                   # rocm.yaml itself holds none
        self.assertEqual(M["_problems"], [])

    def test_a_new_file_is_a_new_stack(self):
        compat = self.copy_compat()
        with open(os.path.join(compat, "stacks", "my-stack.yaml"), "w") as f:
            f.write("extends: vllm-kimi-k3\nenv: {MY_KNOB: '1'}\n")
        m = S.load(os.path.join(compat, "rocm.yaml"))
        self.assertEqual(S.stack(m, "my-stack")["env"]["MY_KNOB"], "1")
        self.assertEqual(S.stack(m, "my-stack")["base"], S.stack(M, KIMI)["base"])

    def test_a_stack_also_written_into_rocm_yaml_is_a_problem(self):
        compat = self.copy_compat()
        with open(os.path.join(compat, "rocm.yaml"), "a") as f:
            f.write("\nstacks:\n  vllm-glm51: {base: {gfx942: other}}\n")
        problems = S.check(S.load(os.path.join(compat, "rocm.yaml")))
        self.assertTrue(any("defined twice" in p for p in problems), problems)
        self.assertTrue(any("one file each" in p for p in problems), problems)


class AStackResolves(unittest.TestCase):
    def test_on_its_own_base_with_its_builds_in_order(self):
        files = S.resolve(M, KIMI, "gfx942", base=KIMI_BASE)
        plan = json.loads(files["plan.json"])
        self.assertEqual(plan["base"], KIMI_BASE)
        self.assertEqual([c["name"] for c in plan["components"]],
                         ["mori", "amd-aiter", "flydsl", "vllm", "vllm-router", "ucx", "googletest", "rixl",
                          "rocshmem", "deepep"])
        install = files["install.sh"]
        self.assertLess(install.index("# mori fe12a11a@di"), install.index("# vllm 862bfd8c@k3"))
        self.assertIn("git clone https://github.com/raviguptaamd/vllm.git /tmp/vllm-src", install)
        self.assertIn("checkout --detach 862bfd8ca4db78b9cbcbcf9ec6013638e3ae6543", install)

    def test_gpu_arch_is_filled_in(self):
        files = S.resolve(M, KIMI, "gfx950")
        self.assertIn('export PYTORCH_ROCM_ARCH="gfx950"', files["env.sh"])
        self.assertIn("--offload-arch=gfx950", files["install.sh"])
        self.assertNotIn("{gpu_arch}", "".join(files.values()))

    def test_a_different_base_is_refused(self):
        with self.assertRaises(S.StackError):
            S.resolve(M, KIMI, "gfx942", base="rocm/vllm-dev:some-other-base")

    def test_extends_merges_env_and_replaces_lists(self):
        st = S.stack(M, KIMI)
        self.assertEqual(st["env"]["AITER_JIT_DIR"], "/opt/vllm_cache/aiter_jit")   # from vllm-di
        self.assertEqual(st["env"]["NVCC_THREADS"], "8")                            # its own
        self.assertIn("printf '%s\\n' 'setuptools<80' > /etc/pip-constraints.txt", st["setup"])
        self.assertNotIn("touch /etc/pip-constraints.txt", st["setup"])

    def test_a_build_for_another_gpu_is_skipped(self):
        def names(arch):
            return [c for c, _, _ in S.items(M, S.stack(M, "sglang-disagg"), arch)]
        self.assertIn("mori", names("gfx942"))
        self.assertNotIn("mori", names("gfx950"))   # gfx950's base ships the MoRI it needs

    def test_the_gpu_is_required_only_when_the_stack_has_several(self):
        self.assertEqual(json.loads(S.resolve(M, "vllm-glm51", "")["plan.json"])["gpu_arch"], "gfx942")
        for name in (KIMI, "sglang-disagg"):
            with self.assertRaises(S.StackError):
                S.resolve(M, name, "")

    def test_variants_change_a_stack_on_one_gpu(self):
        m = copy.deepcopy(M)
        m["stacks"]["per-gpu"] = {"extends": "vllm-mori121",
                                  "base": {"gfx942": "b942", "gfx950": "b950"},
                                  "variants": {"gfx950": {"components": ["mori fe12a11a@di", "vllm 862bfd8c@k3"],
                                                          "env": {"NVCC_THREADS": "8"}}}}
        on = lambda arch: json.loads(S.resolve(m, "per-gpu", arch)["plan.json"])
        self.assertEqual([c["build"] for c in on("gfx942")["components"]][:2], ["e31d426a@di", "0.1.16.post3@aiter-release"])
        self.assertEqual([c["build"] for c in on("gfx950")["components"]], ["fe12a11a@di", "862bfd8c@k3"])
        self.assertEqual(on("gfx950")["env"]["NVCC_THREADS"], "8")
        self.assertNotIn("NVCC_THREADS", on("gfx942")["env"])
        self.assertEqual(on("gfx950")["env"]["AITER_JIT_DIR"], "/opt/vllm_cache/aiter_jit")   # still from vllm-di

    def test_abstract_stacks_are_not_images(self):
        with self.assertRaises(S.StackError):
            S.resolve(M, "vllm-di", "gfx942")

    def test_the_scripts_are_valid_bash(self):
        for name in ("vllm-mori121", "vllm-glm51", KIMI, "sglang-disagg"):
            for arch in S.stack(M, name)["base"]:
                for fname, text in S.resolve(M, name, arch).items():
                    if fname.endswith(".sh"):
                        r = subprocess.run(["bash", "-n"], input=text, text=True, capture_output=True)
                        self.assertEqual(r.returncode, 0, (name, arch, fname, r.stderr))

    def test_wheels_and_index_requirements(self):
        m = copy.deepcopy(M)
        m["stacks"]["wheels"] = {"base": {"gfx950": "some/base"},
                                 "components": ["torch 2.13.0+rocm10.1.0",
                                                "vllm 0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002@frameworks-vllm"]}
        install = S.resolve(m, "wheels", "gfx950")["install.sh"]
        self.assertIn("--extra-index-url https://stable.repo.amd.com/rocm/whl-next/ "
                      "'torch[device-gfx950]==2.13.0+rocm10.1.0'", install)
        self.assertIn("pip install --no-cache-dir --no-deps https://rocm.frameworks.amd.com/whl-multi-arch/vllm/vllm/", install)
        self.assertIn('assert v in ["3.14"]', install)   # the wheel's python is checked against the base's

    def test_a_wheel_with_excludes_goes_in_without_them(self):
        m = copy.deepcopy(M)
        m["stacks"]["x"] = {"base": {"gfx950": "b"},
                            "components": ["vllm 0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002@frameworks-vllm"]}
        install = S.resolve(m, "x", "gfx950")["install.sh"]
        self.assertIn("pip install --no-cache-dir --no-deps https://", install)
        self.assertIn('stack.py" deps vllm --exclude amd-quark', install)

    def test_deps_leaves_out_the_excluded(self):
        from importlib import metadata
        from packaging.requirements import Requirement
        dist = next(d for d in ("requests", "pip", "packaging", "pyyaml") if self._installed(d))
        names = [Requirement(r).name for r in metadata.requires(dist) or []]
        self.assertEqual(S.deps(dist, exclude=names), [])
        if names:
            kept = S.deps(dist, exclude=names[1:])
            self.assertTrue(all(Requirement(r).name == names[0] for r in kept))

    @staticmethod
    def _installed(dist):
        from importlib import metadata
        try:
            metadata.version(dist)
            return True
        except metadata.PackageNotFoundError:
            return False

    def test_patches_are_refused(self):
        m = copy.deepcopy(M)
        m["components"]["mori"]["fe12a11a@di"]["source"]["patches"] = [{"file": "x.patch"}]
        with self.assertRaises(S.StackError):
            S.resolve(m, KIMI, "gfx942")
        self.assertTrue(any("patch" in p for p in S.check(m)))


class Features(TempDir):
    def test_from_the_stacks_builds(self):
        self.assertEqual(S.features(M, S.stack(M, KIMI)), ["router.moriio_dp_size"])

    def test_from_versions(self):
        st = S.stack(M, KIMI)
        self.assertNotIn("moriio.config_peer_hosts", S.features(M, st, installed={"vllm": "0.33.0"}))
        self.assertIn("moriio.config_peer_hosts", S.features(M, st, installed={"vllm": "0.34.0"}))
        self.assertIn("moriio.config_peer_hosts", S.features(M, st, installed={"vllm": "0.34.0rc1.dev571"}))

    def test_a_version_in_the_build_key_counts(self):
        self.assertEqual(S.build_version("0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002@frameworks-vllm"),
                         "0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002")
        self.assertIsNone(S.build_version("862bfd8c@k3"))
        self.assertIsNone(S.build_version("1d872fa0+a511bf4b@di"))

    def test_a_new_rule_reaches_every_stack_that_matches(self):
        m = copy.deepcopy(M)
        m["features"]["router.anything"] = {"builds": ["vllm-router 82dc9811@di"]}
        for name in ("vllm-mori121", "vllm-glm51", KIMI):
            self.assertIn("router.anything", S.features(m, S.stack(m, name)))

    def test_the_image_record_re_evaluates_on_what_is_installed(self):
        d = self.tmp()
        plan = json.loads(S.resolve(M, KIMI, "gfx942")["plan.json"])
        plan["feature_rules"]["has.pyyaml"] = {"min": {"pyyaml": "1.0"}}   # installed wherever these tests run
        plan["components"].append({"name": "pyyaml", "build": "x", "kind": "steps"})
        with open(os.path.join(d, "plan.json"), "w") as f:
            json.dump(plan, f)
        out = os.path.join(d, "stack.json")
        S.record(d, out=(out,))
        with open(out) as f:
            rec = json.load(f)
        self.assertIn("has.pyyaml", rec["features"])
        self.assertIn("router.moriio_dp_size", rec["features"])
        self.assertNotIn("moriio.config_peer_hosts", rec["features"])     # no vllm here
        self.assertTrue(rec["installed"]["pyyaml"])
        self.assertIsNone(rec["installed"]["mori"])                       # not installed here
        self.assertNotIn("feature_rules", rec)


class Deltas(unittest.TestCase):
    def test_every_fork_build_says_where_it_lives_why_and_what_retires_it(self):
        ds = S.deltas(M, S.stack(M, KIMI), "gfx942")
        self.assertEqual([d["build"] for d in ds], ["vllm 862bfd8c@k3", "vllm-router 82dc9811@di"])
        for d in ds:
            self.assertTrue(d["lives_in"].startswith("personal fork"))   # allowed, and known
            for key in ("why", "upstream", "retires_when"):
                self.assertTrue(d.get(key), (d["build"], key))

    def test_an_undeclared_fork_build_fails_the_check(self):
        m = copy.deepcopy(M)
        del m["deltas"]["vllm 862bfd8c@k3"]
        self.assertTrue(any("vllm 862bfd8c@k3" in p and "no delta" in p for p in S.check(m)))

    def test_owners(self):
        self.assertEqual(S.lives_in(M, {"source": {"repo": "https://github.com/ROCm/mori.git"}}), "upstream")
        self.assertEqual(S.lives_in(M, {"source": {"repo": "https://github.com/someone/vllm.git"}}),
                         "personal fork (someone)")


class Cards(TempDir):
    def test_the_di_cards_are_on_the_generic_dockerfile(self):
        seen = {card["name"]: card["docker_build_arg"]["MAD_STACK"]
                for _, card in S.cards() if card.get("dockerfile", "").endswith(S.GENERIC)}
        self.assertEqual(seen["pyt_vllm_disagg_mori_kimi-k3"], KIMI)
        self.assertEqual(seen["pyt_vllm_kimi-k3_mi300x_pp2xtp8"], KIMI)
        self.assertEqual(seen["pyt_vllm_disagg_mori_glm-5.1-fp8"], "vllm-glm51")
        self.assertEqual(seen["pyt_vllm_disagg_nixl_deepseek-v3"], "vllm-mori121")
        self.assertEqual(seen["pyt_sglang_disagg_mori_io_llama-3.1-8b"], "sglang-disagg")

    def test_a_card_with_another_base_fails_the_check(self):
        root = self.tmp()
        os.makedirs(os.path.join(root, "scripts", "x"))
        card = {"name": "c", "dockerfile": "../../docker/mad_stack", "dockercontext": ".",
                "docker_build_arg": {"BASE_DOCKER": "wrong/base", "MAD_STACK": KIMI},
                "env_vars": {"MAD_STACK": KIMI}}
        with open(os.path.join(root, "scripts", "x", "models.json"), "w") as f:
            json.dump([card], f)
        problems = S.check(M, root=root)
        self.assertTrue(problems and all("wrong/base" in p for p in problems), problems)


class CardsSkipWhatTheirStackCannotBuild(TempDir):
    def test_a_card_on_a_one_gpu_stack_must_skip_the_other(self):
        root = self.tmp()
        os.makedirs(os.path.join(root, "scripts", "x"))
        base = S.stack(M, "vllm-glm51")["base"]["gfx942"]
        card = {"name": "c", "dockerfile": "../../docker/mad_stack", "dockercontext": ".",
                "docker_build_arg": {"BASE_DOCKER": base, "MAD_STACK": "vllm-glm51"},
                "env_vars": {"MAD_STACK": "vllm-glm51"}}
        with open(os.path.join(root, "scripts", "x", "models.json"), "w") as f:
            json.dump([card], f)
        self.assertTrue(any("must skip it" in p and "gfx950" in p for p in S.check(M, root=root)))
        card["skip_gpu_arch"] = "gfx950"
        with open(os.path.join(root, "scripts", "x", "models.json"), "w") as f:
            json.dump([card], f)
        self.assertEqual([p for p in S.check(M, root=root) if "scripts/x" in p], [])


class FakeUpstream:
    """What `drift` reads online, offline: recipe files per ref, tag -> commit, PR states."""

    def __init__(self, files, tags=None, pulls=None):
        self.files, self.tags, self.pulls = files, tags or {}, pulls or {}

    def file(self, repo, ref, path):
        return self.files[ref]

    def resolve(self, repo, ref):
        return self.tags.get(ref, ref if S.SHA.fullmatch(ref) else None)

    def pull(self, owner, repo, number):
        return self.pulls[f"{owner}/{repo}#{number}"]


RECIPE_THEN = 'ARG BASE_IMAGE=rocm/dev:7.2\nARG MORI_BRANCH="v1.1.0"\nARG AITER_BRANCH="v0.1.19"\nFROM x\nARG MORI_BRANCH\n'
RECIPE_NOW = 'ARG BASE_IMAGE=rocm/dev:7.2\nARG MORI_BRANCH="v1.2.4"\nARG AITER_BRANCH="v0.1.19"\nARG NEW_KNOB=1\n'


class Drift(unittest.TestCase):
    def upstream(self, **pulls):
        return FakeUpstream({S.stack(M, KIMI)["upstream"]["recipe"]["ref"]: RECIPE_THEN, "main": RECIPE_NOW},
                            tags={"v1.2.4": "fe12a11a7d6c6acd0771b772366ed9ed5e0d3d44"},
                            pulls={"vllm-project/router#181": pulls.get("router", {"state": "open", "merged_at": None})})

    def test_the_recipe_args_are_read(self):
        self.assertEqual(S.recipe_args(RECIPE_THEN), {"BASE_IMAGE": "rocm/dev:7.2", "MORI_BRANCH": "v1.1.0",
                                                      "AITER_BRANCH": "v0.1.19"})

    def test_a_stack_is_compared_with_the_recipe_it_follows(self):
        rep = S.drift(M, [KIMI], self.upstream())[KIMI]
        self.assertTrue(rep["recipe_changed"])
        self.assertEqual(rep["args_changed"], {"MORI_BRANCH": ["v1.1.0", "v1.2.4"], "NEW_KNOB": [None, "1"]})
        pins = {p["arg"]: p for p in rep["pins"]}
        self.assertTrue(pins["MORI_BRANCH"]["current"])            # v1.2.4 is our commit fe12a11a
        self.assertFalse(pins["AITER_BRANCH"]["current"])          # 68e42f5f is not v0.1.19
        self.assertEqual(pins["AITER_BRANCH"]["ours"], "amd-aiter 68e42f5f@di")

    def test_deltas_report_their_upstream_pr(self):
        for given, want in (({"state": "open", "merged_at": None}, "open"),
                            ({"state": "closed", "merged_at": "2026-12-01T00:00:00Z"}, "merged"),
                            ({"state": "closed", "merged_at": None}, "closed without merging")):
            rep = S.drift(M, [KIMI], self.upstream(router=given))[KIMI]
            self.assertEqual([(d["pr"], d["state"]) for d in rep["deltas"]], [("vllm-project/router#181", want)])
        text = S.drift_text(S.drift(M, [KIMI], self.upstream(router={"state": "closed", "merged_at": None})))
        self.assertIn("no path upstream", text)

    def test_upstream_is_optional(self):
        self.assertNotIn("sglang-disagg", S.drift(M, None, self.upstream()))
        self.assertIn("no upstream", S.drift(M, ["sglang-disagg"], self.upstream())["sglang-disagg"]["error"])

    def test_an_unreadable_recipe_is_reported_not_raised(self):
        class Down(FakeUpstream):
            def file(self, repo, ref, path):
                raise OSError("offline")
        self.assertIn("cannot read", S.drift(M, [KIMI], Down({}))[KIMI]["error"])

    def test_check_holds_the_upstream_block_to_its_shape(self):
        m = copy.deepcopy(M)
        m["stacks"][KIMI]["upstream"] = {"recipe": {"repo": "https://github.com/vllm-project/vllm",
                                                    "path": "docker/Dockerfile.rocm_base", "ref": "main"},
                                         "pins": {}}
        self.assertTrue(any("ref (a commit)" in p for p in S.check(m)))
        m["stacks"][KIMI]["upstream"] = copy.deepcopy(M["stacks"][KIMI]["upstream"])
        m["stacks"][KIMI]["upstream"]["pins"]["FA_BRANCH"] = "flash-attn"
        self.assertTrue(any("FA_BRANCH names flash-attn" in p for p in S.check(m)))


class TheCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, os.path.join(os.path.dirname(HERE), "stack.py"), *args],
                              capture_output=True, text=True, check=True).stdout

    def test_docker_prints_a_plain_build(self):
        out = self.run_cli("docker", KIMI)
        self.assertIn(f"--build-arg BASE_DOCKER={KIMI_BASE}", out)
        self.assertIn("--build-arg MAD_STACK=vllm-kimi-k3", out)
        self.assertIn("-f docker/mad_stack.ubuntu.amd.Dockerfile", out)

    def test_features(self):
        self.assertEqual(self.run_cli("features", KIMI).split(), ["router.moriio_dp_size"])

    def test_check(self):
        self.assertIn("consistent", self.run_cli("check"))


if __name__ == "__main__":
    unittest.main()
