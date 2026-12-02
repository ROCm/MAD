"""Offline checks for scripts/common/stack/stack.py: stacks resolve from compat/rocm.yaml into
upstream's own build arguments plus the MAD overlay, features come from rules, deltas are listed with
where they live, and the mirrored upstream files stay verbatim. No docker, no network, no madengine.

  python3 -m unittest discover -s scripts/common/stack/tests
"""
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import stack as S  # noqa: E402

M = S.load()
KIMI = "vllm-kimi-k3"


class TheKimiK3Stack(unittest.TestCase):
    def test_builds_with_upstreams_own_recipe_and_arguments(self):
        plan = S.plan(M, KIMI)
        self.assertIn("-f docker/upstream/vllm/Dockerfile.rocm_base", plan)
        self.assertIn("-f docker/upstream/vllm/Dockerfile.rocm", plan)
        self.assertIn("--build-arg MORI_BRANCH=fe12a11a7d6c6acd0771b772366ed9ed5e0d3d44", plan)
        self.assertIn("--build-arg AITER_BRANCH=68e42f5f461556596ae294200f1a3f13378c8582", plan)
        # vLLM's recipe fetches the fork commit itself (REMOTE_VLLM, VLLM_REPO, VLLM_BRANCH).
        self.assertIn("--build-arg VLLM_BRANCH=862bfd8ca4db78b9cbcbcf9ec6013638e3ae6543", plan)
        self.assertIn("--build-arg REMOTE_VLLM=1", plan)
        self.assertIn("--build-arg BASE_IMAGE=mad/vllm-kimi-k3:rocm_base", plan)   # base -> main chained
        self.assertIn("--target final", plan)

    def test_the_overlay_adds_only_what_the_recipe_does_not_build(self):
        _, steps = S._steps(M, KIMI, None)
        dockerfile, _, args, _, image = steps[-1]
        self.assertEqual(os.path.basename(dockerfile), "overlay.Dockerfile")
        self.assertEqual(args["UPSTREAM_IMAGE"], "mad/vllm-kimi-k3:upstream")
        self.assertEqual(args["MAD_SOURCE_WHEELS"],
                         "git+https://github.com/raviguptaamd/router.git@82dc9811af17412e6e24b5942a5486bc502df23a")
        self.assertEqual(args["MAD_INDEX_WHEELS"], "flydsl==0.2.4")
        self.assertIn("vllm-router --help 2>&1 | grep -q moriio", args["MAD_CHECKS"])
        rec = json.loads(args["MAD_STACK_JSON"])
        self.assertEqual(rec["upstream"]["commit"], "9a7ae4b80866a322678ece31ca2854d9a174ab8d")
        self.assertEqual(image, "mad/vllm-kimi-k3:latest")

    def test_bake_chains_the_three_builds(self):
        spec = S.bake(M, KIMI, "/src")
        t = spec["target"]
        self.assertEqual(spec["group"]["default"]["targets"], ["step2"])
        self.assertEqual(t["step1"]["contexts"], {"mad/vllm-kimi-k3:rocm_base": "target:step0"})
        self.assertEqual(t["step2"]["contexts"], {"mad/vllm-kimi-k3:upstream": "target:step1"})
        self.assertEqual((t["step0"]["context"], t["step1"]["context"]), ("/src", "/src"))


class Features(unittest.TestCase):
    def test_from_the_stacks_builds(self):
        self.assertEqual(S.features(M, M["stacks"][KIMI]), ["router.moriio_dp_size"])

    def test_from_the_versions_the_image_holds(self):
        stack = M["stacks"][KIMI]
        self.assertNotIn("moriio.config_peer_hosts", S.features(M, stack, {"vllm": "0.33.0"}))
        self.assertIn("moriio.config_peer_hosts", S.features(M, stack, {"vllm": "0.34.0"}))
        self.assertIn("moriio.config_peer_hosts", S.features(M, stack, {"vllm": "0.34.0rc1.dev571"}))

    def test_a_new_rule_reaches_every_stack_that_matches(self):
        m = copy.deepcopy(M)
        m["features"]["vllm.scale_out_api"] = {"min": {"vllm": "0.33.0"}}
        self.assertIn("vllm.scale_out_api", S.features(m, m["stacks"][KIMI], {"vllm": "0.33.1"}))


class Deltas(unittest.TestCase):
    def test_every_non_upstream_build_says_where_it_lives_why_and_what_retires_it(self):
        ds = S.deltas(M["stacks"][KIMI])
        self.assertEqual([d["build"] for d in ds], ["vllm @ 862bfd8ca4db", "vllm-router 82dc9811@k3"])
        for d in ds:
            self.assertEqual(d["lives_in"], "personal fork")      # allowed, and known
            for key in ("why", "upstream", "retires_when"):
                self.assertTrue(d.get(key), (d["build"], key))

    def test_owner_kinds(self):
        self.assertEqual(S.owner_kind("https://github.com/vllm-project/vllm.git"), "upstream")
        self.assertEqual(S.owner_kind("https://github.com/ROCm/mori.git"), "upstream")
        self.assertEqual(S.owner_kind("https://github.com/someone/vllm.git"), "personal fork")


class Mirror(unittest.TestCase):
    def test_the_mirrored_recipe_is_verbatim(self):
        self.assertEqual(S.check_mirror(), [])

    def test_an_edit_to_a_mirrored_file_is_caught(self):
        tmp = tempfile.mkdtemp()
        try:
            root = os.path.join(tmp, "docker", "upstream", "vllm")
            shutil.copytree(os.path.join(S.MAD, "docker", "upstream", "vllm"), root)
            with open(os.path.join(root, "Dockerfile.rocm"), "a") as f:
                f.write("\nRUN echo specialized\n")
            old = S.MAD
            S.MAD = tmp
            try:
                bad = S.check_mirror()
            finally:
                S.MAD = old
            self.assertEqual(len(bad), 1)
            self.assertIn("Dockerfile.rocm: sha256", bad[0])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
