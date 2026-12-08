"""The end-to-end examples (docs/context_as_code_developer_guide.md), each run through the real launcher and role
scripts on each GPU it targets -- the launcher applies the card's workload file itself
(common/config/workload.py), so no madengine is needed. What each example claims, its engine
commands show. When madengine is importable, its reader of the same files is checked to agree.

    python3 -m unittest scripts/common/tests/test_e2e_examples.py -v
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1]
sys.path.insert(0, str(HERE / "snapshot"))
import snapshot as S  # noqa: E402

sys.path.insert(0, str(SCRIPTS / "common" / "config"))
import workload as W  # noqa: E402

try:
    from madengine.deployment.layered_config import resolve_for_model
except ImportError:  # madengine is optional: MAD runs without it
    resolve_for_model = None


def example_cards():
    for d in ("vllm_dissag", "vllm_multinode", "sglang_disagg"):
        for c in json.loads((SCRIPTS / d / "models.json").read_text()):
            if "e2e_example" in c.get("tags", []):
                yield d, c


def mad_env(c, d, runtime=None):
    """The card's environment as MAD's launcher builds it: workload file < card env_vars < runtime."""
    card_env = {k: str(v) for k, v in c["env_vars"].items()}
    data = W.load(W.find(c["env_vars"]["MAD_CONFIG"], str(SCRIPTS / d)), {**card_env, **(runtime or {})})
    kind = (runtime or {}).get("BENCHMARK_SCRIPT") or card_env.get("BENCHMARK_SCRIPT")
    return {**W.env_of(data, kind), **card_env, **(runtime or {})}


def card(catalog, name):
    return next(c for c in json.loads((SCRIPTS / catalog / "models.json").read_text()) if c["name"] == name)


def on(c, arch, **env):
    c = json.loads(json.dumps(c))
    c["env_vars"].update({"MAD_GPU_ARCH": arch, **env})
    return c


def run(catalog, c):
    return S.snapshot_card(catalog, c, keep_output=True)


def argv(got, rank=None):
    ranks = got["ranks"] if rank is None else [got["ranks"][rank]]
    return [w for r in ranks for b in r["engine"]["blocks"] for w in b["argv"]]


def value(words, flag):
    return words[words.index(flag) + 1]


class Inheritance(unittest.TestCase):
    """The workloads are a few lines each on shared layers (OmegaConf defaults)."""

    def test_every_example_is_inherited_and_resolves(self):
        for d, c in example_cards():
            with self.subTest(card=c["name"]):
                self.assertIn("defaults:", (SCRIPTS / d / c["env_vars"]["MAD_CONFIG"]).read_text())
                env = mad_env(c, d)
                self.assertEqual((env["RECIPE_CHECK"], env["MAD_BEST_CONFIG"]), ("1", "1"))   # from base.yaml
                self.assertTrue(env.get("MODEL_NAME"))

    def test_interpolation_names_the_shape(self):
        env = mad_env(card("vllm_multinode", "pyt_e2e_qwen3-32b_replicas_lora"), "vllm_multinode")
        self.assertEqual(env["PERF_TAGS"], "vllm_multinode,replicas,tp1")

    def test_submit_time_config_wins_over_every_layer(self):
        env = mad_env(card("vllm_dissag", "pyt_e2e_kimi-k3_disagg_niah"), "vllm_dissag",
                      {"NIAH_WORDS": "2000", "MAD_BEST_CONFIG": "0"})
        self.assertEqual((env["NIAH_WORDS"], env["MAD_BEST_CONFIG"]), ("2000", "0"))


@unittest.skipIf(resolve_for_model is None, "madengine not importable (optional)")
class SameAsMadengine(unittest.TestCase):
    """madengine reads the same workload files at submit time; both readers must agree."""

    def test_every_example_resolves_the_same(self):
        for d, c in example_cards():
            for runtime in ({}, {"BENCHMARK_SCRIPT": "accuracy", "NIAH_WORDS": "7"}):
                with self.subTest(card=c["name"], runtime=runtime):
                    theirs, _ = resolve_for_model(c, SCRIPTS / d, runtime_env=runtime)
                    self.assertEqual(mad_env(c, d, runtime), theirs)


# Each reproduction and the existing card it reproduces: the same engine commands on every rank.
REPRODUCES = {
    ("vllm_dissag", "pyt_e2e_kimi-k3_disagg_niah"): ("vllm_dissag", "pyt_vllm_disagg_mori_kimi-k3-mxfp4"),
    ("vllm_dissag", "pyt_e2e_llama-3.1-405b_disagg"): ("vllm_dissag", "pyt_vllm_disagg_nixl_llama-3.1-405b-fp8"),
    ("sglang_disagg", "pyt_e2e_deepseek-r1_sglang"): ("sglang_disagg", "pyt_sglang_disagg_mori_dp_deepseek-r1"),
    ("sglang_disagg", "pyt_e2e_qwen3-32b_sglang"): ("sglang_disagg", "pyt_sglang_disagg_mori_io_qwen3-32b"),
}


def engine_commands(catalog, name):
    """What the card runs on each rank, live (the snapshot harness's run, as submitted)."""
    g = S.snapshot_card(catalog, card(catalog, name))
    return g["inputs"]["gpu_arch"], [[b["argv"] for b in (r.get("engine") or {}).get("blocks", [])] for r in g["ranks"]]


class Reproductions(unittest.TestCase):
    """An example marked `reproduction` runs exactly what an existing card runs; one marked `demo`
    shows a mechanism. Every example is one or the other."""

    def test_every_example_is_a_reproduction_or_a_demo(self):
        for d, c in example_cards():
            with self.subTest(card=c["name"]):
                kinds = {"reproduction", "demo"} & set(c["tags"])
                self.assertEqual(len(kinds), 1, c["tags"])
                self.assertEqual("reproduction" in kinds, (d, c["name"]) in REPRODUCES or (d, c["name"]) in SUBMITS)

    def test_each_reproduction_runs_the_engine_commands_of_its_card(self):
        for (d, name), (sd, source) in REPRODUCES.items():
            with self.subTest(example=name, source=source):
                arch, got = engine_commands(d, name)
                src_arch, want = engine_commands(sd, source)
                self.assertEqual(arch, src_arch)
                self.assertTrue(want and any(want), "the source card runs nothing")
                self.assertEqual(got, want)



# Reproductions of a submit script rather than a card: develop runs DeepSeek-V4 through
# run_wideep.sh (BENCH MODEL TOPO -> env -> sbatch run_xPyD_models.slurm) with its own Dockerfile;
# the example cards run the same workload from workload files on the shared layers and the vLLM
# framework image with the DeepSeek-V4 recipe's image: block.
SUBMITS = {
    ("vllm_dissag", "pyt_e2e_deepseek-v4-flash_validate"): ("validate", "dsv4fls", "ep32"),
    ("vllm_dissag", "pyt_e2e_deepseek-v4-pro_validate"): ("validate", "dsv4pro", "ep32"),
}
# Container env the two paths set differently, and why. run_wideep.sh passes four recipe values
# again with -e (the card leaves them to the recipe, which holds the same values: checked below);
# the card's serving layer (common/workloads/serve/vllm-disagg-wide-ep.yaml) names the EP backend.
ONLY_SUBMIT_SCRIPT = {"KV_CACHE_DTYPE", "MORI_SHMEM_HEAP_SIZE", "VLLM_ROCM_USE_AITER_MLA", "DSV4_ENABLE_HMA"}
ONLY_CARD = {"RUN_MORI", "EP_BACKEND"}


def submit_script_run(bench, model, topo):
    """run_wideep.sh as a user runs it, with sbatch stood in for: the env it submits and the
    allocation it asks for, then run_xPyD_models.slurm under that env (the snapshot harness)."""
    tmp = Path(tempfile.mkdtemp())
    try:
        stub = tmp / "sbatch"
        stub.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$CAP/argv"; env -0 > "$CAP/env"\n')
        stub.chmod(0o755)
        outer = {"PATH": f"{tmp}:/usr/bin:/bin", "HOME": str(tmp), "CAP": str(tmp)}
        p = subprocess.run(["bash", str(SCRIPTS / "vllm_dissag" / "run_wideep.sh"), bench, model, topo,
                            "--image", "img:snapshot"], env=outer, capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, p.stdout + p.stderr
        env = dict(e.split("=", 1) for e in (tmp / "env").read_text().split("\0") if "=" in e)
        argv = (tmp / "argv").read_text().split("\0")
    finally:
        shutil.rmtree(tmp)
    env = {k: v for k, v in env.items() if k not in outer and k not in ("PWD", "OLDPWD", "SHLVL", "_")}
    nodes = int(argv[argv.index("-N") + 1])
    card = {"name": f"run_wideep.sh {bench} {model} {topo}", "scripts": "run_xPyD_models.slurm",
            "slurm": {"nodes": nodes}, "env_vars": {}}
    return S.snapshot_card("vllm_dissag", card, submit_env=env)


def container_env(rank):
    return dict(e.split("=", 1) for e in rank["docker"]["env"] if "=" in e)


class DeepSeekV4BothPaths(unittest.TestCase):
    """DeepSeek-V4 two ways: develop's submit script and its Dockerfile, and the migrated cards
    (workload files on the shared layers, the vLLM framework image IMAGE=dsv4). Every node runs the same
    container and the same engine command either way (docs/context_as_code_developer_guide.md,
    "One workload, two paths: DeepSeek-V4")."""

    def test_each_card_runs_what_the_submit_script_runs(self):
        sys.path.insert(0, str(SCRIPTS / "common" / "recipe"))
        import models as M
        recipes = yaml.safe_load((SCRIPTS / "vllm_dissag" / "models.yaml").read_text())
        for (d, name), submit in SUBMITS.items():
            with self.subTest(card=name, submit=" ".join(submit)):
                theirs, ours = submit_script_run(*submit), S.snapshot_card(d, card(d, name))
                self.assertEqual((ours["exit_code"], len(ours["ranks"])), (theirs["exit_code"], len(theirs["ranks"])))
                self.assertEqual(theirs["exit_code"], 0, theirs.get("stderr_tail"))
                recipe_env = M.effective(recipes, container_env(ours["ranks"][0])["MODEL_NAME"], "gfx942")["env"]
                for a, b in zip(theirs["ranks"], ours["ranks"]):
                    self.assertEqual([x["argv"] for x in a["engine"]["blocks"]],
                                     [x["argv"] for x in b["engine"]["blocks"]], f"rank {a['rank']}")
                    self.assertTrue(b["engine"]["blocks"], "the card runs nothing")
                    for part in ("flags", "mounts", "image", "command"):
                        self.assertEqual(a["docker"][part], b["docker"][part], f"rank {a['rank']} {part}")
                    ea, eb = container_env(a), container_env(b)
                    self.assertEqual(set(ea) - set(eb), ONLY_SUBMIT_SCRIPT)
                    self.assertEqual(set(eb) - set(ea), ONLY_CARD)
                    self.assertEqual({k: ea[k] for k in ONLY_SUBMIT_SCRIPT}, {k: str(recipe_env[k]) for k in ONLY_SUBMIT_SCRIPT})
                    self.assertEqual({k: v for k, v in ea.items() if k in eb and eb[k] != v}, {})

    def test_the_model_image_is_the_dockerfile(self):
        """What the DeepSeek-V4 Dockerfile pins, the recipe's image: block selects: the same base (its tag,
        pinned here by digest), router and fixes, and nothing else built over the base."""
        dockerfile = (SCRIPTS.parent / "docker" / "vllm_disagg_gfx942_inference.dsv4.ubuntu.amd.Dockerfile").read_text()
        R = rocm_module()
        matrix, recipes = R._yaml(R.MATRIX), R._yaml(str(SCRIPTS / "vllm_dissag" / "models.yaml"))
        sel = R.select(matrix, recipes, "vllm", "7.2", "gfx942", model="DeepSeek-V4-Flash-FP8", target="vllm-di")
        self.assertIn(f"ARG BASE_IMAGE={sel['base'].split('@sha256:')[0]}\n", dockerfile)
        v = dict(R.variables(sel))
        self.assertEqual(sorted(k for k in v if k.endswith("_COMMIT")), ["ROUTER_COMMIT", "VLLM_FIXES_COMMIT"])
        self.assertIn(f"ARG ROUTER_REF={v['ROUTER_COMMIT']}\n", dockerfile)
        self.assertIn(f"ARG RUST_TOOLCHAIN={v['ROUTER_RUST_TOOLCHAIN']}\n", dockerfile)
        self.assertIn(f"ARG PATCHES_REF={v['VLLM_FIXES_COMMIT']}\n", dockerfile)
        self.assertIn(f"ARG PATCHES_REPO={v['VLLM_FIXES_REPO']}\n", dockerfile)
        self.assertIn(f"ARG PATCHES_PATH={v['VLLM_FIXES_PATH']}\n", dockerfile)


def rocm_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mad_rocm", SCRIPTS / "common" / "rocm" / "rocm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# madengine's build can generalize a hand-built image (emit-config); it still writes an image spec over
# compat/images, which MAD's images no longer are (they are the framework Dockerfiles). Its tests
# return when madengine writes framework-image build args.
MAD = SCRIPTS.parent


class FromACardToItsExample(unittest.TestCase):
    """Emitting an existing card gives the example built from it: the same layers and the card's own
    values, the rest left to the layers and to the recipe of the GPU it runs on."""

    def test_the_kimi_k3_card_emits_the_kimi_k3_example(self):
        sys.path.insert(0, str(SCRIPTS / "common" / "config"))
        import emit
        at = SCRIPTS / "vllm_dissag" / "workloads" / "e2e"
        got = emit.compose("vllm_dissag", card("vllm_dissag", "pyt_vllm_disagg_mori_kimi-k3-mxfp4"), str(at))
        example = yaml.safe_load((at / "kimi-k3-disagg-niah.yaml").read_text())
        # The example adds the root layer (the recipe check, best-known configurations) and its registry.
        self.assertEqual(["../../../common/workloads/base.yaml"] + got["defaults"], example["defaults"])
        self.assertEqual(dict(got["model"]["env"], MAD_BEST_REGISTRY=example["model"]["env"]["MAD_BEST_REGISTRY"]),
                         example["model"]["env"])
        self.assertEqual(got["image"]["dockerfile"], "../../docker/vllm")
        self.assertEqual(got["image"]["docker_build_arg"], card("vllm_dissag", "pyt_vllm_disagg_mori_kimi-k3-mxfp4")["docker_build_arg"])
        self.assertEqual(got["image"]["docker_build_arg"]["IMAGE"], "kimi-k3")


class PerGpuImage(unittest.TestCase):
    """compat/rocm.yaml, release 7.2's wide-ep image and its gfx950 block: on each GPU it builds what was
    validated there (gfx942: wide-ep's builds; gfx950: Kimi-K3's)."""

    WIDE_EP = {"dockerfile": "../../docker/vllm", "docker_build_arg": {"TARGET": "vllm-di", "ROCM": "7.2", "IMAGE": "wide-ep"}}
    KIMI = {"dockerfile": "../../docker/vllm", "docker_build_arg": {"TARGET": "vllm-di", "ROCM": "7.2", "IMAGE": "kimi-k3"}}

    def test_each_gpu_gets_the_builds_validated_there(self):
        sys.path.insert(0, str(SCRIPTS / "common"))
        sys.path.insert(0, str(SCRIPTS / "common" / "recipe"))
        import catalog
        import recipe
        c = catalog.load()
        self.assertEqual(catalog.components_of_card(self.WIDE_EP, "gfx950", c),
                         catalog.components_of_card(self.KIMI, "gfx950", c))
        self.assertNotEqual(catalog.components_of_card(self.WIDE_EP, "gfx942", c),
                            catalog.components_of_card(self.KIMI, "gfx942", c))
        caps = recipe.engine_builds(c)["vllm@wide-ep"]
        self.assertEqual(sorted(caps), ["gfx942", "gfx950"])

    def test_built_on_gfx950_it_is_kimi_k3s_build(self):
        """The same values for every step, build env and pip constraints (Kimi-K3 adds only its own checks)."""
        R = rocm_module()
        matrix, recipes = R._yaml(R.MATRIX), R._yaml(str(SCRIPTS / "vllm_dissag" / "models.yaml"))
        wide, kimi = (R.select(matrix, recipes, "vllm", "7.2", "gfx950", image=i, target="vllm-di")
                      for i in ("wide-ep", "kimi-k3"))
        self.assertTrue(R.variables(wide))
        self.assertEqual(R.variables(wide), R.variables(kimi))
        self.assertEqual(wide["extras"]["pip_constraints"], kimi["extras"]["pip_constraints"])


class Examples(unittest.TestCase):
    def test_kimi_k3_runs_each_gpus_variant_with_its_best_known_configuration(self):
        c = card("vllm_dissag", "pyt_e2e_kimi-k3_disagg_niah")
        g942 = run("vllm_dissag", on(c, "gfx942"))
        self.assertEqual(g942["exit_code"], 0)
        self.assertEqual(value(argv(g942, 0), "--quantization-config"), '{"moe":{"weight":"int4_per_group_32"}}')
        self.assertIn("best-known configuration for Kimi-K3-MXFP4 on mi300x-oam-8", g942["output"])
        g950 = run("vllm_dissag", on(c, "gfx950"))
        self.assertEqual(g950["exit_code"], 0)
        self.assertNotIn("--quantization-config", argv(g950))                       # native MXFP4
        self.assertNotIn("best-known configuration", g950["output"])                  # no gfx950 record
        off = run("vllm_dissag", on(c, "gfx942", MAD_BEST_CONFIG="0"))
        self.assertNotIn("best-known configuration", off["output"])

    def test_deepseek_mtp_speculates_on_decode_and_sizes_kv_from_the_gpu(self):
        c = card("vllm_dissag", "pyt_e2e_deepseek-v3_disagg_mtp")
        for arch, gpu_bytes in (("gfx942", 192e9), ("gfx950", 288e9)):
            with self.subTest(arch=arch):
                got = run("vllm_dissag", on(c, arch))
                self.assertEqual(got["exit_code"], 0)
                prefill, decode = argv(got, 0), argv(got, 1)
                self.assertNotIn("--speculative-config", prefill)
                self.assertEqual(json.loads(value(decode, "--speculative-config"))["method"], "deepseek_mtp")
                self.assertEqual(value(decode, "--kv-cache-memory-bytes"), str(int(0.1 * gpu_bytes)))

    def test_disaggregated_quantization_needs_fp4_compute(self):
        c = card("vllm_dissag", "pyt_e2e_deepseek-v3_dq")
        refused = run("vllm_dissag", on(c, "gfx942"))
        self.assertEqual(refused["exit_code"], 1)
        self.assertIn("activations 'mxfp4'", refused["output"])
        self.assertEqual(refused["ranks"], [])                                        # nothing started
        ckpts = Path(tempfile.mkdtemp())
        try:
            for name in ("DeepSeek-V3-MXFP4-W4A4", "DeepSeek-V3-MXFP4-W4A16"):
                (ckpts / name).mkdir()
                (ckpts / name / "config.json").write_text("{}")
            got = run("vllm_dissag", on(c, "gfx950", MODEL_DIR_CANDIDATES=str(ckpts)))
            self.assertEqual(got["exit_code"], 0, got.get("stderr_tail"))
            self.assertIn(str(ckpts / "DeepSeek-V3-MXFP4-W4A4"), argv(got, 0))       # prefill's own checkpoint
            self.assertIn(str(ckpts / "DeepSeek-V3-MXFP4-W4A16"), argv(got, 1))      # decode's own
        finally:
            shutil.rmtree(ckpts)

    def test_helios_is_expressed_and_refused_with_the_reason_until_bring_up(self):
        c = card("vllm_dissag", "pyt_e2e_kimi-k3_helios")
        on942 = run("vllm_dissag", on(c, "gfx942"))
        self.assertIn("MAD_PLATFORM=mi455x-helios-tray is cdna5, but these nodes are gfx942", on942["output"])
        on_cdna5 = run("vllm_dissag", on(c, "cdna5"))
        self.assertEqual(on_cdna5["exit_code"], 1)
        out = on_cdna5["output"]
        self.assertIn("GPUS_PER_NODE=4 xP=18 yD=18", out)                    # the topology spec, the platform's GPUs
        self.assertIn("+ platform mi455x-helios-tray: cdna5, 4 GPUs per node", out)
        self.assertIn("supports only: gfx942", out)        # no CDNA 5 variant yet: the default one's GPU_ARCHS

    def test_qwen3_replicas_serve_lora_adapters_on_every_gpu(self):
        c = card("vllm_multinode", "pyt_e2e_qwen3-32b_replicas_lora")
        for arch in ("gfx942", "gfx950"):
            with self.subTest(arch=arch):
                got = run("vllm_multinode", on(c, arch))
                self.assertEqual(got["exit_code"], 0)
                blocks = got["ranks"][0]["engine"]["blocks"]
                self.assertEqual(len(blocks), 8)                                       # 8 GPUs / TP 1
                self.assertTrue(all("--enable-lora" in b["argv"] for b in blocks))
                self.assertIn("sql=/adapters/qwen3-32b-sql", blocks[0]["argv"])

    def test_embedding_replicas_are_pooling_servers(self):
        got = run("vllm_multinode", on(card("vllm_multinode", "pyt_e2e_qwen3-embedding_replicas"), "gfx950"))
        self.assertEqual(got["exit_code"], 0)
        blocks = got["ranks"][0]["engine"]["blocks"]
        self.assertEqual(len(blocks), 8)
        self.assertTrue(all(value(b["argv"], "--runner") == "pooling" for b in blocks))

    def test_sglang_runs_from_the_same_layers(self):
        got = run("sglang_disagg", on(card("sglang_disagg", "pyt_e2e_deepseek-r1_sglang"), "gfx950"))
        self.assertEqual(got["exit_code"], 0)
        self.assertIn("--enable-dp-attention", " ".join(argv(got)))


if __name__ == "__main__":
    unittest.main()
