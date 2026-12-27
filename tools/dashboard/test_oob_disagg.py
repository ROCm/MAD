"""Tests for the two-node (disaggregated prefill/decode) out-of-box recipe.

The commands come from vllm_disagg.sh's DRY_RUN output (oob.extract_disagg); recipes.disagg_oob_steps
only lays them out. One class runs the real launcher in DRY_RUN (no GPU, no container, nothing
installed) so a change to its output format is caught here.
"""
import os
import shutil
import subprocess

import pytest

import oob
import recipes
from test_oob_recipes import vllm_row

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DRY_RUN_RANK0 = """\
Node IPs  : PREFILL_NODE_IP,DECODE_NODE_IP
===DRYRUN backend=moriio log_prefix=prefill role=master NODE_RANK=0===
vllm
serve
/models/DeepSeek-V3
--data-parallel-address
PREFILL_NODE_IP
--kv-transfer-config
{"kv_connector":"MoRIIOConnector","kv_role":"kv_producer"}
===END===
===DRYENV log_prefix=prefill===
MODEL_CONFIG_PREFILL=
PARALLEL_MODE=dp
PREFILL_CUDAGRAPH_MODE=NONE
VLLM_USE_V1=1
NCCL_IB_GID_INDEX=3
GPU_MEMORY_UTILIZATION=
===ENDENV===
===DRYRUN backend=moriio log_prefix=router role=proxy NODE_RANK=0===
vllm-router
--host
0.0.0.0
--port
30000
--prefill
http://PREFILL_NODE_IP:20005
===END===
===DRYENV log_prefix=router===
VLLM_USE_V1=1
===ENDENV===
[dry-run] rank0 prefill master emitted; skipping proxy/benchmark.
"""

DRY_RUN_RANK1 = """\
===DRYRUN backend=moriio log_prefix=decode role=master NODE_RANK=1===
vllm
serve
/models/DeepSeek-V3
--data-parallel-address
DECODE_NODE_IP
--kv-transfer-config
{"kv_connector":"MoRIIOConnector","kv_role":"kv_consumer"}
===END===
===DRYENV log_prefix=decode===
VLLM_USE_V1=1
NCCL_IB_GID_INDEX=3
VLLM_CUDAGRAPH_MODE=PIECEWISE
===ENDENV===
[dry-run] decode master emitted.
"""


def disagg_row(**env):
    row = vllm_row(with_oob=False)
    row["name"] = "vllm_dissag/pyt_vllm_disagg_mori_deepseek-v3"
    row["registry"] = "vllm_dissag"
    row["skus"] = ["MI300X"]
    row["deployment"] = {"scheduler": "slurm", "k8s": "", "status": "registered", "switch": ""}
    row["run"].update({
        "launcher": "slurm_multi", "scripts": "scripts/vllm_dissag/run_xPyD_models.slurm", "args": "-N 2 -n 2",
        "dockerfile_path": "docker/vllm_disagg_inference.ubuntu.amd.Dockerfile",
        "env_vars": {"MODEL_NAME": "DeepSeek-V3", "xP": "1", "yD": "1", "RUN_MORI": "1", "RUN_DEEPEP": "0",
                     "BENCHMARK_COMBINATIONS": "1024/1024", **env},
    })
    return row


@pytest.fixture
def mad_tree(tmp_path):
    d = tmp_path / "scripts" / "vllm_dissag"
    (d / "connectors").mkdir(parents=True)
    (d / "vllm_disagg.sh").write_text("# prints ===DRYENV blocks\n")
    (d / "connectors" / "moriio.env").write_text("# comment\nMORI_IB_GID_INDEX=1\nHSA_ENABLE_SDMA=1\nMORI_GPU_ARCHS=gfx942\n")
    (d / "connectors" / "rixl.env").write_text("# comment\nHSA_NO_SCRATCH_RECLAIM=1\n")
    (d / "run_xPyD_models.slurm").write_text(
        'WIDE_EP_ONLY_MODELS=( "DeepSeek-V3" "DeepSeek-R1" \\\n    "GLM-5.1-FP8" )\n')
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "vllm_disagg_inference.ubuntu.amd.Dockerfile").write_text("FROM base\n")
    return tmp_path


class FakeRun:
    """Stands in for running vllm_disagg.sh: rank 0 and rank 1 print their own blocks."""

    def __init__(self):
        self.calls = []

    def __call__(self, argv, cwd, env):
        self.calls.append({"argv": argv, "cwd": cwd, "env": env})
        out = DRY_RUN_RANK0 if env["NODE_RANK"] == "0" else DRY_RUN_RANK1
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")


class TestParse:
    def test_blocks_carry_argv_and_the_environment_a_person_needs(self):
        blocks = oob.parse_dry_run(DRY_RUN_RANK0)
        assert [b["role"] for b in blocks] == ["master", "proxy"]
        assert blocks[0]["argv"][:3] == ["vllm", "serve", "/models/DeepSeek-V3"]
        # launcher bookkeeping stays out; what vLLM, NCCL and the rest read stays in
        assert blocks[0]["env"] == {"VLLM_USE_V1": "1", "NCCL_IB_GID_INDEX": "3"}

    def test_a_json_argument_is_one_argument(self):
        argv = oob.parse_dry_run(DRY_RUN_RANK0)[0]["argv"]
        assert argv[-1] == '{"kv_connector":"MoRIIOConnector","kv_role":"kv_producer"}'


class TestDisaggMode:
    def test_a_mori_card_at_one_prefill_one_decode(self, mad_tree):
        assert oob.disagg_mode(disagg_row(), str(mad_tree))

    @pytest.mark.parametrize("env", [{"RUN_MORI": "0"},  # DeepSeek in TP mode: the launcher rejects it
                                     {"RUN_DEEPEP": "1"}, {"xP": "2"}, {"yD": "2"},
                                     {"BENCHMARK_SCRIPT": "agentic"}])
    def test_other_cards_have_none(self, mad_tree, env):
        assert not oob.disagg_mode(disagg_row(**env), str(mad_tree))

    @pytest.mark.parametrize("env", [{"CONNECTOR": "moriio"}, {"WIDE_EP": "0", "RUN_MORI": "0", "MODEL_NAME": "gpt-oss-120b"}])
    def test_a_card_that_names_its_connector_is_left_to_its_script(self, mad_tree, env):
        assert not oob.disagg_mode(disagg_row(**env), str(mad_tree))

    def test_a_nixl_card_of_a_tp_model_runs_tensor_parallel(self, mad_tree):
        row = disagg_row(RUN_MORI="0", MODEL_NAME="gpt-oss-120b")
        assert oob.disagg_mode(row, str(mad_tree)) == {"family": "vllm", "connector": "rixl", "wide_ep": "0", "ep_backend": ""}

    def test_a_nixl_card_needs_the_launchers_model_list(self, mad_tree):
        (mad_tree / "scripts" / "vllm_dissag" / "run_xPyD_models.slurm").write_text("# no list\n")
        assert not oob.disagg_mode(disagg_row(RUN_MORI="0", MODEL_NAME="gpt-oss-120b"), str(mad_tree))

    def test_other_registries_have_none(self, mad_tree):
        row = disagg_row()
        row["registry"] = "sglang_disagg"
        assert not oob.disagg_mode(row, str(mad_tree))

    def test_a_launcher_without_dry_run_environment_has_none(self, mad_tree):
        (mad_tree / "scripts" / "vllm_dissag" / "vllm_disagg.sh").write_text("# older launcher\n")
        assert not oob.disagg_mode(disagg_row(), str(mad_tree))


class TestExtract:
    def test_runs_the_launcher_once_per_node_with_placeholder_addresses(self, mad_tree):
        run = FakeRun()
        found = oob.extract_disagg([disagg_row()], str(mad_tree), [], run=run)
        assert [c["env"]["NODE_RANK"] for c in run.calls] == ["0", "1"]
        env = run.calls[0]["env"]
        assert env["DRY_RUN"] == "1" and env["PY_BOOT_DEPS"] == "off"
        assert env["IPADDRS"] == "PREFILL_NODE_IP,DECODE_NODE_IP"
        assert env["CONNECTOR"] == "moriio" and env["WIDE_EP"] == "1" and env["EP_BACKEND"] == "mori"
        assert env["MORI_IB_GID_INDEX"] == "1"  # connectors/moriio.env, as the SLURM script passes it
        assert env["MAD_SYSTEM_GPU_ARCHITECTURE"] == "gfx942"
        assert os.path.isabs(env["NIXL_COOKBOOK_PATH"])
        assert set(found["vllm_dissag/pyt_vllm_disagg_mori_deepseek-v3"]) == {"gfx942"}

    def test_a_nixl_card_runs_the_launcher_as_rixl_tp(self, mad_tree):
        run = FakeRun()
        oob.extract_disagg([disagg_row(RUN_MORI="0", MODEL_NAME="gpt-oss-120b")], str(mad_tree), [], run=run)
        env = run.calls[0]["env"]
        assert env["CONNECTOR"] == "rixl" and env["WIDE_EP"] == "0" and "EP_BACKEND" not in env
        assert env["HSA_NO_SCRATCH_RECLAIM"] == "1" and "MORI_IB_GID_INDEX" not in env
        # each node names itself by its placeholder, not by the machine the dashboard builds on
        assert [c["env"]["DRY_RUN_HOST_IP"] for c in run.calls] == [oob.PREFILL_IP, oob.DECODE_IP]

    def test_keeps_the_prefill_decode_router_and_platform_env(self, mad_tree):
        found = oob.extract_disagg([disagg_row()], str(mad_tree), [], run=FakeRun())
        d = found["vllm_dissag/pyt_vllm_disagg_mori_deepseek-v3"]["gfx942"]["disagg"]
        assert d["prefill"]["argv"][0] == "vllm" and d["decode"]["argv"][0] == "vllm"
        assert d["router"][0] == "vllm-router"
        assert d["connector_env"] == {"MORI_IB_GID_INDEX": "1", "HSA_ENABLE_SDMA": "1", "MORI_GPU_ARCHS": "gfx942"}
        assert d["benchmark"]["combos"] == "1024/1024"

    def test_a_failed_dry_run_warns_and_leaves_the_card_out(self, mad_tree):
        warnings = []
        bad = lambda argv, cwd, env: subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom")
        assert oob.extract_disagg([disagg_row()], str(mad_tree), warnings, run=bad) == {}
        assert "DRY_RUN failed" in warnings[0] and "boom" in warnings[0]

    def test_a_dry_run_without_the_router_warns(self, mad_tree):
        warnings = []
        no_router = lambda argv, cwd, env: subprocess.CompletedProcess(argv, 0, stdout=DRY_RUN_RANK1, stderr="")
        assert oob.extract_disagg([disagg_row()], str(mad_tree), warnings, run=no_router) == {}
        assert "did not print" in warnings[0]


def steps_for(mad_tree):
    row = disagg_row()
    row["oob"] = oob.extract_disagg([row], str(mad_tree), [], run=FakeRun())[row["name"]]
    return {s["title"]: s for s in recipes.oob_steps(row, "MI300X", "main", "ROCm/MAD")}


class TestSteps:
    def test_the_order_is_the_order_a_person_runs_them(self, mad_tree):
        assert list(steps_for(mad_tree)) == [
            "Plan the two nodes", "Get MAD", "Dockerfile", "Build the image (both nodes)",
            "Start a container (both nodes)", "Set the environment (both nodes)",
            "Start the decode server (node 1)", "Start the prefill server (node 0)",
            "Start the router (node 0)", "Run the benchmark (node 0)",
        ]

    def test_addresses_are_placeholders_a_person_fills_in(self, mad_tree):
        steps = steps_for(mad_tree)
        text = "\n".join(s["code"] for s in steps.values())
        assert "PREFILL_NODE_IP" in text and "<PREFILL_NODE_IP>" in text and "<DECODE_NODE_IP>" in text
        assert "PREFILL_NODE_IP" not in text.replace("<PREFILL_NODE_IP>", "")
        assert "DECODE_NODE_IP" not in text.replace("<DECODE_NODE_IP>", "")

    def test_the_container_has_rdma_and_the_connector_env(self, mad_tree):
        code = steps_for(mad_tree)["Start a container (both nodes)"]["code"]
        assert "--device /dev/infiniband" in code and "--privileged" in code and "--network host" in code
        assert "-e MORI_IB_GID_INDEX=1" in code and "-v <MODEL_DIR>:/models" in code

    def test_the_environment_is_shared_and_each_role_adds_only_its_own(self, mad_tree):
        steps = steps_for(mad_tree)
        assert steps["Set the environment (both nodes)"]["code"] == (
            "export NCCL_IB_GID_INDEX=3\nexport VLLM_USE_V1=1")
        assert steps["Start the decode server (node 1)"]["code"].startswith("export VLLM_CUDAGRAPH_MODE=PIECEWISE\n\nvllm serve")
        assert steps["Start the prefill server (node 0)"]["code"].startswith("vllm serve")

    def test_the_servers_and_the_router_are_the_extracted_commands(self, mad_tree):
        steps = steps_for(mad_tree)
        assert "--data-parallel-address <DECODE_NODE_IP>" in steps["Start the decode server (node 1)"]["code"]
        assert "'{\"kv_connector\":\"MoRIIOConnector\",\"kv_role\":\"kv_producer\"}'" in steps["Start the prefill server (node 0)"]["code"]
        assert "vllm-router \\\n  --host 0.0.0.0 \\\n  --port 30000" in steps["Start the router (node 0)"]["code"]

    def test_the_benchmark_targets_the_routers_port_and_the_cards_combinations(self, mad_tree):
        code = steps_for(mad_tree)["Run the benchmark (node 0)"]["code"]
        assert "PORT=30000" in code and "MODEL=/models/DeepSeek-V3" in code
        assert "for combo in 1024/1024; do" in code
        assert "for con in 8 16 32 64 128 256 512; do" in code

    def test_an_address_in_an_export_is_a_quoted_placeholder(self):
        assert recipes._exports({"A": oob.DECODE_IP, "B": "x y"}) == 'export A="<DECODE_NODE_IP>"\nexport B=\'x y\''

    def test_a_nixl_page_names_nixl_and_its_known_issue(self, mad_tree):
        row = disagg_row(RUN_MORI="0", MODEL_NAME="gpt-oss-120b")
        row["oob"] = oob.extract_disagg([row], str(mad_tree), [], run=FakeRun())[row["name"]]
        steps = {s["title"]: s for s in recipes.oob_steps(row, "MI300X", "main", "ROCm/MAD")}
        assert "NixlConnector" in steps["Plan the two nodes"]["note"] and "all-reduce" in steps["Plan the two nodes"]["note"]
        assert "connectors/rixl.env" in steps["Start a container (both nodes)"]["note"]

    def test_the_page_offers_it_under_the_slurm_card(self, mad_tree):
        row = disagg_row()
        row["oob"] = oob.extract_disagg([row], str(mad_tree), [], run=FakeRun())[row["name"]]
        methods = recipes.recipe(row, "MI300X", "main", "ROCm/MAD")["slurm"]
        assert "oob" in methods


class TestBenchmarkDefaultsMatchTheScript:
    """The recipe's sweep is a copy of benchmark_xPyD.sh's defaults; this keeps them in step."""

    SCRIPT = os.path.join(REPO, "scripts", "vllm_dissag", "benchmark_xPyD.sh")

    def test_concurrency_combinations_and_warmup(self):
        text = open(self.SCRIPT).read()
        assert f'CON="${{BENCHMARK_CON:-{oob.BENCH_DEFAULTS["con"]}}}"' in text
        assert f'${{BENCHMARK_COMBINATIONS:-{oob.BENCH_DEFAULTS["combos"]}}}' in text
        w = oob.BENCH_DEFAULTS["warmup"]
        for var, key in (("WARMUP_CON", "con"), ("WARMUP_PROMPTS", "prompts"), ("WARMUP_ISL", "isl"), ("WARMUP_OSL", "osl")):
            assert f'{var}="${{{var}:-{w[key]}}}"' in text


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
class TestTheRealLauncher:
    """vllm_disagg.sh in DRY_RUN, for a real MoRI card: the output this dashboard parses."""

    def dry_run(self, rank):
        yaml = pytest.importorskip("yaml")  # the launcher parses models.yaml with it
        assert yaml
        d = os.path.join(REPO, "scripts", "vllm_dissag")
        env = {"PATH": os.environ["PATH"], "HOME": "/tmp", "NIXL_COOKBOOK_PATH": d, "DRY_RUN": "1",
               "PY_BOOT_DEPS": "off", "NODE_RANK": str(rank), "xP": "1", "yD": "1", "CONNECTOR": "moriio",
               "WIDE_EP": "1", "EP_BACKEND": "mori", "MODEL_NAME": "DeepSeek-V3", "MODEL_PATH": "/models/DeepSeek-V3",
               "MASTER_ADDR": oob.PREFILL_IP, "IPADDRS": f"{oob.PREFILL_IP},{oob.DECODE_IP}",
               "GPUS_PER_NODE": "8", "SLURM_JOB_ID": "t", "PROXY_TYPE": "vllm_router",
               **oob.connector_env(REPO, "moriio")}
        result = subprocess.run(["bash", "vllm_disagg.sh"], cwd=d, env=env, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr[-500:]
        return oob.parse_dry_run(result.stdout)

    def test_node_0_prints_the_prefill_server_and_the_router(self):
        blocks = self.dry_run(0)
        assert [b["role"] for b in blocks] == ["master", "proxy"]
        prefill, router = blocks
        assert prefill["argv"][:2] == ["vllm", "serve"] and "kv_producer" in " ".join(prefill["argv"])
        assert router["argv"][0] == "vllm-router" and "--vllm-pd-disaggregation" in router["argv"]
        assert prefill["env"]["VLLM_ALL2ALL_BACKEND"] == "mori"

    def test_a_nixl_tp_card_prints_each_node_by_its_placeholder(self):
        pytest.importorskip("yaml")
        d = os.path.join(REPO, "scripts", "vllm_dissag")
        out = {}
        for rank, ip in ((0, oob.PREFILL_IP), (1, oob.DECODE_IP)):
            env = {"PATH": os.environ["PATH"], "HOME": "/tmp", "NIXL_COOKBOOK_PATH": d, "DRY_RUN": "1",
                   "PY_BOOT_DEPS": "off", "NODE_RANK": str(rank), "xP": "1", "yD": "1", "CONNECTOR": "rixl",
                   "WIDE_EP": "0", "MODEL_NAME": "gpt-oss-120b", "MODEL_PATH": "/models/gpt-oss-120b",
                   "MASTER_ADDR": oob.PREFILL_IP, "IPADDRS": f"{oob.PREFILL_IP},{oob.DECODE_IP}",
                   "GPUS_PER_NODE": "8", "SLURM_JOB_ID": "t", "PROXY_TYPE": "vllm_router",
                   "DRY_RUN_HOST_IP": ip, **oob.connector_env(REPO, "rixl")}
            result = subprocess.run(["bash", "vllm_disagg.sh"], cwd=d, env=env, capture_output=True, text=True, timeout=120)
            assert result.returncode == 0, result.stderr[-500:]
            out[rank] = oob.parse_dry_run(result.stdout)
        prefill, router = out[0]
        (decode,) = out[1]
        assert prefill["env"]["VLLM_NIXL_SIDE_CHANNEL_HOST"] == oob.PREFILL_IP
        assert decode["env"]["VLLM_NIXL_SIDE_CHANNEL_HOST"] == oob.DECODE_IP
        assert f'"kv_ip": "{oob.DECODE_IP}"' in " ".join(decode["argv"])
        assert router["argv"][router["argv"].index("--prefill") + 1].startswith(f"http://{oob.PREFILL_IP}:")
        assert router["argv"][router["argv"].index("--decode") + 1].startswith(f"http://{oob.DECODE_IP}:")
        assert router["env"]["UCX_TLS"] == "tcp,self,shm"

    def test_node_1_prints_the_decode_server(self):
        (decode,) = self.dry_run(1)
        assert "kv_consumer" in " ".join(decode["argv"])
        assert decode["argv"][decode["argv"].index("--data-parallel-address") + 1] == oob.DECODE_IP


class TestArchitectures:
    """A two-node recipe is for the page's GPU architecture, not always gfx942."""

    def both(self, **env):
        row = disagg_row(**env)
        row["skus"] = ["MI300X", "MI325X", "MI350X", "MI355X"]
        return row

    def test_the_launcher_runs_once_per_architecture(self, mad_tree):
        run = FakeRun()
        found = oob.extract_disagg([self.both()], str(mad_tree), [], run=run)
        assert sorted(found["vllm_dissag/pyt_vllm_disagg_mori_deepseek-v3"]) == ["gfx942", "gfx950"]
        assert sorted({c["env"]["MAD_SYSTEM_GPU_ARCHITECTURE"] for c in run.calls}) == ["gfx942", "gfx950"]

    def test_the_container_gets_the_pages_gpu_architecture(self, mad_tree):
        found = oob.extract_disagg([self.both()], str(mad_tree), [], run=FakeRun())["vllm_dissag/pyt_vllm_disagg_mori_deepseek-v3"]
        assert found["gfx942"]["disagg"]["connector_env"]["MORI_GPU_ARCHS"] == "gfx942"
        assert found["gfx950"]["disagg"]["connector_env"]["MORI_GPU_ARCHS"] == "gfx950"
        assert found["gfx950"]["disagg"]["connector_env"]["MORI_IB_GID_INDEX"] == "1"  # fabric settings are not touched

    def test_a_card_named_for_one_architecture_is_that_architectures(self, mad_tree):
        row = self.both(MODEL_NAME="GLM-5.3-Flash-FP8-gfx942")
        assert oob.card_isas(row) == {"gfx942"}
        found = oob.extract_disagg([row], str(mad_tree), [], run=FakeRun())[row["name"]]
        assert list(found) == ["gfx942"]

    def test_a_dockerfile_named_for_one_architecture_is_too(self):
        row = disagg_row()
        row["run"]["dockerfile_path"] = "docker/vllm_disagg_gfx942_inference.dsv4.ubuntu.amd.Dockerfile"
        assert oob.card_isas(row) == {"gfx942"}
        assert oob.card_isas(disagg_row()) is None

    def test_only_a_bare_gfx_value_follows_the_architecture(self):
        env = {"MORI_GPU_ARCHS": "gfx942", "NOTE": "built for gfx942 first", "MORI_IB_GID_INDEX": "1"}
        assert oob.for_isa(env, "gfx950") == {"MORI_GPU_ARCHS": "gfx950", "NOTE": "built for gfx942 first", "MORI_IB_GID_INDEX": "1"}

    def test_the_slurm_page_exports_the_gpu_architecture(self):
        row = self.both()
        row["nodes"] = 2
        row["run"].update({"multiple_results": "", "build_args": {}, "context": "./docker"})
        code = recipes.slurm_steps(row, "MI355X", "main", "ROCm/MAD")[2]["code"]
        assert "export MORI_GPU_ARCHS=gfx950" in code
        assert "export MORI_GPU_ARCHS=gfx942" in recipes.slurm_steps(row, "MI300X", "main", "ROCm/MAD")[2]["code"]


class TestRepositoryIsArchitectureAware:
    """The Dockerfiles and the registry say what MAD builds and runs for each architecture."""

    DOCKER = os.path.join(REPO, "docker")

    @pytest.mark.parametrize("name", ["vllm_disagg_inference.ubuntu.amd.Dockerfile",
                                      "vllm_disagg_inference.glmv5.1.ubuntu.amd.Dockerfile"])
    def test_the_shared_vllm_disagg_dockerfiles_build_for_the_requested_architecture(self, name):
        text = open(os.path.join(self.DOCKER, name)).read()
        assert "ARG MAD_SYSTEM_GPU_ARCHITECTURE\n" in text
        for var in ("GFX_COMPILATION_ARCH", "PYTORCH_ROCM_ARCH"):
            assert f'ARG {var}="${{MAD_SYSTEM_GPU_ARCHITECTURE:-gfx942}}"' in text
        assert "ENV MORI_GPU_ARCHS=${MAD_SYSTEM_GPU_ARCHITECTURE:-gfx942}" in text
        assert "ENV MORI_GPU_ARCHS=gfx942" not in text

    def test_a_card_named_for_an_architecture_skips_the_others(self):
        import json
        for registry in ("vllm_dissag", "sglang_disagg"):
            for card in json.load(open(os.path.join(REPO, "scripts", registry, "models.json"))):
                named = set(oob.GFX.findall(card["name"]))
                if named:
                    skipped = set(card.get("skip_gpu_arch", "").replace(",", " ").split())
                    assert "gfx950" in skipped or named == {"gfx950"}, card["name"]
