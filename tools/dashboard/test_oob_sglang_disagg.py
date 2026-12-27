"""Tests for the two-node sglang_disagg out-of-box recipe: commands from the launcher's DRY_RUN
(sglang_disagg_mori_io_ep.sh), laid out by recipes.sglang_disagg_oob_steps."""
import os
import shutil
import subprocess

import pytest

import oob
import recipes
from test_oob_recipes import vllm_row

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(REPO, "scripts", "sglang_disagg")

NODE0 = """\
===DRYRUN backend=sglang log_prefix=prefill role=master NODE_RANK=0===
python3 -m sglang.launch_server --model-path /models/Qwen3-32B --disaggregation-mode prefill --host PREFILL_NODE_IP --port 3000 --tp-size 8 --disable-cuda-graph
===END===
===DRYENV log_prefix=prefill===
NCCL_IB_HCA=mlx5_1
SGLANG_USE_AITER=1
GPUS_PER_NODE=8
===ENDENV===
===DRYRUN backend=sglang log_prefix=router role=proxy NODE_RANK=0===
python3 -m sglang_router.launch_router --pd-disaggregation --prefill http://PREFILL_NODE_IP:3000 --decode http://DECODE_NODE_IP:3000 --host 0.0.0.0 --port 2322
===END===
===DRYENV log_prefix=router===
SGLANG_USE_AITER=1
===ENDENV===
"""
NODE1 = """\
===DRYRUN backend=sglang log_prefix=decode role=master NODE_RANK=1===
python3 -m sglang.launch_server --model-path /models/Qwen3-32B --disaggregation-mode decode --host DECODE_NODE_IP --port 3000 --tp-size 8 --cuda-graph-bs $(seq 1 512)
===END===
===DRYENV log_prefix=decode===
NCCL_IB_HCA=mlx5_1
SGLANG_USE_AITER=1
SGLANG_MORI_FP8_DISP=True
===ENDENV===
"""


def sglang_row(**env):
    row = vllm_row(with_oob=False)
    row["name"] = "sglang_disagg/pyt_sglang_disagg_mori_io_qwen3-32b"
    row["registry"] = "sglang_disagg"
    row["skus"] = ["MI300X"]
    row["run"].update({
        "launcher": "slurm_multi", "args": "-N 2 -n 2",
        "dockerfile_path": "docker/sglang_disagg_inference.ubuntu.amd.Dockerfile",
        "env_vars": {"MODEL_NAME": "Qwen3-32B", "xP": "1", "yD": "1", "DP_MODE": "0", "RUN_MORI": "1",
                     "USE_CX7_NICS": "0", "BENCHMARK_COMBINATIONS": "1024/1024", **env},
    })
    return row


@pytest.fixture
def mad_tree(tmp_path):
    d = tmp_path / "scripts" / "sglang_disagg"
    d.mkdir(parents=True)
    (d / "sglang_disagg_mori_io_ep.sh").write_text("# prints ===DRYENV blocks\n")
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "sglang_disagg_inference.ubuntu.amd.Dockerfile").write_text("FROM base\n")
    return tmp_path


class FakeRun:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, cwd, env):
        self.calls.append({"argv": argv, "cwd": cwd, "env": env})
        return subprocess.CompletedProcess(argv, 0, stdout=NODE0 if env["NODE_RANK"] == "0" else NODE1, stderr="")


def row_with_oob(mad_tree, **env):
    row = sglang_row(**env)
    row["oob"] = oob.extract_disagg([row], str(mad_tree), [], run=FakeRun())[row["name"]]
    return row


class TestMode:
    def test_mori_and_mooncake_cards(self, mad_tree):
        assert oob.disagg_mode(sglang_row(), str(mad_tree)) == {"family": "sglang", "connector": "mori", "dp_mode": "0"}
        mode = oob.disagg_mode(sglang_row(RUN_MORI="0", DP_MODE="1"), str(mad_tree))
        assert mode["connector"] == "mooncake" and mode["dp_mode"] == "1"

    @pytest.mark.parametrize("env", [{"xP": "2"}, {"yD": "2"}, {"BENCHMARK_SCRIPT": "agentic"}])
    def test_other_cards_have_none(self, mad_tree, env):
        assert not oob.disagg_mode(sglang_row(**env), str(mad_tree))

    def test_a_launcher_without_dry_run_has_none(self, mad_tree):
        (mad_tree / "scripts" / "sglang_disagg" / "sglang_disagg_mori_io_ep.sh").write_text("# older\n")
        assert not oob.disagg_mode(sglang_row(), str(mad_tree))


class TestExtract:
    def test_runs_the_launcher_once_per_node(self, mad_tree):
        run = FakeRun()
        oob.extract_disagg([sglang_row(RUN_MORI="0")], str(mad_tree), [], run=run)
        assert [c["env"]["NODE_RANK"] for c in run.calls] == ["0", "1"]
        env = run.calls[0]["env"]
        assert env["DRY_RUN"] == "1" and env["KV_TRANSFER_BACKEND"] == "mooncake"
        assert [c["env"]["DRY_RUN_HOST_IP"] for c in run.calls] == [oob.PREFILL_IP, oob.DECODE_IP]
        assert env["USE_CX7_NICS"] == "0" and env["MODEL_PATH"] == "/models/Qwen3-32B"

    def test_a_mori_card_sets_no_transfer_backend(self, mad_tree):
        run = FakeRun()
        oob.extract_disagg([sglang_row()], str(mad_tree), [], run=run)
        assert "KV_TRANSFER_BACKEND" not in run.calls[0]["env"]

    def test_commands_are_split_on_whitespace_only(self, mad_tree):
        d = row_with_oob(mad_tree)["oob"]["gfx942"]["disagg"]
        assert d["family"] == "sglang" and d["decode"]["argv"][-4:] == ["--cuda-graph-bs", "$(seq", "1", "512)"]
        assert d["router"][:3] == ["python3", "-m", "sglang_router.launch_router"]
        # the launcher's own variables are not in the environment a person sets
        assert "GPUS_PER_NODE" not in d["prefill"]["env"] and d["prefill"]["env"]["GLOO_SOCKET_IFNAME"] == "eth0"

    def test_a_failed_dry_run_warns(self, mad_tree):
        warnings = []
        bad = lambda argv, cwd, env: subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom")
        assert oob.extract_disagg([sglang_row()], str(mad_tree), warnings, run=bad) == {}
        assert "DRY_RUN failed" in warnings[0]


class TestSteps:
    def steps(self, mad_tree, **env):
        return {s["title"]: s for s in recipes.oob_steps(row_with_oob(mad_tree, **env), "MI300X", "main", "ROCm/MAD")}

    def test_the_order_is_the_order_a_person_runs_them(self, mad_tree):
        assert list(self.steps(mad_tree)) == [
            "Plan the two nodes", "Get MAD", "Dockerfile", "Build the image (both nodes)",
            "Start a container (both nodes)", "Set the environment (both nodes)",
            "Start the decode server (node 1)", "Start the prefill server (node 0)",
            "Start the router (node 0)", "Run the benchmark (node 0)"]

    def test_addresses_are_placeholders(self, mad_tree):
        text = "\n".join(s["code"] for s in self.steps(mad_tree).values())
        assert "--host <DECODE_NODE_IP>" in text and "--prefill http://<PREFILL_NODE_IP>:3000" in text
        assert "PREFILL_NODE_IP" not in text.replace("<PREFILL_NODE_IP>", "")
        assert "DECODE_NODE_IP" not in text.replace("<DECODE_NODE_IP>", "")

    def test_the_seq_expression_survives_layout(self, mad_tree):
        assert "  --cuda-graph-bs $(seq 1 512)" in self.steps(mad_tree)["Start the decode server (node 1)"]["code"]

    def test_the_environment_is_shared_and_a_role_adds_its_own(self, mad_tree):
        steps = self.steps(mad_tree)
        env = steps["Set the environment (both nodes)"]["code"]
        assert "export NCCL_IB_HCA=mlx5_1" in env and "cd /sgl-workspace/sglang" in env
        assert steps["Start the decode server (node 1)"]["code"].startswith("export SGLANG_MORI_FP8_DISP=True\n\npython3 -m sglang.launch_server")
        assert steps["Start the prefill server (node 0)"]["code"].startswith("python3 -m sglang.launch_server")

    def test_the_benchmark_targets_the_router_port_and_the_cards_combinations(self, mad_tree):
        code = self.steps(mad_tree)["Run the benchmark (node 0)"]["code"]
        assert "PORT=2322" in code and "MODEL=/models/Qwen3-32B" in code
        assert "for combo in 1024/1024; do" in code and "--pd-separated" in code
        assert "--max-concurrency 512 --num-prompt 1024" in code

    def test_the_backend_is_named(self, mad_tree):
        assert "MoRI IO transfer backend" in self.steps(mad_tree)["Plan the two nodes"]["note"]
        assert "Mooncake transfer backend" in self.steps(mad_tree, RUN_MORI="0")["Plan the two nodes"]["note"]


class TestBenchmarkDefaultsMatchTheScript:
    def test_sweep_and_warmup(self):
        text = open(os.path.join(SCRIPT, "benchmark_xPyD.sh")).read()
        assert f'CON="{oob.SGLANG_BENCH_DEFAULTS["con"]}"' in text
        assert f'${{BENCHMARK_COMBINATIONS:-{oob.SGLANG_BENCH_DEFAULTS["combos"]}}}' in text
        w = oob.SGLANG_BENCH_DEFAULTS["warmup"]
        assert f"--random-input {w['isl']}" in text and f"--random-output {w['osl']}" in text
        assert f"--max-concurrency {w['con']}" in text and f"--num-prompt {w['prompts']}" in text
        assert text.count("--random-range-ratio 1.0") == 2 and text.count("--pd-separated") == 2


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
class TestTheRealLauncher:
    """sglang_disagg_mori_io_ep.sh in DRY_RUN: the output this dashboard parses."""

    def dry_run(self, rank, dp_mode="0", backend=None):
        pytest.importorskip("yaml")
        env = {"PATH": os.environ["PATH"], "HOME": "/tmp", "MOONCAKE_COOKBOOK_PATH": SCRIPT, "DRY_RUN": "1",
               "NODE_RANK": str(rank), "xP": "1", "yD": "1", "DP_MODE": dp_mode, "MODEL_NAME": "DeepSeek-V3",
               "MODEL_PATH": "/models/DeepSeek-V3", "MASTER_ADDR": oob.PREFILL_IP,
               "IPADDRS": f"{oob.PREFILL_IP},{oob.DECODE_IP}", "SLURM_JOB_ID": "t", "USE_CX7_NICS": "0",
               "GLOO_SOCKET_IFNAME": "eth0", "DRY_RUN_HOST_IP": oob.PREFILL_IP if rank == 0 else oob.DECODE_IP,
               **({"KV_TRANSFER_BACKEND": backend} if backend else {})}
        result = subprocess.run(["bash", "sglang_disagg_mori_io_ep.sh"], cwd=SCRIPT, env=env,
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr[-500:]
        return oob.parse_dry_run(result.stdout)

    def test_node_0_prints_the_prefill_server_and_the_router(self):
        prefill, router = self.dry_run(0)
        line = " ".join(prefill["argv"])
        assert "--disaggregation-mode prefill" in line and f"--host {oob.PREFILL_IP}" in line
        assert "--disaggregation-transfer-backend mori" in line
        assert f"--prefill http://{oob.PREFILL_IP}:3000" in " ".join(router["argv"])
        assert prefill["env"]["SGLANG_USE_AITER"] == "1"

    def test_node_1_prints_the_decode_server_with_dp_attention(self):
        (decode,) = self.dry_run(1, dp_mode="1")
        line = " ".join(decode["argv"])
        assert "--disaggregation-mode decode" in line and "--dp-size 8" in line
        assert f"--dist-init-addr {oob.DECODE_IP}:5757" in line

    def test_mooncake_changes_only_the_transfer_backend(self):
        assert "--disaggregation-transfer-backend mooncake" in " ".join(self.dry_run(0, backend="mooncake")[0]["argv"])


SGLANG_DOCKERFILE = "ARG BASE_DOCKER=lmsysorg/sglang:v0.5.12.post1-rocm720-mi30x\nFROM $BASE_DOCKER\n"


class TestArchitectures:
    def test_the_base_image_follows_the_gpu_family(self):
        assert oob.arch_build_args(SGLANG_DOCKERFILE, "gfx950") == {"BASE_DOCKER": "lmsysorg/sglang:v0.5.12.post1-rocm720-mi35x"}
        assert oob.arch_build_args(SGLANG_DOCKERFILE, "gfx942") == {}  # the default is already gfx942's
        assert oob.arch_build_args("FROM ubuntu\n", "gfx950") == {}

    def test_it_is_applied_to_sglang_disagg_only(self, mad_tree):
        row = sglang_row()
        (mad_tree / "docker" / "sglang_disagg_inference.ubuntu.amd.Dockerfile").write_text(SGLANG_DOCKERFILE)
        assert list(oob._row_arch_build_args(row, str(mad_tree))) == ["gfx950"]
        row["registry"] = "sglang"  # pyt_sglang names its base for the GPU on purpose: no guessing
        assert oob._row_arch_build_args(row, str(mad_tree)) == {}

    def test_the_recipes_build_the_gpus_base_image(self, mad_tree):
        (mad_tree / "docker" / "sglang_disagg_inference.ubuntu.amd.Dockerfile").write_text(SGLANG_DOCKERFILE)
        row = sglang_row()
        row["skus"] = ["MI300X", "MI355X"]
        row["nodes"] = 2
        row["run"].update({"multiple_results": "", "build_args": {}, "context": "./docker"})
        oob.attach([row], str(mad_tree), [], run=FakeRun())
        steps = {s["title"]: s for s in recipes.oob_steps(row, "MI355X", "main", "ROCm/MAD")}
        build = steps["Build the image (both nodes)"]
        assert "--build-arg MAD_SYSTEM_GPU_ARCHITECTURE=gfx950" in build["code"]
        assert "--build-arg BASE_DOCKER=lmsysorg/sglang:v0.5.12.post1-rocm720-mi35x" in build["code"]
        assert "mi35x base image for gfx950" in build["note"]
        gfx942 = {s["title"]: s for s in recipes.oob_steps(row, "MI300X", "main", "ROCm/MAD")}["Build the image (both nodes)"]
        assert "BASE_DOCKER" not in gfx942["code"]
        assert '"docker_build_arg": {"BASE_DOCKER"' in recipes.madengine_steps(row, "MI355X", "main", "ROCm/MAD")[1]["code"]
        assert "docker_build_arg" not in recipes.madengine_steps(row, "MI300X", "main", "ROCm/MAD")[1]["code"]
