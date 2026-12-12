"""Tests for oob.py: the commands behind a model's out-of-box recipe.

The commands come from two dry runs that start nothing: ``madengine build/run --dry-run``
(the docker build and docker run) and ``run_vllm.py --recipe`` (``vllm serve`` and
``vllm bench serve``). The tests stand a fake in for both tools.
"""
import ast
import json
import os
import subprocess

import pytest

import oob

BUILD_COMMAND = (
    "docker build  --network=host -t ci-vllm_pyt_vllm_qwen3-next_pyt_vllm.ubuntu.amd "
    "--pull -f docker/pyt_vllm.ubuntu.amd.Dockerfile  ./docker"
)
RUN_COMMAND = (
    "docker run -t -d --network host -u root --group-add video --cap-add=SYS_PTRACE "
    "--security-opt seccomp=unconfined --security-opt apparmor=unconfined --ipc=host "
    "--env MAD_MODEL_NAME='vllm/pyt_vllm_qwen3-next' --env JENKINS_BUILD_NUMBER='0' "
    "--device=/dev/kfd --device=/dev/dri/renderD128 --device=/dev/dri/renderD129 "
    "--env MAD_DATANAME=huggingface --env MAD_GPU_VENDOR=AMD "
    "--env MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 "
    "--env MAD_MULTI_NODE_RUNNER='torchrun --standalone --nproc_per_node=8'   "
    "-v /home/ci/MAD:/myworkspace/ --label madengine.session=e1c52e689b36 "
    "--workdir /myworkspace/ --name container_ci-vllm_pyt_vllm_qwen3-next_pyt_vllm.ubuntu.amd "
    "ci-vllm_pyt_vllm_qwen3-next_pyt_vllm.ubuntu.amd "
    "sh -c 'while [ -f /myworkspace/.hb ]; do sleep 5; done' "
)
BUILT_IMAGE = "ci-vllm_pyt_vllm_qwen3-next_pyt_vllm.ubuntu.amd"
DOCKERFILE = """# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
###############################################################################
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
#
#################################################################################
ARG BASE_DOCKER=vllm/vllm-openai-rocm:v0.33.0
FROM $BASE_DOCKER
ENTRYPOINT [""]
"""


class TestParseCardArgs:
    def test_reads_model_and_config(self):
        args = "--model_repo Qwen/Qwen3-Next --config configs/extended.yaml"
        assert oob.parse_card_args(args) == {
            "model_repo": "Qwen/Qwen3-Next",
            "config": "configs/extended.yaml",
        }

    def test_extra_flags_are_ignored(self):
        got = oob.parse_card_args("--model_repo M --config c.yaml --no-warmup --dcp 2")
        assert got == {"model_repo": "M", "config": "c.yaml"}


class TestInferBenchmark:
    """run.sh picks the benchmark from the card's name; the recipe must pick the same one."""

    @pytest.mark.parametrize(
        "name, benchmark",
        [
            ("vllm/pyt_vllm_qwen3-next-80b-a3b_fp8", "all"),
            ("vllm/pyt_vllm_llama-3.1-8b-perf", "serving"),
            ("vllm/pyt_vllm_llama-3.1-8b-accuracy", None),
            ("vllm/pyt_vllm_agentic_llama", None),
            ("vllm/pyt_vllm_agentx_llama", None),
        ],
    )
    def test_follows_run_sh(self, name, benchmark):
        assert oob.infer_benchmark(name) == benchmark


class TestHardwareContext:
    def test_describes_a_node_without_probing_it(self):
        ctx = oob.hardware_context("gfx950", "MI355X")
        assert ctx["gpu_vendor"] == "AMD"
        assert ctx["docker_env_vars"]["MAD_SYSTEM_GPU_ARCHITECTURE"] == "gfx950"
        assert ctx["docker_env_vars"]["MAD_SYSTEM_GPU_PRODUCT_NAME"] == "MI355X"
        assert ctx["docker_gpus"] == "0-7"

    def test_is_a_python_literal_madengine_can_parse(self):
        ctx = oob.hardware_context("gfx942", "MI300X")
        assert ast.literal_eval(repr(ctx)) == ctx


class TestOptionGroups:
    def test_an_option_keeps_its_value(self):
        assert oob.option_groups(["--model", "m", "--ignore-eos", "-tp", "4"]) == [
            ["--model", "m"],
            ["--ignore-eos"],
            ["-tp", "4"],
        ]

    def test_format_command_puts_one_option_per_line(self):
        cmd = "VLLM_X=1 vllm serve org/m --dtype auto -tp 1   --kv-cache-dtype fp8"
        assert oob.format_command(cmd) == (
            "VLLM_X=1 vllm serve org/m \\\n"
            "  --dtype auto \\\n"
            "  -tp 1 \\\n"
            "  --kv-cache-dtype fp8"
        )

    def test_format_command_quotes_what_needs_it(self):
        out = oob.format_command("tool --note 'a b'")
        assert out == "tool \\\n  --note 'a b'"

    def test_a_command_without_options_is_one_line(self):
        assert oob.format_command("echo hi") == "echo hi"


class TestBuildCommand:
    def test_uses_the_dashboard_image_name(self):
        out = oob.build_command(BUILD_COMMAND, BUILT_IMAGE, "mad/qwen3-next")
        assert out == (
            "docker build \\\n"
            "  --network=host \\\n"
            "  -t mad/qwen3-next \\\n"
            "  --pull \\\n"
            "  -f docker/pyt_vllm.ubuntu.amd.Dockerfile \\\n"
            "  ./docker"
        )

    def test_keeps_build_args(self):
        raw = "docker build -t ci-x --build-arg A=1 -f d.Dockerfile ./ctx"
        out = oob.build_command(raw, "ci-x", "mad/x")
        assert "  --build-arg A=1 \\\n" in out
        assert out.endswith("  ./ctx")


class TestRunOptions:
    def options(self):
        return oob.run_options(RUN_COMMAND, BUILT_IMAGE)

    def test_keeps_what_the_container_needs_to_see_the_gpus(self):
        assert self.options() == [
            "--network host",
            "-u root",
            "--group-add video",
            "--cap-add=SYS_PTRACE",
            "--security-opt seccomp=unconfined",
            "--security-opt apparmor=unconfined",
            "--ipc=host",
            "--env MAD_MODEL_NAME=vllm/pyt_vllm_qwen3-next",
            "--device=/dev/kfd",
            "--device=/dev/dri",
            "--env MAD_DATANAME=huggingface",
            "--env MAD_GPU_VENDOR=AMD",
            "--env MAD_SYSTEM_GPU_ARCHITECTURE=gfx942",
            "--env 'MAD_MULTI_NODE_RUNNER=torchrun --standalone --nproc_per_node=8'",
        ]

    def test_drops_madengine_bookkeeping(self):
        text = " ".join(self.options())
        for gone in ("JENKINS", "--label", "--name", "--workdir", "myworkspace", "-d", "renderD"):
            assert gone not in text.replace("--device", "")

    def test_keeps_the_environment_the_model_reads(self):
        options = self.options()
        assert "--env MAD_SYSTEM_GPU_ARCHITECTURE=gfx942" in options
        assert "--env MAD_MODEL_NAME=vllm/pyt_vllm_qwen3-next" in options
        assert "--env 'MAD_MULTI_NODE_RUNNER=torchrun --standalone --nproc_per_node=8'" in options

    def test_does_not_record_the_token(self):
        raw = RUN_COMMAND.replace("--ipc=host", "--ipc=host --env MAD_SECRETS_HFTOKEN=***REDACTED***")
        assert not any("SECRETS" in o for o in oob.run_options(raw, BUILT_IMAGE))

    def test_keeps_other_environment_and_mounts(self):
        raw = RUN_COMMAND.replace("--ipc=host", "--ipc=host --env HF_HUB_OFFLINE=1 -v /data:/data")
        got = oob.run_options(raw, BUILT_IMAGE)
        assert "--env HF_HUB_OFFLINE=1" in got
        assert "-v /data:/data" in got

    def test_stops_at_the_image(self):
        assert "sh" not in self.options()
        assert not any("while" in o for o in self.options())


def make_row(name="vllm/pyt_vllm_qwen3-next", skus=("MI300X", "MI350X"), **over):
    row = {
        "name": name,
        "registry": "vllm",
        "skus": list(skus),
        "deployment": {"scheduler": "local", "status": "registered", "k8s": "", "switch": ""},
        "run": {
            "launcher": "",
            "scripts": "scripts/vllm/run.sh",
            "args": "--model_repo Qwen/Qwen3-Next --config configs/extended.yaml",
            "dockerfile_path": "docker/pyt_vllm.ubuntu.amd.Dockerfile",
        },
    }
    row.update(over)
    return row


def slurm_row(name):
    row = make_row(name)
    row["run"]["launcher"] = "slurm_multi"
    return row


@pytest.fixture
def mad_tree(tmp_path):
    (tmp_path / "scripts" / "vllm" / "configs").mkdir(parents=True)
    (tmp_path / "scripts" / "vllm" / "run_vllm.py").write_text("# stands in for the real one: --recipe\n")
    (tmp_path / "scripts" / "vllm" / "configs" / "extended.yaml").write_text("")
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker" / "pyt_vllm.ubuntu.amd.Dockerfile").write_text(DOCKERFILE)
    return tmp_path


class TestSingleNode:
    """Any model whose madengine run is one container on one node gets an OOB recipe."""

    def test_a_local_card_of_any_registry_is_in(self):
        assert oob.single_node(make_row(registry="sglang", name="sglang/pyt_sglang_x"))

    def test_a_slurm_multi_card_is_out(self):
        row = make_row()
        row["run"]["launcher"] = "slurm_multi"
        assert not oob.single_node(row)

    def test_a_slurm_scheduled_card_is_out(self):
        row = make_row()
        row["deployment"]["scheduler"] = "slurm"
        assert not oob.single_node(row)


class TestServingMode:
    """Cards whose server and benchmark commands come from run_vllm.py --recipe."""

    def test_a_vllm_card_with_a_recipe_mode(self, mad_tree):
        assert oob.serving_mode(make_row(), str(mad_tree))

    def atom_vllm_row(self, tree):
        (tree / "scripts" / "atom_vllm").mkdir()
        (tree / "scripts" / "atom_vllm" / "run_vllm.py").write_text("# --recipe\n")
        row = make_row(name="atom_vllm/pyt_atom_vllm_x", registry="atom_vllm")
        row["run"]["scripts"] = "scripts/atom_vllm/run.sh"
        return row

    def test_an_atom_vllm_card_with_a_recipe_mode(self, mad_tree):
        assert oob.serving_mode(self.atom_vllm_row(mad_tree), str(mad_tree))

    def test_an_atom_vllm_card_needs_its_own_recipe_mode(self, mad_tree):
        row = self.atom_vllm_row(mad_tree)
        (mad_tree / "scripts" / "atom_vllm" / "run_vllm.py").write_text("print('old')\n")
        assert not oob.serving_mode(row, str(mad_tree))

    def test_a_sglang_card_runs_its_own_runner(self, mad_tree):
        (mad_tree / "scripts" / "sglang").mkdir()
        (mad_tree / "scripts" / "sglang" / "run_sglang.py").write_text("# --recipe\n")
        row = make_row(name="sglang/pyt_sglang_x", registry="sglang")
        row["run"]["scripts"] = "scripts/sglang/run.sh"
        assert oob.serving_mode(row, str(mad_tree))
        row["run"]["scripts"] = "scripts/sglang/run_kimi_k3.sh"  # a card with its own script has no recipe mode
        assert not oob.serving_mode(row, str(mad_tree))

    def test_other_registries_have_no_serving_mode(self, mad_tree):
        assert not oob.serving_mode(make_row(registry="sglang_disagg"), str(mad_tree))

    def test_a_tree_without_recipe_mode_has_none(self, tmp_path):
        assert not oob.serving_mode(make_row(), str(tmp_path))

    def test_a_tree_whose_run_vllm_predates_recipe_mode_has_none(self, mad_tree):
        (mad_tree / "scripts" / "vllm" / "run_vllm.py").write_text("print('no recipe flag here')\n")
        assert not oob.serving_mode(make_row(), str(mad_tree))

    def test_accuracy_cards_have_none(self, mad_tree):
        assert not oob.serving_mode(make_row(name="vllm/pyt_vllm_x-accuracy"), str(mad_tree))

    def test_a_card_without_a_model_has_none(self, mad_tree):
        row = make_row()
        row["run"]["args"] = "--config configs/extended.yaml"
        assert not oob.serving_mode(row, str(mad_tree))

SERVE_ENTRY = {
    "model": "Qwen/Qwen3-Next",
    "benchmark": "serving",
    "supported": True,
    "server_cmd": "VLLM_ROCM_USE_AITER=1 vllm serve Qwen/Qwen3-Next -tp 1",
    "bench_cmd": "vllm bench serve --model Qwen/Qwen3-Next --max-concurrency 1",
    "result_filename": "Qwen3-Next_serving_1_1024_1024_10_1.json",
}


def image_of(tag):
    """madengine's image name for a card: no slashes."""
    return "ci-" + tag.replace("/", "_")


class FakeTools:
    """Stands in for run_vllm.py --recipe and madengine build/run --dry-run."""

    def __init__(self, recipe=None, vllm_fails=False, madengine_fails=False):
        self.recipe = [SERVE_ENTRY] if recipe is None else recipe
        self.vllm_fails = vllm_fails
        self.madengine_fails = madengine_fails
        self.calls = []

    def __call__(self, argv, cwd=None, env=None):
        self.calls.append({"argv": argv, "cwd": cwd, "env": env})
        if "run_vllm.py" in argv:
            if self.vllm_fails:
                return subprocess.CompletedProcess(argv, 1, "", "boom")
            with open(argv[argv.index("--recipe") + 1], "w") as f:
                json.dump(self.recipe, f)
            return subprocess.CompletedProcess(argv, 0, "", "")
        if self.madengine_fails:
            return subprocess.CompletedProcess(argv, 2, "", "no such option: --dry-run")
        verb = argv[argv.index("-c") + 2]
        if verb == "build":
            tags = [argv[i + 1] for i, a in enumerate(argv) if a == "--tags"]
            images = {
                image_of(t): {
                    "model": t,
                    "docker_image": image_of(t),
                    "build_command": BUILD_COMMAND.replace(BUILT_IMAGE, image_of(t)),
                }
                for t in tags
            }
            with open(argv[argv.index("--manifest-output") + 1], "w") as f:
                json.dump({"built_images": images, "dry_run": True}, f)
        else:
            path = argv[argv.index("--manifest-file") + 1]
            with open(path) as f:
                manifest = json.load(f)
            for key, image in manifest["built_images"].items():
                image["run_command"] = RUN_COMMAND.replace(BUILT_IMAGE, key)
            with open(path, "w") as f:
                json.dump(manifest, f)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def vllm_calls(self):
        return [c for c in self.calls if "run_vllm.py" in c["argv"]]

    def madengine_calls(self, verb):
        return [c for c in self.calls if "-c" in c["argv"] and c["argv"][c["argv"].index("-c") + 2] == verb]


class TestExtract:
    def test_one_entry_per_isa_the_row_covers(self, mad_tree):
        warnings = []
        got = oob.extract([make_row()], str(mad_tree), warnings, run=FakeTools())
        assert sorted(got["vllm/pyt_vllm_qwen3-next"]) == ["gfx942", "gfx950"]
        assert warnings == []

    def test_entry_holds_every_command(self, mad_tree):
        got = oob.extract([make_row()], str(mad_tree), [], run=FakeTools())
        entry = got["vllm/pyt_vllm_qwen3-next"]["gfx942"]
        assert entry["dockerfile_path"] == "docker/pyt_vllm.ubuntu.amd.Dockerfile"
        assert "MIT License" not in entry["dockerfile"]
        assert "ARG BASE_DOCKER=vllm/vllm-openai-rocm:v0.33.0" in entry["dockerfile"]
        assert entry["built_image"] == image_of("vllm/pyt_vllm_qwen3-next")
        assert entry["build_command"] == BUILD_COMMAND.replace(BUILT_IMAGE, entry["built_image"])
        assert "--device=/dev/dri" in entry["run_options"]
        assert entry["server_cmd"] == SERVE_ENTRY["server_cmd"]
        assert entry["bench_cmds"] == [SERVE_ENTRY["bench_cmd"]]
        assert entry["result_filenames"] == [SERVE_ENTRY["result_filename"]]
        assert entry["omitted"] == 0

    def test_the_entry_is_plain_json(self, mad_tree):
        got = oob.extract([make_row()], str(mad_tree), [], run=FakeTools())
        assert json.loads(json.dumps(got)) == got

    def test_nothing_in_the_entry_names_the_build_host(self, mad_tree):
        got = oob.extract([make_row()], str(mad_tree), [], run=FakeTools())
        assert "/home/ci" not in json.dumps(got)

    def test_run_vllm_runs_in_its_directory_for_the_isa(self, mad_tree):
        tools = FakeTools()
        oob.extract([make_row()], str(mad_tree), [], run=tools)
        by_isa = {c["env"]["MAD_SYSTEM_GPU_ARCHITECTURE"]: c for c in tools.vllm_calls()}
        assert sorted(by_isa) == ["gfx942", "gfx950"]
        call = by_isa["gfx942"]
        assert call["cwd"] == str(mad_tree / "scripts" / "vllm")
        argv = call["argv"]
        assert argv[argv.index("--config") + 1] == "configs/extended.yaml"
        assert argv[argv.index("--model") + 1] == "Qwen/Qwen3-Next"
        assert argv[argv.index("--benchmark") + 1] == "all"
        assert "--warmup" in argv  # run.sh warms up unless the card says --no-warmup

    def test_madengine_is_asked_once_per_isa_for_all_cards(self, mad_tree):
        tools = FakeTools()
        rows = [make_row("vllm/a"), make_row("vllm/b")]
        got = oob.extract(rows, str(mad_tree), [], run=tools)
        assert len(tools.madengine_calls("build")) == 2
        assert len(tools.madengine_calls("run")) == 2
        tags = [a for a in tools.madengine_calls("build")[0]["argv"] if a.startswith("vllm/")]
        assert tags == ["vllm/a", "vllm/b"]
        assert got["vllm/a"]["gfx942"]["built_image"] != got["vllm/b"]["gfx942"]["built_image"]

    def test_madengine_runs_in_the_mad_tree_with_the_isa_context(self, mad_tree):
        tools = FakeTools()
        oob.extract([make_row()], str(mad_tree), [], run=tools)
        calls = tools.madengine_calls("build")
        assert {c["cwd"] for c in calls} == {str(mad_tree)}
        contexts = []
        for call in calls:
            argv = call["argv"]
            ctx = ast.literal_eval(argv[argv.index("--additional-context") + 1])
            contexts.append(ctx["docker_env_vars"]["MAD_SYSTEM_GPU_ARCHITECTURE"])
            assert "--dry-run" in argv
        assert sorted(contexts) == ["gfx942", "gfx950"]

    def test_a_card_that_opts_out_does_not_warm_up(self, mad_tree):
        row = make_row()
        row["run"]["args"] += " --no-warmup"
        tools = FakeTools()

        oob.extract([row], str(mad_tree), [], run=tools)

        assert "--warmup" not in tools.vllm_calls()[0]["argv"]

    def test_warmup_commands_stay_with_their_benchmarks(self, mad_tree):
        first = {**SERVE_ENTRY, "warmup_cmd": "python3 -c 'print(1)'"}
        second = {
            **first,
            "bench_cmd": "vllm bench serve --max-concurrency 8",
            "warmup_cmd": "python3 -c 'print(8)'",
            "result_filename": "b.json",
        }

        got = oob.extract([make_row()], str(mad_tree), [], run=FakeTools(recipe=[first, second]))

        recorded = got["vllm/pyt_vllm_qwen3-next"]["gfx942"]
        assert recorded["warmup_cmds"] == [first["warmup_cmd"], second["warmup_cmd"]]
        assert recorded["bench_cmds"] == [first["bench_cmd"], second["bench_cmd"]]

    def test_the_mad_tree_stays_clean(self, mad_tree):
        before = sorted(p.relative_to(mad_tree).as_posix() for p in mad_tree.rglob("*"))
        oob.extract([make_row()], str(mad_tree), [], run=FakeTools())
        after = sorted(p.relative_to(mad_tree).as_posix() for p in mad_tree.rglob("*"))
        assert after == before

    def test_slurm_multi_rows_are_skipped_without_calls(self, mad_tree):
        tools = FakeTools()
        row = make_row(registry="sglang")
        row["run"]["launcher"] = "slurm_multi"
        got = oob.extract([row], str(mad_tree), [], run=tools)
        assert got == {}
        assert tools.calls == []

    def test_a_model_without_recipe_mode_gets_the_container_only(self, mad_tree):
        tools = FakeTools()
        row = make_row("sglang/pyt_sglang_x", registry="sglang")
        row["run"]["scripts"] = "scripts/sglang/run.sh"
        got = oob.extract([row], str(mad_tree), [], run=tools)
        entry = got["sglang/pyt_sglang_x"]["gfx942"]
        assert entry["built_image"] == image_of("sglang/pyt_sglang_x")
        assert entry["run_options"]
        assert "server_cmd" not in entry
        assert tools.vllm_calls() == []

    def test_a_tree_without_recipe_mode_is_extracted_quietly(self, mad_tree):
        (mad_tree / "scripts" / "vllm" / "run_vllm.py").write_text("print('no recipe flag here')\n")
        tools = FakeTools()
        warnings = []
        got = oob.extract([make_row()], str(mad_tree), warnings, run=tools)
        assert "server_cmd" not in got["vllm/pyt_vllm_qwen3-next"]["gfx942"]
        assert tools.vllm_calls() == []
        assert warnings == []

    def test_a_recipe_without_a_serving_entry_keeps_the_container_only(self, mad_tree):
        entry = {"model": "M", "benchmark": "latency", "supported": False, "reason": "serving only"}
        warnings = []
        got = oob.extract([make_row()], str(mad_tree), warnings, run=FakeTools(recipe=[entry]))
        assert "server_cmd" not in got["vllm/pyt_vllm_qwen3-next"]["gfx942"]
        assert warnings == []

    def test_benchmarks_sharing_a_server_are_listed_together(self, mad_tree):
        second = {**SERVE_ENTRY, "bench_cmd": "vllm bench serve --max-concurrency 8", "result_filename": "b.json"}
        got = oob.extract([make_row()], str(mad_tree), [], run=FakeTools(recipe=[SERVE_ENTRY, second]))
        entry = got["vllm/pyt_vllm_qwen3-next"]["gfx942"]
        assert entry["bench_cmds"] == [SERVE_ENTRY["bench_cmd"], second["bench_cmd"]]
        assert entry["omitted"] == 0

    def test_a_different_server_is_counted_not_shown(self, mad_tree):
        other = {**SERVE_ENTRY, "server_cmd": "vllm serve Qwen/Qwen3-Next -tp 8", "result_filename": "c.json"}
        got = oob.extract([make_row()], str(mad_tree), [], run=FakeTools(recipe=[SERVE_ENTRY, other]))
        entry = got["vllm/pyt_vllm_qwen3-next"]["gfx942"]
        assert entry["server_cmd"] == SERVE_ENTRY["server_cmd"]
        assert entry["omitted"] == 1

    def test_omitted_counts_servers_not_benchmarks(self, mad_tree):
        # GLM-5 style: two tensor-parallel setups, four concurrency levels each.
        entries = [
            {**SERVE_ENTRY, "bench_cmd": f"bench tp4 c{c}", "result_filename": f"tp4_{c}.json"}
            for c in (1, 8)
        ] + [
            {**SERVE_ENTRY, "server_cmd": "vllm serve M -tp 8", "bench_cmd": f"bench tp8 c{c}",
             "result_filename": f"tp8_{c}.json"}
            for c in (1, 8)
        ]
        got = oob.extract([make_row()], str(mad_tree), [], run=FakeTools(recipe=entries))
        entry = got["vllm/pyt_vllm_qwen3-next"]["gfx942"]
        assert entry["bench_cmds"] == ["bench tp4 c1", "bench tp4 c8"]
        assert entry["omitted"] == 1

    def test_run_vllm_failure_warns_and_keeps_the_container(self, mad_tree):
        warnings = []
        got = oob.extract([make_row()], str(mad_tree), warnings, run=FakeTools(vllm_fails=True))
        entry = got["vllm/pyt_vllm_qwen3-next"]["gfx942"]
        assert "server_cmd" not in entry and entry["built_image"]
        assert len(warnings) == 2  # one per ISA
        assert "vllm/pyt_vllm_qwen3-next" in warnings[0] and "boom" in warnings[0]

    def test_madengine_failure_warns_once_per_isa_and_skips(self, mad_tree):
        warnings = []
        got = oob.extract([make_row()], str(mad_tree), warnings, run=FakeTools(madengine_fails=True))
        assert got == {}
        assert warnings and "--dry-run" in warnings[0]

    def test_a_card_that_fails_does_not_stop_the_others(self, mad_tree):
        class Flaky(FakeTools):
            def __call__(self, argv, cwd=None, env=None):
                if "run_vllm.py" in argv and "bad" in argv[argv.index("--model") + 1]:
                    return subprocess.CompletedProcess(argv, 1, "", "bad model")
                return super().__call__(argv, cwd, env)

        bad = make_row("vllm/bad")
        bad["run"]["args"] = "--model_repo org/bad --config configs/extended.yaml"
        warnings = []
        got = oob.extract([bad, make_row("vllm/good")], str(mad_tree), warnings, run=Flaky())
        assert "server_cmd" not in got["vllm/bad"]["gfx942"]
        assert got["vllm/good"]["gfx942"]["server_cmd"] == SERVE_ENTRY["server_cmd"]
        assert any("vllm/bad" in w for w in warnings)


def test_the_default_runner_returns_the_process_result(tmp_path):
    result = oob.run_process(["python3", "-c", "print('hi')"], cwd=str(tmp_path), env=None)
    assert result.returncode == 0 and result.stdout.strip() == "hi"


class TestAttach:
    def test_rows_with_commands_gain_an_oob_key(self, mad_tree):
        rows = [make_row("vllm/a"), slurm_row("vllm/b")]
        oob.attach(rows, str(mad_tree), [], run=FakeTools())
        assert sorted(rows[0]["oob"]) == ["gfx942", "gfx950"]

    def test_other_rows_are_left_exactly_as_they_were(self, mad_tree):
        other = slurm_row("vllm/b")
        before = json.dumps(other, sort_keys=True)
        oob.attach([other], str(mad_tree), [], run=FakeTools())
        assert json.dumps(other, sort_keys=True) == before
        assert "oob" not in other


class TestForProduct:
    """One dry run covers every GPU of an architecture and names only one of them."""

    OPTIONS = [
        "--network host",
        "--env MAD_SYSTEM_GPU_ARCHITECTURE=gfx950",
        "--env MAD_SYSTEM_GPU_PRODUCT_NAME=MI350X",
        "--env MAD_GUEST_OS=UBUNTU",
    ]

    def test_the_gpu_name_becomes_the_one_asked_for(self):
        got = oob.for_product(self.OPTIONS, "MI355X")
        assert "--env MAD_SYSTEM_GPU_PRODUCT_NAME=MI355X" in got
        assert not any("MI350X" in option for option in got)

    def test_every_other_option_is_untouched_and_in_order(self):
        got = oob.for_product(self.OPTIONS, "MI355X")
        assert [o for o in got if "PRODUCT_NAME" not in o] == [o for o in self.OPTIONS if "PRODUCT_NAME" not in o]
        assert len(got) == len(self.OPTIONS)

    def test_the_options_it_was_given_are_not_changed(self):
        before = list(self.OPTIONS)
        oob.for_product(self.OPTIONS, "MI355X")
        assert self.OPTIONS == before

    def test_options_without_a_gpu_name_come_back_as_they_were(self):
        options = ["--network host", "--env MAD_GUEST_OS=UBUNTU"]
        assert oob.for_product(options, "MI355X") == options


class TestFormatCommand:
    def test_a_python_module_stays_on_the_first_line(self):
        out = oob.format_command("A=1 python -m atom.entrypoints.openai_server --model m -tp 8")
        assert out == "A=1 python -m atom.entrypoints.openai_server \\\n  --model m \\\n  -tp 8"

    def test_a_plain_command_is_unchanged(self):
        assert oob.format_command("vllm serve m --dtype auto") == "vllm serve m \\\n  --dtype auto"
