"""Tests for the recipe methods on a model page: madengine, docker, and the out-of-box one."""
import copy

import recipes

IMAGE = "mad/vllm-pyt-vllm-qwen3-next"

OOB_ENTRY = {
    "dockerfile_path": "docker/pyt_vllm.ubuntu.amd.Dockerfile",
    "dockerfile": "# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}\nARG BASE_DOCKER=vllm/vllm-openai-rocm:v0.33.0\nFROM $BASE_DOCKER\n",
    "built_image": "ci-vllm_pyt_vllm_qwen3-next",
    "build_command": (
        "docker build  --network=host -t ci-vllm_pyt_vllm_qwen3-next "
        "--pull -f docker/pyt_vllm.ubuntu.amd.Dockerfile  ./docker"
    ),
    "run_options": [
        "--network host",
        "-u root",
        "--group-add video",
        "--ipc=host",
        "--device=/dev/kfd",
        "--device=/dev/dri",
    ],
    "server_cmd": "VLLM_ROCM_USE_AITER=1 vllm serve Qwen/Qwen3-Next -tp 1 --kv-cache-dtype fp8",
    "bench_cmds": ["vllm bench serve --model Qwen/Qwen3-Next --max-concurrency 1"],
    "result_filenames": ["Qwen3-Next_serving_1_1024_1024_10_1.json"],
    "omitted": 0,
}


def vllm_row(with_oob=True):
    row = {
        "name": "vllm/pyt_vllm_qwen3-next",
        "registry": "vllm",
        "framework": "vLLM",
        "workload": "inference",
        "model": "Qwen3-Next",
        "hf_repo": "Qwen/Qwen3-Next",
        "precision": "fp8",
        "skus": ["MI300X", "MI350X"],
        "n_gpus": "all",
        "nodes": 1,
        "deployment": {"scheduler": "local", "k8s": "", "status": "registered", "switch": ""},
        "dockerfile": "docker/pyt_vllm",
        "image": "vllm/vllm-openai-rocm:v0.33.0",
        "run": {
            "dockerfile_path": "docker/pyt_vllm.ubuntu.amd.Dockerfile",
            "context": "./docker",
            "build_args": {},
            "scripts": "scripts/vllm/run.sh",
            "args": "--model_repo Qwen/Qwen3-Next --config configs/extended.yaml",
            "env_vars": {},
            "multiple_results": "perf_Qwen3-Next.csv",
            "url": "",
            "data": "huggingface",
            "launcher": "",
            "n_gpus": "-1",
        },
        "uni_docker_context": {"docker_build_arg": {}},
        "uni_docker_context_source": "test",
    }
    if with_oob:
        row["oob"] = {"gfx942": copy.deepcopy(OOB_ENTRY), "gfx950": copy.deepcopy(OOB_ENTRY)}
    return row


class TestMethods:
    def test_oob_sits_beside_madengine_and_docker(self):
        methods = recipes.recipe(vllm_row(), "MI300X")["local"]
        assert list(methods) == ["madengine", "docker", "oob"]

    def test_a_card_without_oob_data_keeps_its_two_methods(self):
        methods = recipes.recipe(vllm_row(with_oob=False), "MI300X")["local"]
        assert list(methods) == ["madengine", "docker"]

    def test_a_gpu_the_data_does_not_cover_has_no_oob(self):
        row = vllm_row()
        del row["oob"]["gfx950"]
        assert "oob" not in recipes.recipe(row, "MI350X")["local"]
        assert "oob" in recipes.recipe(row, "MI300X")["local"]

    def test_gpus_of_one_isa_share_the_data(self):
        row = vllm_row()
        row["skus"] = ["MI300X", "MI325X"]
        for sku in ("MI300X", "MI325X"):
            assert "oob" in recipes.recipe(row, sku)["local"]

    def test_adding_oob_data_leaves_the_other_methods_untouched(self):
        for sku in ("MI300X", "MI350X"):
            before = recipes.recipe(vllm_row(with_oob=False), sku)["local"]
            after = recipes.recipe(vllm_row(), sku)["local"]
            assert after["madengine"] == before["madengine"]
            assert after["docker"] == before["docker"]


class TestOobSteps:
    def steps(self, **over):
        row = vllm_row()
        row["oob"]["gfx942"].update(over)
        return recipes.oob_steps(row, "MI300X", "main", "ROCm/MAD")

    def by_title(self, steps):
        return {s["title"]: s for s in steps}

    def test_the_steps_follow_the_order_a_person_works_in(self):
        assert [s["title"] for s in self.steps()] == [
            "Get MAD",
            "Dockerfile",
            "Build the image",
            "Start a container",
            "Start the model server",
            "Run the benchmark",
        ]

    def test_get_mad_matches_the_other_methods(self):
        step = self.steps()[0]
        assert step["code"] == recipes.get_mad(vllm_row(), "main", "ROCm/MAD")

    def test_dockerfile_is_shown_as_is(self):
        step = self.by_title(self.steps())["Dockerfile"]
        assert step["code"] == OOB_ENTRY["dockerfile"].rstrip("\n")
        assert "docker/pyt_vllm.ubuntu.amd.Dockerfile" in step["note"]

    def test_build_is_tagged_with_the_dashboard_image(self):
        code = self.by_title(self.steps())["Build the image"]["code"]
        assert code == (
            "docker build \\\n"
            "  --network=host \\\n"
            f"  -t {IMAGE} \\\n"
            "  --pull \\\n"
            "  -f docker/pyt_vllm.ubuntu.amd.Dockerfile \\\n"
            "  ./docker"
        )
        assert "ci-" not in code

    def test_the_container_is_interactive_named_and_mounts_the_checkout(self):
        code = self.by_title(self.steps())["Start a container"]["code"]
        assert code == (
            "export HF_TOKEN=<your-hf-token>   # Hugging Face token; required for gated models\n"
            "docker run -it --rm --name mad-oob \\\n"
            "  --network host \\\n"
            "  -u root \\\n"
            "  --group-add video \\\n"
            "  --ipc=host \\\n"
            "  --device=/dev/kfd \\\n"
            "  --device=/dev/dri \\\n"
            '  -v "$PWD":/myworkspace -w /myworkspace \\\n'
            "  -e HF_TOKEN \\\n"
            f"  {IMAGE} \\\n"
            "  bash"
        )

    def test_a_recipe_with_a_server_shows_no_mad_variable(self):
        row = vllm_row()
        row["oob"]["gfx942"]["run_options"] += [
            "--env MAD_MODEL_NAME=vllm/pyt_vllm_qwen3-next", "--env MAD_SYSTEM_GPU_ARCHITECTURE=gfx942",
            "--env 'MAD_MULTI_NODE_RUNNER=torchrun --standalone'", "-e MAD_DATANAME=huggingface",
            "--env HF_HOME=/data",
        ]
        steps = recipes.oob_steps(row, "MI300X", "main", "ROCm/MAD")
        code = {s["title"]: s for s in steps}["Start a container"]["code"]
        assert "MAD_" not in code
        assert "--env HF_HOME=/data" in code and "-e HF_TOKEN" in code

    def test_the_server_command_is_laid_out_one_option_per_line(self):
        step = self.by_title(self.steps())["Start the model server"]
        assert step["code"] == (
            "VLLM_ROCM_USE_AITER=1 vllm serve Qwen/Qwen3-Next \\\n"
            "  -tp 1 \\\n"
            "  --kv-cache-dtype fp8"
        )
        assert "inside the container" in step["note"].lower()
        assert "Application startup complete" in step["note"]

    def test_the_benchmark_runs_from_a_second_shell_in_the_container(self):
        step = self.by_title(self.steps())["Run the benchmark"]
        assert step["code"] == (
            "# In a second terminal, open a shell in the running container:\n"
            "docker exec -it mad-oob bash\n"
            "\n"
            "# Then, in that shell:\n"
            "vllm bench serve \\\n"
            "  --model Qwen/Qwen3-Next \\\n"
            "  --max-concurrency 1"
        )
        assert "Qwen3-Next_serving_1_1024_1024_10_1.json" in step["note"]

    def test_the_warmup_is_shown_before_each_benchmark(self):
        step = self.by_title(
            self.steps(
                bench_cmds=["vllm bench serve --max-concurrency 1", "vllm bench serve --max-concurrency 8"],
                warmup_cmds=["python3 -c 'print(1)'", "python3 -c 'print(8)'"],
                result_filenames=["a.json", "b.json"],
            )
        )["Run the benchmark"]

        code = step["code"]
        assert code.index("print(1)") < code.index("--max-concurrency 1")
        assert code.index("--max-concurrency 1") < code.index("print(8)")
        assert code.index("print(8)") < code.index("--max-concurrency 8")
        assert "warmup MAD runs first" in step["note"]

    def test_several_benchmarks_on_one_server_run_one_after_another(self):
        step = self.by_title(
            self.steps(
                bench_cmds=["vllm bench serve --max-concurrency 1", "vllm bench serve --max-concurrency 8"],
                result_filenames=["a.json", "b.json"],
            )
        )["Run the benchmark"]
        assert step["code"].count("vllm bench serve") == 2
        assert "a.json" in step["note"] and "b.json" in step["note"]

    def test_other_server_setups_are_mentioned_not_shown(self):
        step = self.by_title(self.steps(omitted=2))["Start the model server"]
        assert "2 more" in step["note"]

    def test_no_note_about_other_setups_when_there_are_none(self):
        step = self.by_title(self.steps())["Start the model server"]
        assert "more" not in step["note"]

    def test_environment_options_of_the_card_are_kept_in_the_container_command(self):
        code = self.by_title(self.steps(run_options=["--env HF_HUB_OFFLINE=1", "--device=/dev/kfd"]))[
            "Start a container"
        ]["code"]
        assert "  --env HF_HUB_OFFLINE=1 \\\n" in code


def container_only_row(url="", registry="vllm"):
    """A single-node card without a recipe mode: its OOB data holds the container only."""
    row = vllm_row()
    row["registry"] = registry
    row["run"]["url"] = url
    row["run"]["scripts"] = "scripts/huggingface/run.sh" if registry == "huggingface" else "scripts/vllm/run.sh"
    for entry in row["oob"].values():
        entry.pop("server_cmd", None)
        entry.pop("bench_cmds", None)
        entry.pop("result_filenames", None)
        entry.pop("omitted", None)
    return row


class TestContainerRecipe:
    """Models without a recipe mode: the run is the card's own script, started inside the container."""

    def steps(self, row=None):
        row = row or container_only_row()
        return recipes.oob_steps(row, "MI300X", "main", "ROCm/MAD")

    def test_the_steps_end_with_the_script_run(self):
        assert [s["title"] for s in self.steps()] == [
            "Get MAD",
            "Dockerfile",
            "Build the image",
            "Start a container",
            "Run the model",
        ]

    def test_the_model_runs_from_its_own_directory_with_the_card_args(self):
        step = {s["title"]: s for s in self.steps()}["Run the model"]
        assert step["code"] == (
            "mkdir -p run_directory\n"
            "cp -vLR scripts/vllm/. run_directory/\n"
            "cd run_directory\n"
            "bash run.sh \\\n"
            "  --model_repo Qwen/Qwen3-Next \\\n"
            "  --config configs/extended.yaml"
        )

    def test_a_cloned_model_runs_in_its_clone(self):
        row = container_only_row(url="https://github.com/huggingface/transformers.git")
        step = {s["title"]: s for s in self.steps(row)}["Run the model"]
        assert step["code"] == (
            "git clone https://github.com/huggingface/transformers.git\n"
            "cp -vLR scripts/vllm/. transformers.git/\n"
            "cd transformers.git\n"
            "bash run.sh \\\n"
            "  --model_repo Qwen/Qwen3-Next \\\n"
            "  --config configs/extended.yaml"
        )

    def test_the_result_file_is_named(self):
        step = {s["title"]: s for s in self.steps()}["Run the model"]
        assert "performance: <value> <unit>" in step["note"]
        assert "perf_Qwen3-Next.csv" in step["note"]

    def test_the_container_passes_the_token_from_the_host(self):
        code = {s["title"]: s for s in self.steps()}["Start a container"]["code"]
        assert '-e MAD_SECRETS_HFTOKEN="$HF_TOKEN"' in code
        assert code.rstrip().endswith("bash")

    def test_the_method_is_offered_for_a_model_without_recipe_mode(self):
        row = container_only_row(registry="sglang")
        methods = recipes.recipe(row, "MI300X", "main", "ROCm/MAD")["local"]
        assert "oob" in methods
        assert "Run the model" in [s["title"] for s in methods["oob"]]


class TestGpuNameInTheContainer:
    """The data is per architecture and its dry run names one GPU of it; each tab must name its own."""

    NAME = "MAD_SYSTEM_GPU_PRODUCT_NAME"
    DRY_RUN_NAME = {"gfx942": "MI300X", "gfx950": "MI350X"}

    def container(self, sku):
        row = container_only_row(registry="sglang")  # runs its own script, so keeps the MAD_* variables
        isa = recipes.ISA_OF[sku]
        row["oob"][isa]["run_options"].append(f"--env {self.NAME}={self.DRY_RUN_NAME[isa]}")
        steps = recipes.oob_steps(row, sku, "main", "ROCm/MAD")
        return {s["title"]: s for s in steps}["Start a container"]["code"]

    def test_each_gpu_tab_names_its_own_gpu(self):
        for sku in ("MI300X", "MI325X", "MI350X", "MI355X"):
            code = self.container(sku)
            assert code.count(f"{self.NAME}=") == 1
            assert f"--env {self.NAME}={sku} \\\n" in code

    def test_the_architectures_data_keeps_the_name_its_dry_run_used(self):
        row = vllm_row()
        row["oob"]["gfx950"]["run_options"].append(f"--env {self.NAME}=MI350X")
        recipes.oob_steps(row, "MI355X", "main", "ROCm/MAD")
        assert f"--env {self.NAME}=MI350X" in row["oob"]["gfx950"]["run_options"]


class TestServerReadyHint:
    def note(self, registry):
        row = vllm_row()
        row["registry"] = registry
        steps = recipes.oob_steps(row, "MI300X", "main", "ROCm/MAD")
        return {s["title"]: s for s in steps}["Start the model server"]["note"]

    def test_sglang_is_ready_when_health_answers(self):
        assert "http://localhost:8000/health" in self.note("sglang")

    def test_atom_is_ready_when_the_models_endpoint_answers(self):
        assert "http://localhost:8000/v1/models" in self.note("atom")
        assert "http://localhost:8000/v1/models" in self.note("atom_vllm")

    def test_vllm_keeps_its_log_line(self):
        assert "Application startup complete" in self.note("vllm")
