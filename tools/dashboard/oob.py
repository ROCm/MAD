"""
The commands behind a model's out-of-box (OOB) recipe, for people who want to reproduce the
run by hand: the Docker build and run for every single-node model, plus the model server and the
benchmark for models with a recipe mode.

Nothing here is written by hand. The Docker commands come from
``madengine build --dry-run`` and ``madengine run --dry-run``, which compose them exactly as
a real run would without building or starting anything. The server and benchmark commands
come from ``scripts/vllm/run_vllm.py --recipe`` (vLLM is the only registry with one so far).
``extract`` runs these per GPU architecture and returns plain data that the snapshot stores (and
frozen releases keep); ``recipes.py`` turns it into steps. A SLURM launcher starts one container
per node, which a single recipe cannot show, so those models get no OOB recipe.
"""
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

import recipes

# Registries whose runner has a --recipe mode: the directory it lives in and the runner's name.
RECIPE_RUNNERS = {
    "vllm": (os.path.join("scripts", "vllm"), "run_vllm.py"),
    "atom_vllm": (os.path.join("scripts", "atom_vllm"), "run_vllm.py"),
    "atom": (os.path.join("scripts", "atom"), "run_atom.py"),
    "sglang": (os.path.join("scripts", "sglang"), "run_sglang.py"),
}
# The disaggregated launcher: its DRY_RUN=1 prints each node's `vllm serve` argv and environment,
# and the router's argv, without starting anything.
DISAGG_DIR = os.path.join("scripts", "vllm_dissag")
PREFILL_IP, DECODE_IP = "PREFILL_NODE_IP", "DECODE_NODE_IP"  # swapped for <placeholders> when rendered
SGLANG_IFNAME = "eth0"  # stands in for the default-route interface the sglang launcher would look up
# Environment a person needs: what vLLM, PyTorch, ROCm, NCCL/RCCL, MoRI and UCX read. The launcher's
# own bookkeeping variables (MODEL_CONFIG_*, KV_OFFLOAD, PARALLEL_MODE, ...) are already in the argv.
RECIPE_ENV_PREFIXES = ("VLLM_", "SGLANG_", "MORI_", "NCCL_", "GLOO_", "UCX_", "NIXL_", "HSA_", "HIP_", "GPU_MAX_",
                       "ROCSHMEM_", "PYTORCH_", "TORCH", "TRITON_", "AITER_", "COMGR_", "AMDGCN_")
# benchmark_xPyD.sh defaults (a test keeps them in step with the script).
SGLANG_DIR = "scripts/sglang_disagg"
# benchmark_xPyD.sh (sglang_disagg): the warmup run, the sweep, and the flags every run carries.
SGLANG_BENCH_DEFAULTS = {"con": "8 16 32 64 128 256 512", "combos": "1024/1024 8192/1024",
                         "warmup": {"con": 512, "prompts": 1024, "isl": 1024, "osl": 1024}}
BENCH_DEFAULTS = {"con": "8 16 32 64 128 256 512", "combos": "1024/1024 8192/1024 1024/8192",
                  "warmup": {"con": 1, "prompts": 16, "isl": 32, "osl": 32}}
# madengine's console script, run through the interpreter that is running the dashboard.
MADENGINE_ENTRY = "from madengine.cli.app import cli_main; cli_main()"
TIMEOUT_SECONDS = 600
# Placeholder only: madengine reads the node's hardware from the context, and the value is
# never part of the commands that come back.
HIP_VERSION = "6.4.0"

OPTION = re.compile(r"^--?[A-Za-z]")
# Options of the composed `docker run` that belong to madengine, not to the model.
RUN_BOOKKEEPING = {"-t", "-d", "-i", "-it", "--label", "--name", "--workdir", "-w"}
# Build bookkeeping, and the token (recorded redacted; the recipe passes it from $HF_TOKEN).
DROPPED_ENV_PREFIXES = ("JENKINS_", "MAD_SECRETS_")
MOUNT_OF_MAD = "/myworkspace"
RENDER_DEVICE = re.compile(r"^/dev/dri/renderD\d+$")


def run_process(argv, cwd, env):
    return subprocess.run(
        argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=TIMEOUT_SECONDS
    )


# --------------------------------------------------------------------------- the model card


def parse_card_args(args):
    """The `--model_repo` and `--config` a card hands to scripts/vllm/run.sh."""
    tokens = shlex.split(args or "")
    found = {}
    for key, flag in (("model_repo", "--model_repo"), ("config", "--config")):
        if flag in tokens[:-1]:
            found[key] = tokens[tokens.index(flag) + 1]
    return found


def infer_benchmark(name):
    """The benchmark run.sh picks from the card's name; None for the ones recipe mode skips."""
    if "-accuracy" in name or "agentic" in name or "agentx" in name:
        return None
    return "serving" if "-perf" in name else "all"


def single_node(row):
    """Models madengine runs as one container on one node: every such card gets an OOB recipe."""
    return row["run"]["launcher"] != "slurm_multi" and row["deployment"]["scheduler"] != "slurm"


def _has_recipe_mode(repo_root, registry="vllm"):
    """Whether the MAD tree's run_vllm.py has --recipe; older trees do not, and the site may
    describe one of them."""
    try:
        directory, runner = RECIPE_RUNNERS[registry]
        with open(os.path.join(repo_root, directory, runner)) as f:
            return "--recipe" in f.read()
    except OSError:
        return False


def serving_mode(row, repo_root):
    """Cards whose server and benchmark commands recipe mode can write (vLLM, ATOM-vLLM, ATOM, SGLang)."""
    card = parse_card_args(row["run"]["args"])
    registry = row["registry"]
    return (
        registry in RECIPE_RUNNERS
        and row["run"]["scripts"] == f"scripts/{registry}/run.sh"
        and _has_recipe_mode(repo_root, registry)
        and "model_repo" in card
        and "config" in card
        and infer_benchmark(row["name"]) is not None
    )


def hardware_context(isa, product):
    """The --additional-context that stands in for the node, so no GPU is needed."""
    return {
        "gpu_vendor": "AMD",
        "guest_os": "UBUNTU",
        "host_os": "HOST_UBUNTU",
        "ctx_test": "",
        "is_wsl": False,
        "numa_balancing": "0",
        "docker_gpus": "0-7",
        "gpu_renderDs": list(range(128, 136)),
        "docker_env_vars": {
            "MAD_GPU_VENDOR": "AMD",
            "MAD_SYSTEM_NGPUS": "8",
            "MAD_SYSTEM_GPU_ARCHITECTURE": isa,
            "MAD_SYSTEM_HIP_VERSION": HIP_VERSION,
            "MAD_SYSTEM_GPU_PRODUCT_NAME": product,
        },
    }


# --------------------------------------------------------------------------- formatting


def option_groups(tokens):
    """Group argv into options with their values: [--model, m, --ignore-eos] -> 2 groups."""
    groups = []
    for token in tokens:
        if OPTION.match(token) or not groups:
            groups.append([token])
        else:
            groups[-1].append(token)
    return groups


def _lines(head, groups):
    quoted = [" ".join(shlex.quote(t) for t in group) for group in groups]
    return " \\\n".join([head] + ["  " + g for g in quoted])


def format_command(command):
    """One option group per line, like the vLLM docs: 'vllm serve m \\\n  --dtype auto \\\n  -tp 1'."""
    tokens = shlex.split(command)
    first = next((i for i, t in enumerate(tokens) if OPTION.match(t)), len(tokens))
    # `python -m pkg.module` is the command, not an option of `python`.
    if first >= 1 and tokens[first - 1].startswith("python") and tokens[first:first + 1] == ["-m"] and len(tokens) > first + 1:
        first += 2
    head = " ".join(shlex.quote(t) for t in tokens[:first])
    return _lines(head, option_groups(tokens[first:]))


def build_command(raw, built_image, image):
    """madengine's `docker build`, one option per line, tagged with the dashboard's image name."""
    tokens = [image if t == built_image else t for t in shlex.split(raw)]
    context, options = tokens[-1], tokens[2:-1]
    return _lines("docker build", option_groups(options) + [[context]])


def _container_path(volume):
    """'/host/dir:/in/container:ro' -> '/in/container'."""
    parts = volume.split(":")
    return parts[1] if len(parts) > 1 else ""


def run_options(raw, built_image):
    """What a person needs from madengine's `docker run`: the GPU, network, security and the
    environment the model reads (the MAD_* variables for this architecture included).

    Left out: detach and labels, the container name, the mount of the MAD checkout (the recipe
    mounts the current directory instead), the heartbeat command, JENKINS_* and the token. The
    per-GPU render nodes become the one /dev/dri directory.
    """
    tokens = shlex.split(raw)
    options = tokens[2 : tokens.index(built_image)]
    kept, dri_seen = [], False
    for group in option_groups(options):
        flag, _, inline = group[0].partition("=")
        value = group[1] if len(group) > 1 else inline
        if group[0] in RUN_BOOKKEEPING:
            continue
        if flag in ("-e", "--env") and value.startswith(DROPPED_ENV_PREFIXES):
            continue
        if flag in ("-v", "--volume") and _container_path(value).startswith(MOUNT_OF_MAD):
            continue
        if flag == "--device" and RENDER_DEVICE.match(value):
            if dri_seen:
                continue
            dri_seen = True
            kept.append("--device=/dev/dri")
            continue
        kept.append(" ".join(shlex.quote(t) for t in group))
    return kept


def without_mad_env(options):
    """The run options minus madengine's own MAD_* variables, for a recipe that runs the server
    by hand and so reads none of them. Any other environment the card sets stays."""
    kept = []
    for option in options:
        tokens = shlex.split(option)
        flag, _, inline = tokens[0].partition("=")
        value = tokens[1] if len(tokens) > 1 else inline
        if flag in ("-e", "--env") and value.startswith("MAD_"):
            continue
        kept.append(option)
    return kept


PRODUCT_ENV = re.compile(r"(MAD_SYSTEM_GPU_PRODUCT_NAME=)[^\s'\"]+")


def for_product(options, sku):
    """The run options with the GPU named `sku`. One dry run covers every GPU of an architecture,
    so its options name only one of them (MI350X for an MI355X page), and the Primus scripts pick
    their GPU settings from that name."""
    return [PRODUCT_ENV.sub(rf"\g<1>{sku}", option) for option in options]


def strip_license(dockerfile):
    """Drop the MIT header (the block between the two '####' rules); the build needs none of it."""
    lines = dockerfile.splitlines()
    rules = [i for i, line in enumerate(lines) if line.startswith("####")]
    if len(rules) >= 2:
        del lines[rules[0] : rules[1] + 1]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- extraction


def _failure(result):
    return (result.stderr or result.stdout or "").strip()[-300:]


def _recipe_warms_up(args):
    """Whether the card's run warms up before measuring.

    ``scripts/*/run.sh`` warms up unless the card passes ``--no-warmup``. The last
    of ``--warmup`` and ``--no-warmup`` wins, as it does in the shell.
    """
    warmup = True
    for token in shlex.split(args or ""):
        if token == "--warmup":
            warmup = True
        elif token == "--no-warmup":
            warmup = False
    return warmup


def _serving_commands(row, isa, repo_root, warnings, run):
    """The server command and the benchmark commands that run against that one server."""
    card = parse_card_args(row["run"]["args"])
    directory, runner = RECIPE_RUNNERS[row["registry"]]
    argv = [
        sys.executable, runner,
        "--config", card["config"], "--model", card["model_repo"],
        "--benchmark", infer_benchmark(row["name"]),
    ]
    if _recipe_warms_up(row["run"]["args"]):
        argv.append("--warmup")
    env = {**os.environ, "MAD_SYSTEM_GPU_ARCHITECTURE": isa}
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "recipe.json")
        result = run(argv + ["--recipe", out], cwd=os.path.join(repo_root, directory), env=env)
        if result.returncode != 0:
            warnings.append(f"{row['name']}: {runner} --recipe failed for {isa}: {_failure(result)}")
            return None
        with open(out) as f:
            entries = [e for e in json.load(f) if e.get("supported")]
    if not entries:
        return None
    same_server = [e for e in entries if e["server_cmd"] == entries[0]["server_cmd"]]
    recorded = {
        "server_cmd": entries[0]["server_cmd"],
        "bench_cmds": [e["bench_cmd"] for e in same_server],
        "result_filenames": [e["result_filename"] for e in same_server],
        "omitted": len({e["server_cmd"] for e in entries}) - 1,
    }
    warmups = [e.get("warmup_cmd") for e in same_server]
    if any(warmups):
        recorded["warmup_cmds"] = warmups
    return recorded


def _docker_commands(names, isa, product, repo_root, warnings, run):
    """{card: {built_image, build_command, run_command}} from the two madengine dry runs."""
    context = repr(hardware_context(isa, product))
    base = [sys.executable, "-c", MADENGINE_ENTRY]
    with tempfile.TemporaryDirectory() as tmp:
        manifest = os.path.join(tmp, "build_manifest.json")
        steps = (
            ("build", [*(a for n in names for a in ("--tags", n)), "--dry-run",
                       "--additional-context", context, "--manifest-output", manifest]),
            ("run", ["--manifest-file", manifest, "--dry-run", "--additional-context", context]),
        )
        for verb, options in steps:
            result = run(base + [verb] + options, cwd=repo_root, env=None)
            if result.returncode != 0:
                warnings.append(f"madengine {verb} --dry-run failed for {isa}: {_failure(result)}")
                return {}
        with open(manifest) as f:
            images = json.load(f)["built_images"]
    return {
        image["model"]: {
            "built_image": key,
            "build_command": image["build_command"],
            "run_command": image["run_command"],
        }
        for key, image in images.items()
        if image.get("run_command")
    }


# --------------------------------------------------------------------------- disaggregated


def _wide_ep_only_models(repo_root):
    """The models run_xPyD_models.slurm refuses in TP mode (the DeepSeek family and GLM)."""
    try:
        with open(os.path.join(repo_root, DISAGG_DIR, "run_xPyD_models.slurm")) as f:
            found = re.search(r"WIDE_EP_ONLY_MODELS=\(([^)]*)\)", f.read())
    except OSError:
        return None
    return set(re.findall(r'"([^"]+)"', found.group(1))) if found else None


def _sglang_mode(row, repo_root):
    """sglang_disagg cards: one prefill and one decode node, the default sweep, MoRI IO or Mooncake
    (RUN_MORI), tensor parallel or DP attention (DP_MODE). The launcher needs its DRY_RUN output."""
    env = row["run"].get("env_vars") or {}
    try:
        with open(os.path.join(repo_root, SGLANG_DIR, "sglang_disagg_mori_io_ep.sh")) as f:
            has_dry_run = "===DRYENV" in f.read()
    except OSError:
        return False
    if not (
        has_dry_run
        and row["run"]["launcher"] == "slurm_multi"
        and env.get("xP") == "1" and env.get("yD") == "1"
        and not env.get("BENCHMARK_SCRIPT")
        and bool(env.get("MODEL_NAME"))
    ):
        return False
    return {"family": "sglang", "connector": "mori" if env.get("RUN_MORI") == "1" else "mooncake",
            "dp_mode": env.get("DP_MODE", "0")}


def disagg_mode(row, repo_root):
    """How the launcher runs a card the dashboard can write by hand, else False: one prefill and
    one decode node, the default benchmark sweep, and either MoRI wide-EP (RUN_MORI=1) or NIXL
    tensor parallel (neither RUN_MORI nor RUN_DEEPEP). The launcher must have the DRY_RUN output
    this reads; an older tree does not, and the site may describe one. A DeepSeek card set to
    NIXL is not offered: the launcher rejects every model of that family in TP mode."""
    env = row["run"].get("env_vars") or {}
    if row["registry"] == "sglang_disagg":
        return _sglang_mode(row, repo_root)
    if row["registry"] != "vllm_dissag":
        return False
    try:
        with open(os.path.join(repo_root, DISAGG_DIR, "vllm_disagg.sh")) as f:
            has_dry_run = "===DRYENV" in f.read()
    except OSError:
        return False
    if not (
        has_dry_run
        and row["run"]["launcher"] == "slurm_multi"
        and env.get("RUN_DEEPEP", "0") != "1"
        and env.get("xP") == "1" and env.get("yD") == "1"
        and not env.get("BENCHMARK_SCRIPT")
        and bool(env.get("MODEL_NAME"))
    ):
        return False
    if env.get("CONNECTOR") or env.get("WIDE_EP"):
        return False  # a card that names its own connector or parallelism: its script recipe says it
    if env.get("RUN_MORI") == "1":
        return {"family": "vllm", "connector": "moriio", "wide_ep": "1", "ep_backend": "mori"}
    wide_only = _wide_ep_only_models(repo_root)
    if wide_only is not None and env["MODEL_NAME"] not in wide_only:
        return {"family": "vllm", "connector": "rixl", "wide_ep": "0", "ep_backend": ""}
    return False


def connector_env(repo_root, connector):
    """connectors/<connector>.env as {name: value}: run_xPyD_models.slurm passes these to every
    container with `docker -e`, so the recipe does too."""
    found = {}
    with open(os.path.join(repo_root, DISAGG_DIR, "connectors", f"{connector}.env")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, _, value = line.partition("=")
                found[name.strip()] = value.strip()
    return found


GFX = re.compile(r"gfx[0-9a-f]+")
# lmsysorg/sglang names its images by GPU family: -mi30x is gfx942, -mi35x is gfx950.
IMAGE_FAMILY = {"gfx942": "mi30x", "gfx950": "mi35x"}
# Where the swap is applied: both tags are on Docker Hub for sglang_disagg's base image. Other
# Dockerfiles name their base for the GPU on purpose (pyt_sglang defaults to -mi35x and says how
# to point it at an mi30x image), so the dashboard does not guess a tag for them.
ARCH_IMAGE_REGISTRIES = {"sglang_disagg"}


def card_isas(row):
    """The architectures a card is built for when its name says so: a MODEL_NAME or a Dockerfile
    with a gfx token (GLM-5.3-Flash-FP8-gfx942, vllm_disagg_gfx942_inference...) is that
    architecture's, whatever the catalog lists. None when the card names none."""
    env = row["run"].get("env_vars") or {}
    named = set(GFX.findall(f"{env.get('MODEL_NAME', '')} {row['run'].get('dockerfile_path', '')}"))
    return named or None


def for_isa(env, isa):
    """A connector's platform env for this architecture: a value that is a bare gfx name
    (MORI_GPU_ARCHS=gfx942) is the page's architecture. Everything else is unchanged."""
    return {k: (isa if re.fullmatch(GFX, v) else v) for k, v in env.items()}


def arch_build_args(dockerfile_text, isa):
    """Build args a Dockerfile needs for this architecture that MAD_SYSTEM_GPU_ARCHITECTURE alone
    does not give it: a BASE_DOCKER default named for another GPU family (sglang -mi30x on gfx950)."""
    found = re.search(r"^ARG BASE_DOCKER=(\S+)", dockerfile_text, re.M)
    family = IMAGE_FAMILY.get(isa)
    if not found or not family:
        return {}
    base = found.group(1)
    others = [f for f in IMAGE_FAMILY.values() if f != family and f"-{f}" in base]
    if not others:
        return {}
    for other in others:
        base = base.replace(f"-{other}", f"-{family}")
    return {"BASE_DOCKER": base}


def parse_dry_run(stdout):
    """The blocks the launcher's DRY_RUN prints: [{role, argv, env}] in order. An argv block is
    ===DRYRUN ... role=R=== argument lines ===END===; the environment follows as
    ===DRYENV...=== NAME=value lines ===ENDENV===."""
    blocks, current, mode = [], None, None
    for line in stdout.splitlines():
        if line.startswith("===DRYRUN "):
            current = {"role": re.search(r"role=(\S+?)(?:\s|=)", line).group(1), "argv": [], "env": {}}
            blocks.append(current)
            mode = "argv"
        elif line.startswith("===DRYENV"):
            mode = "env"
        elif line.startswith("===END"):
            mode = None
        elif mode == "argv" and current is not None:
            current["argv"].append(line)
        elif mode == "env" and current is not None and "=" in line:
            name, _, value = line.partition("=")
            if name.startswith(RECIPE_ENV_PREFIXES):
                current["env"][name] = value
    return blocks


def _sglang_commands(row, mode, isa, repo_root, warnings, run):
    """The same from sglang_disagg_mori_io_ep.sh, whose DRY_RUN prints each command as one line."""
    env = row["run"]["env_vars"]
    model = env["MODEL_NAME"]
    directory = os.path.join(repo_root, SGLANG_DIR)
    found = {}
    with tempfile.TemporaryDirectory() as home:
        for rank in (0, 1):
            run_env = {
                "PATH": os.environ.get("PATH", ""), "HOME": home,
                "MOONCAKE_COOKBOOK_PATH": directory, "DRY_RUN": "1", "MAD_SYSTEM_GPU_ARCHITECTURE": isa,
                "NODE_RANK": str(rank), "xP": "1", "yD": "1", "DP_MODE": mode["dp_mode"],
                "DRY_RUN_HOST_IP": PREFILL_IP if rank == 0 else DECODE_IP,
                "MODEL_NAME": model, "MODEL_PATH": f"/models/{model}",
                "MASTER_ADDR": PREFILL_IP, "IPADDRS": f"{PREFILL_IP},{DECODE_IP}",
                "SLURM_JOB_ID": "recipe", "USE_CX7_NICS": env.get("USE_CX7_NICS", "0"),
                "GLOO_SOCKET_IFNAME": SGLANG_IFNAME,  # else the launcher reads this machine's default route
                **({"KV_TRANSFER_BACKEND": "mooncake"} if mode["connector"] == "mooncake" else {}),
            }
            result = run(["bash", "sglang_disagg_mori_io_ep.sh"], cwd=directory, env=run_env)
            if result.returncode != 0:
                warnings.append(f"{row['name']}: sglang_disagg_mori_io_ep.sh DRY_RUN failed for node {rank}: {_failure(result)}")
                return None
            for block in parse_dry_run(result.stdout):
                block["env"].setdefault("GLOO_SOCKET_IFNAME", SGLANG_IFNAME)
                if block["role"] == "proxy":
                    found["router"] = block["argv"]
                    found["router_env"] = block["env"]
                elif block["role"] == "master":
                    found["prefill" if rank == 0 else "decode"] = block
    if not all(k in found for k in ("prefill", "decode", "router")):
        warnings.append(f"{row['name']}: sglang_disagg_mori_io_ep.sh DRY_RUN did not print the prefill, decode and router commands")
        return None
    # one line per command: split on whitespace only, so `$(seq 1 512)` stays as the launcher wrote it
    for key in ("prefill", "decode"):
        found[key]["argv"] = " ".join(found[key]["argv"]).split()
    found["router"] = " ".join(found["router"]).split()
    benchmark = {"combos": env.get("BENCHMARK_COMBINATIONS") or SGLANG_BENCH_DEFAULTS["combos"]}
    return {"family": "sglang", "prefill": found["prefill"], "decode": found["decode"], "router": found["router"],
            "router_env": found["router_env"], "connector": mode["connector"], "connector_env": {},
            "benchmark": benchmark, "model": model}


def _disagg_commands(row, isa, repo_root, warnings, run):
    """{prefill, decode, router, connector_env, ...} from the launcher's DRY_RUN on node ranks 0
    (prefill master and router) and 1 (decode master). The nodes' addresses are placeholders."""
    env = row["run"]["env_vars"]
    model = env["MODEL_NAME"]
    mode = disagg_mode(row, repo_root)
    repo_root = os.path.abspath(repo_root)  # the launcher runs from its own directory
    if mode["family"] == "sglang":
        return _sglang_commands(row, mode, isa, repo_root, warnings, run)
    platform_env = for_isa(connector_env(repo_root, mode["connector"]), isa)
    found = {}
    with tempfile.TemporaryDirectory() as home:
        for rank in (0, 1):
            run_env = {
                "PATH": os.environ.get("PATH", ""), "HOME": home,
                "NIXL_COOKBOOK_PATH": os.path.join(repo_root, DISAGG_DIR),
                "DRY_RUN": "1", "PY_BOOT_DEPS": "off",  # a dry run installs nothing
                "MAD_SYSTEM_GPU_ARCHITECTURE": isa,
                "NODE_RANK": str(rank), "xP": "1", "yD": "1",
                "CONNECTOR": mode["connector"], "WIDE_EP": mode["wide_ep"],
                "DRY_RUN_HOST_IP": PREFILL_IP if rank == 0 else DECODE_IP,
                "MODEL_NAME": model, "MODEL_PATH": f"/models/{model}",
                "MASTER_ADDR": PREFILL_IP, "IPADDRS": f"{PREFILL_IP},{DECODE_IP}",
                "GPUS_PER_NODE": "8", "SLURM_JOB_ID": "recipe", "PROXY_TYPE": "vllm_router",
                **({"EP_BACKEND": mode["ep_backend"]} if mode["ep_backend"] else {}),
                **platform_env,
            }
            result = run(["bash", "vllm_disagg.sh"], cwd=os.path.join(repo_root, DISAGG_DIR), env=run_env)
            if result.returncode != 0:
                warnings.append(f"{row['name']}: vllm_disagg.sh DRY_RUN failed for node {rank}: {_failure(result)}")
                return None
            for block in parse_dry_run(result.stdout):
                if block["role"] == "proxy":
                    found["router"] = block["argv"]
                    found["router_env"] = block["env"]
                elif block["role"] == "master":
                    found["prefill" if rank == 0 else "decode"] = block
    if not all(k in found for k in ("prefill", "decode", "router")):
        warnings.append(f"{row['name']}: vllm_disagg.sh DRY_RUN did not print the prefill, decode and router commands")
        return None
    benchmark = {"combos": env.get("BENCHMARK_COMBINATIONS") or BENCH_DEFAULTS["combos"]}
    return {"prefill": found["prefill"], "decode": found["decode"], "router": found["router"],
            "router_env": found["router_env"], "connector": mode["connector"], "connector_env": platform_env, "benchmark": benchmark, "model": model}


def extract_disagg(rows, repo_root, warnings, run=run_process):
    """{card name: {isa: {"disagg": commands, dockerfile...}}} for the two-node cards (see disagg_mode).

    The launcher's DRY_RUN runs once per architecture the card supports: its catalog products
    (skus), narrowed to the architecture its name or Dockerfile gives it (card_isas)."""
    found = {}
    for row in rows:
        if not disagg_mode(row, repo_root):
            continue
        named = card_isas(row)
        isas = sorted({recipes.ISA_OF[sku] for sku in row["skus"] if sku in recipes.ISA_OF})
        isas = [isa for isa in isas if named is None or isa in named]
        dockerfile_path = row["run"]["dockerfile_path"]
        with open(os.path.join(repo_root, dockerfile_path)) as f:
            raw = f.read()
        dockerfile = strip_license(raw)
        for isa in isas:
            commands = _disagg_commands(row, isa, repo_root, warnings, run)
            if commands is None:
                continue
            found.setdefault(row["name"], {})[isa] = {
                "dockerfile_path": dockerfile_path, "dockerfile": dockerfile, "disagg": commands,
                "build_args": arch_build_args(raw, isa)}
    return found


def extract(rows, repo_root, warnings, run=run_process):
    """{card name: {isa: commands}} for every single-node card.

    One `madengine` build dry run and one run dry run per architecture cover every card of that
    architecture. A card with a recipe mode also gets its server and benchmark commands, one
    `run_vllm.py --recipe` per card and architecture; if that fails the card keeps its container
    recipe and gets a warning. A card whose madengine dry run fails is left out, with a warning.
    """
    rows = [row for row in rows if single_node(row)]
    products = {}
    for row in rows:
        for sku in row["skus"]:
            if sku in recipes.ISA_OF:
                products.setdefault(recipes.ISA_OF[sku], sku)
    found = {}
    for isa, product in products.items():
        cards = {
            row["name"]: row
            for row in rows
            if any(recipes.ISA_OF.get(sku) == isa for sku in row["skus"])
        }
        if not cards:
            continue
        docker = _docker_commands(list(cards), isa, product, repo_root, warnings, run)
        for name, row in cards.items():
            if name not in docker:
                continue
            dockerfile_path = row["run"]["dockerfile_path"]
            with open(os.path.join(repo_root, dockerfile_path)) as f:
                dockerfile = strip_license(f.read())
            built = docker[name]["built_image"]
            entry = {
                "dockerfile_path": dockerfile_path,
                "dockerfile": dockerfile,
                "built_image": built,
                "build_command": docker[name]["build_command"],
                "run_options": run_options(docker[name]["run_command"], built),
            }
            if serving_mode(row, repo_root):
                serving = _serving_commands(row, isa, repo_root, warnings, run)
                if serving:
                    entry.update(serving)
            found.setdefault(name, {})[isa] = entry
    return found


def _row_arch_build_args(row, repo_root):
    """{isa: build args} that this card's Dockerfile needs beyond MAD_SYSTEM_GPU_ARCHITECTURE; only
    the architectures where there are some."""
    if row["registry"] not in ARCH_IMAGE_REGISTRIES:
        return {}
    try:
        with open(os.path.join(repo_root, row["run"]["dockerfile_path"])) as f:
            text = f.read()
    except (OSError, KeyError):
        return {}
    per_isa = {isa: arch_build_args(text, isa) for isa in IMAGE_FAMILY}
    return {isa: args for isa, args in per_isa.items() if args}


def attach(rows, repo_root, warnings, run=run_process):
    """Give each row that has a recipe mode its `oob` data (see extract); the rest are untouched."""
    found = extract(rows, repo_root, warnings, run=run)
    for name, by_isa in extract_disagg(rows, repo_root, warnings, run=run).items():
        found.setdefault(name, {}).update(by_isa)
    for row in rows:
        if row["name"] in found:
            row["oob"] = found[row["name"]]
        extra = _row_arch_build_args(row, repo_root)
        if extra:
            row["arch_build_args"] = extra
