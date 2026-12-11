"""
Run recipes for one registered model, per cluster type: the madengine command, and the
plain Docker (or sbatch) commands that reproduce what madengine does without it.

The Docker path follows madengine's ContainerRunner: build with the model's Dockerfile and
build context, run with its AMD security options and MAD_* environment, mount the MAD
checkout at /myworkspace, copy the model's script directory into the run directory and
invoke the script with the card's args. Two differences: madengine passes only the
requested GPUs' render nodes, which are host-specific, so the recipe passes /dev/dri and
limits a smaller run with HIP_VISIBLE_DEVICES; and it leaves out what madengine adds only
for profiling tools, pre-scripts and data providers (SYS_ADMIN, /dev/fuse, data mounts). SLURM multi-node cards
(distributed.launcher = slurm_multi) run their own launcher script, so their plain
recipe builds and pushes the image and submits that script with sbatch, as the
framework READMEs document. Opt-in multi-node configs (hidden from discovery by default)
get madengine's primus launcher on SLURM; registries that document a manual per-node run
(status.yaml k8s: manual) get that run as their Kubernetes recipe.

A third method, out-of-box (`oob`), lays the same run out by hand for single-node models: build
the image, start a container, then run the model inside it (vLLM also gets its server and
benchmark as separate steps). It exists only where `row["oob"]` has data for the GPU's architecture.
"""
import json
import os
import re
import shlex

DEFAULT_REPO = "ROCm/MAD"
ISA_OF = {"MI300X": "gfx942", "MI325X": "gfx942", "MI350X": "gfx950", "MI355X": "gfx950",
          "MI455X": "gfx1250"}
GPUS_PER_NODE = 8

# madengine's AMD `docker run` options (ContainerRunner.run_container) plus the GPU devices.
# SYS_ADMIN and /dev/fuse are not here: madengine adds them only for profiling tools,
# pre-scripts and FUSE data mounts, none of which a plain run uses.
DOCKER_RUN_OPTS = [
    "--network host --ipc=host -u root --group-add video",
    "--cap-add=SYS_PTRACE",
    "--security-opt seccomp=unconfined --security-opt apparmor=unconfined",
    "--device=/dev/kfd --device=/dev/dri",
]

HF_TOKEN_NOTE = "# Hugging Face token; required for gated models"

# (key, label, help) for the recipe page's cluster choice, in display order.
CLUSTERS = [
    ("local", "Single node", "Run on one machine with its GPUs."),
    ("slurm", "SLURM", "Submit from a SLURM login node; the job starts one container per node."),
    ("k8s", "Kubernetes", "Start the benchmark on each node yourself (Kubernetes pods or bare metal)."),
]


def is_multi_node(row):
    """A slurm_multi card: its own launcher script starts the containers, under SLURM only."""
    return row["run"]["launcher"] == "slurm_multi"


def clusters(row):
    """Cluster types this card has a recipe for."""
    dep = row["deployment"]
    keys = ["slurm" if dep["scheduler"] == "slurm" else "local"]
    if dep["k8s"] == "manual":
        keys.append("k8s")
    return keys


def unavailable(row):
    """{cluster: why there is no recipe for it}, shown next to the struck-through choice."""
    dep = row["deployment"]
    reasons = {}
    if dep["status"] == "opt-in":
        reasons["local"] = "the config is sized for two or more nodes."
    elif dep["scheduler"] == "slurm":
        reasons["local"] = "the launcher script needs a SLURM allocation, even on one node."
    else:
        reasons["slurm"] = "single-node model card."
    if dep["k8s"] != "manual":
        reasons["k8s"] = ("madengine's slurm_multi launcher is SLURM-only." if is_multi_node(row)
                          else "no Kubernetes recipe in MAD for this model.")
    return reasons


def needs_primus(row):
    return "primus" in row["dockerfile"].lower()


def image_name(row):
    return "mad/" + re.sub(r"[^a-z0-9.]+", "-", row["name"].lower()).strip("-")


def continued(head, parts, indent="  "):
    """'head \\\n  part \\\n  part' — one option group per line, like the vLLM recipes."""
    parts = [p for p in parts if p]
    if not parts:
        return head
    return head + " \\\n" + " \\\n".join(indent + p for p in parts)


def placeholder(value):
    return bool(re.fullmatch(r"<[^<>]+>", value.strip()))


def get_mad(row, ref=None, repo=DEFAULT_REPO):
    """Clone MAD; a frozen release pins the commit it was frozen from."""
    lines = [f"git clone https://github.com/{repo}.git", "cd " + repo.rsplit("/", 1)[-1]]
    if ref:
        lines.append(f"git checkout {ref}")
    if needs_primus(row):
        lines.append("git submodule update --init scripts/Primus   # Primus configs and launcher")
    return "\n".join(lines)


def script_invocation(scripts):
    """(directory to copy, command to run in it) — ContainerRunner's rules for 'scripts'."""
    if scripts.endswith(".sh"):
        return os.path.dirname(scripts), "bash " + os.path.basename(scripts)
    if scripts.endswith(".py"):
        return os.path.dirname(scripts), "python3 " + os.path.basename(scripts)
    return scripts, "bash run.sh"


def gpu_count(run):
    n = run["n_gpus"]
    return GPUS_PER_NODE if n in ("-1", "", "all") else int(n)


def nodes_label(n):
    return f"{n} node{'s' if n != 1 else ''}"


def is_xpyd(row):
    """Disaggregated prefill/decode card: its launcher takes the topology from xP and yD."""
    env = row["run"]["env_vars"]
    return is_multi_node(row) and "xP" in env and "yD" in env


# --------------------------------------------------------------------------- madengine


def madengine_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    tag = row["name"]
    steps = [
        {"title": "Get MAD and madengine", "code": get_mad(row, ref, repo) + "\npip install -r requirements.txt"},
    ]
    if not is_multi_node(row):
        steps.append({
            "title": "Run",
            "code": f"export MAD_SECRETS_HFTOKEN=<your-hf-token>   {HF_TOKEN_NOTE}\n"
                    + continued(f"madengine run --tags {tag}", ["--live-output"]),
            "note": f"madengine detects the {sku} ({ISA_OF[sku]}), builds the image, runs the benchmark and "
                    "appends the result to perf.csv in the MAD directory.",
        })
        return steps

    env = {k: v for k, v in row["run"]["env_vars"].items() if placeholder(v)}
    run_opts = ["--manifest-file build_manifest.json"]
    if env:
        run_opts.append("--additional-context " + shlex.quote(json.dumps({"env_vars": env})))
    # madengine sizes the allocation from slurm.nodes; it hands the card's args (-N 2 -n 2)
    # to the launcher script, not to sbatch, so the node count has to be in the context.
    slurm = {"partition": "<partition>", "nodes": row["nodes"]}
    build_context = {"slurm": slurm}
    extra = (row.get("arch_build_args") or {}).get(ISA_OF[sku], {})
    if extra:  # e.g. the sglang base image for this GPU family; madengine itself passes the architecture
        build_context["docker_build_arg"] = extra
    steps.append({
        "title": "Build on a compute node and push",
        "code": f"export MAD_SECRETS_HFTOKEN=<your-hf-token>   {HF_TOKEN_NOTE}\n" + continued(
            f"madengine build --tags {tag}",
            ["--registry <namespace>/<repo> --build-on-compute",
             "--additional-context " + shlex.quote(json.dumps(build_context))]),
        **({"note": f"docker_build_arg picks the {ISA_OF[sku]} base image; madengine passes MAD_SYSTEM_GPU_ARCHITECTURE itself."}
           if extra else {}),
    })
    steps.append({
        "title": f"Run on {nodes_label(row['nodes'])}",
        "code": continued(f"madengine run --tags {tag}", run_opts),
        "note": "Run from a SLURM login node and replace the <placeholders>. The launcher comes from the model "
                "card; slurm.nodes in the build context sets the node count.",
    })
    if is_xpyd(row):
        # A runtime slurm block replaces the manifest's, so it repeats the partition.
        context = {"slurm": {"partition": "<partition>", "nodes": 4}, "env_vars": {**env, "xP": "2", "yD": "2"}}
        steps.append({
            "title": "Other topologies: xP prefill + yD decode nodes",
            "code": continued(f"madengine run --tags {tag}", [
                "--manifest-file build_manifest.json", "--additional-context " + shlex.quote(json.dumps(context))]),
            "note": "slurm.nodes must equal xP + yD; this example runs 2 prefill and 2 decode nodes. "
                    "env_vars here override the card's xP=1 yD=1.",
        })
    return steps


# --------------------------------------------------------------------------- docker


def build_command(row, sku, image):
    run = row["run"]
    # The architecture, then what this Dockerfile needs for it beyond that (oob.arch_build_args); a
    # build arg the card sets itself wins.
    build_args = {"MAD_SYSTEM_GPU_ARCHITECTURE": ISA_OF[sku],
                  **(row.get("arch_build_args") or {}).get(ISA_OF[sku], {}), **run["build_args"]}
    return continued("docker build --network=host --pull", [
        f"-t {shlex.quote(image)}",
        f"-f {shlex.quote(run['dockerfile_path'])}",
        *(f"--build-arg {k}={shlex.quote(str(v))}" for k, v in build_args.items()),
        shlex.quote(run["context"]),
    ])


def container_script(row):
    """What madengine runs inside the container, as a `bash -c` script (one step per line)."""
    run = row["run"]
    script_dir, invoke = script_invocation(run["scripts"])
    steps = []
    if run["url"]:
        model_dir = run["url"].rstrip("/").split("/")[-1]
        steps.append(f"git clone {run['url']}")
    else:
        model_dir = "run_directory"
        steps.append(f"mkdir -p {model_dir}")
    steps.append(f"cp -vLR {script_dir}/. {model_dir}/")
    args = " ".join(shlex.quote(a) for a in shlex.split(run["args"])) if run["args"] else ""
    steps.append(f"cd {model_dir} && {invoke} {args}".rstrip())
    return "\n".join(["set -e"] + steps), model_dir


def docker_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    if is_multi_node(row):
        return slurm_steps(row, sku, ref, repo)
    run = row["run"]
    image = image_name(row)
    n = gpu_count(run)
    env = [
        f"-e MAD_MODEL_NAME={shlex.quote(row['name'])}",
        f"-e MAD_SYSTEM_GPU_ARCHITECTURE={ISA_OF[sku]}",
        f"-e MAD_SYSTEM_GPU_PRODUCT_NAME={shlex.quote('AMD Instinct ' + sku)}",
        f"-e MAD_SYSTEM_NGPUS={GPUS_PER_NODE} -e MAD_RUNTIME_NGPUS={n}",
    ]
    if n < GPUS_PER_NODE:
        env.append("-e HIP_VISIBLE_DEVICES=" + ",".join(str(i) for i in range(n)))
        # As madengine does: Ray in the vLLM images ignores HIP_VISIBLE_DEVICES unless this is cleared.
        env.append("-e RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=")
    if run["multiple_results"]:
        env.append(f"-e MAD_OUTPUT_CSV={shlex.quote(run['multiple_results'])}")
    env.append('-e MAD_SECRETS_HFTOKEN="$HF_TOKEN"')
    env += [f"-e {k}={shlex.quote(v)}" for k, v in run["env_vars"].items()]
    script, model_dir = container_script(row)
    run_cmd = continued("docker run --rm -it", [
        *DOCKER_RUN_OPTS,
        '-v "$PWD":/myworkspace -w /myworkspace',
        *env,
        image,
        # One command per line inside the quotes; the indent is whitespace to the inner shell.
        "bash -c " + shlex.quote(script).replace("\n", "\n    "),
    ])
    if run["multiple_results"]:
        result = f"Results are written to {model_dir}/{run['multiple_results']} in the MAD directory."
    else:
        result = "The script prints the result as a `performance: <value> <unit>` line."
    return [
        {"title": "Get MAD", "code": get_mad(row, ref, repo)},
        {"title": "Build the image", "code": build_command(row, sku, image)},
        {"title": "Run the benchmark", "code": f"export HF_TOKEN=<your-hf-token>   {HF_TOKEN_NOTE}\n{run_cmd}",
         "note": f"Uses {'all ' + str(n) if n == GPUS_PER_NODE else n} GPU{'s' if n > 1 else ''}. {result}"},
    ]


# --------------------------------------------------------------------------- out of the box

OOB_CONTAINER = "mad-oob"


def _model_run(row):
    """The card's script inside the container, as madengine runs it: copy the script directory
    next to the MAD checkout, then run the script with the card's args."""
    import oob  # oob imports this module for ISA_OF, so it cannot be imported at the top

    run = row["run"]
    script_dir, invoke = script_invocation(run["scripts"])
    if run["url"]:
        model_dir = run["url"].rstrip("/").split("/")[-1]
        setup = [f"git clone {run['url']}"]
    else:
        model_dir = "run_directory"
        setup = [f"mkdir -p {model_dir}"]
    setup += [f"cp -vLR {script_dir}/. {model_dir}/", f"cd {model_dir}"]
    groups = [" ".join(shlex.quote(t) for t in g) for g in oob.option_groups(shlex.split(run["args"] or ""))]
    return "\n".join(setup) + "\n" + continued(invoke, groups)


def _arch_note(sku, extra):
    """What makes the build and the run this GPU's: the architecture build arg, and any other the
    Dockerfile needs for it (the sglang base image is named for the GPU family)."""
    note = (f"Builds for {ISA_OF[sku]}: MAD_SYSTEM_GPU_ARCHITECTURE sets the GPU architecture of the "
            "image and of MoRI.")
    if extra.get("BASE_DOCKER"):
        note += f" BASE_DOCKER is the {extra['BASE_DOCKER'].rsplit('-', 1)[-1]} base image for {ISA_OF[sku]}."
    return note


def _by_hand(text):
    """The extracted commands name the two nodes PREFILL_NODE_IP and DECODE_NODE_IP; show them as
    the placeholders a person fills in."""
    import oob
    return text.replace(oob.PREFILL_IP, "<PREFILL_NODE_IP>").replace(oob.DECODE_IP, "<DECODE_NODE_IP>")


def _exports(env):
    """export lines; a value that is a node's address shows the placeholder, in quotes so that
    the shell does not read <...> as a redirection."""
    def value(v):
        shown = _by_hand(v)
        return f'"{shown}"' if shown != v else shlex.quote(v)
    return "\n".join(f"export {k}={value(v)}" for k, v in sorted(env.items()))


def disagg_oob_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    """The two-node run by hand, without SLURM: the prefill server and the router on node 0, the
    decode server on node 1, then the benchmark from node 0. The commands are the ones
    vllm_disagg.sh's DRY_RUN printed (oob.extract_disagg); the container options and the
    benchmark loop mirror run_xPyD_models.slurm and benchmark_xPyD.sh."""
    import oob

    data = row["oob"][ISA_OF[sku]]
    d = data["disagg"]
    image = image_name(row)
    model = d["model"]
    prefill_env, decode_env = d["prefill"]["env"], d["decode"]["env"]
    common = {k: v for k, v in prefill_env.items() if decode_env.get(k) == v}
    only = lambda env: {k: v for k, v in env.items() if k not in common}
    mori = d.get("connector", "moriio") == "moriio"
    # what the router adds to the prefill node's environment (rixl: UCX_TLS), as a prefix line
    router_env = {k: v for k, v in d.get("router_env", {}).items() if prefill_env.get(k) != v}
    container = continued(f"docker run -it --rm --name {OOB_CONTAINER}", [
        "--network host --ipc host --privileged -u root --group-add video",
        "--cap-add SYS_PTRACE --security-opt seccomp=unconfined",
        "--device /dev/kfd --device /dev/dri --device /dev/infiniband",
        "--shm-size 256G --ulimit memlock=-1:-1 --ulimit nofile=524288:524288",
        "-v <MODEL_DIR>:/models",
        *(f"-e {k}={shlex.quote(v)}" for k, v in d["connector_env"].items()),
        image,
        "bash",
    ])
    serve = lambda role: _by_hand(oob.format_command(shlex.join(d[role]["argv"])))
    router_port = d["router"][d["router"].index("--port") + 1]
    router = (_exports(router_env) + "\n\n" if router_env else "") + _by_hand(oob.format_command(shlex.join(d["router"])))
    combos = d["benchmark"]["combos"]
    warmup = oob.BENCH_DEFAULTS["warmup"]
    bench = "\n".join([
        f"MODEL=/models/{model}",
        f"PORT={router_port}",
        "",
        "# warmup",
        f"vllm bench serve --model $MODEL --backend vllm --host 127.0.0.1 --port $PORT --dataset-name random \\",
        f"  --random-input-len {warmup['isl']} --random-output-len {warmup['osl']} --random-prefix-len 0 \\",
        f"  --num-prompts {warmup['prompts']} --request-rate inf --ignore-eos --max-concurrency {warmup['con']}",
        "",
        "# sweep",
        f"for combo in {combos}; do",
        '  isl=${combo%/*}; osl=${combo#*/}',
        f"  for con in {oob.BENCH_DEFAULTS['con']}; do",
        "    prompts=$((con * 2)); [ \"$prompts\" -lt 16 ] && prompts=16",
        "    vllm bench serve --model $MODEL --backend vllm --host 127.0.0.1 --port $PORT --dataset-name random \\",
        "      --random-input-len $isl --random-output-len $osl --random-prefix-len 0 \\",
        "      --num-prompts $prompts --request-rate inf --ignore-eos --max-concurrency $con",
        "  done",
        "done",
    ])
    return [
        {"title": "Plan the two nodes",
         "code": "# Node 0 runs the prefill server and the router; node 1 runs the decode server.\n"
                 "# <PREFILL_NODE_IP>  node 0's address on the RDMA network\n"
                 "# <DECODE_NODE_IP>   node 1's address\n"
                 f"# <MODEL_DIR>        a directory on both nodes that holds {model}",
         "note": "Fill the three placeholders in below. This run needs no SLURM: you start a container on each node yourself. "
                 "The network settings below are the values MAD runs with. "
                 + ("Set MORI_RDMA_DEVICES, NCCL_IB_HCA, MORI_IB_GID_INDEX, NCCL_IB_GID_INDEX, MORI_RDMA_TC, MORI_RDMA_SL "
                    "and the *_SOCKET_IFNAME variables to your fabric's."
                    if mori else
                    "Set UCX_NET_DEVICES (the RDMA device and port) and NCCL_SOCKET_IFNAME to your fabric's. "
                    "This is tensor-parallel NIXL (NixlConnector): each node serves the whole model on its 8 GPUs, "
                    "the prefill node sends the KV cache to the decode node over RDMA. "
                    "The Dockerfile's own notes say NIXL with tensor parallel still has an open all-reduce issue on this image, "
                    "so treat it as less proven than the MoRI cards.")},
        {"title": "Get MAD", "code": get_mad(row, ref, repo)},
        {"title": "Dockerfile", "code": data["dockerfile"].rstrip("\n"),
         "note": f"{data['dockerfile_path']} in the MAD checkout. It builds vLLM, the "
                                    f"{'MoRI' if mori else 'NIXL/UCX'} transfer libraries and vllm-router."},
        {"title": "Build the image (both nodes)", "code": build_command(row, sku, image),
         "note": _arch_note(sku, data["build_args"])},
        {"title": "Start a container (both nodes)", "code": container,
         "note": f"The -e options are connectors/{'moriio' if mori else 'rixl'}.env, which MAD passes to every container."},
        {"title": "Set the environment (both nodes)", "code": _exports(common),
         "note": "Run these in the container's shell, once per shell you start a server or the router in."},
        {"title": "Start the decode server (node 1)", "code": (_exports(only(decode_env)) + "\n\n" if only(decode_env) else "") + serve("decode"),
         "note": "Stays in the foreground."},
        {"title": "Start the prefill server (node 0)", "code": (_exports(only(prefill_env)) + "\n\n" if only(prefill_env) else "") + serve("prefill"),
         "note": "Stays in the foreground. Wait until both servers log `Application startup complete.`"},
        {"title": "Start the router (node 0)",
         "code": ("# In a second terminal on node 0:\n"
                  f"docker exec -it {OOB_CONTAINER} bash\n\n# Then, in that shell:\n" + router),
         "note": ("The servers register with the router at the discovery address." if mori else
                  "The router reaches the two servers at the addresses given with --prefill and --decode.")},
        {"title": "Run the benchmark (node 0)",
         "code": ("# In a third terminal on node 0:\n"
                  f"docker exec -it {OOB_CONTAINER} bash\n\n# Then, in that shell:\n" + bench),
         "note": "The same warmup and concurrency sweep MAD runs. MAD also times each step out and writes the results to perf.csv; "
                 "here you read each `vllm bench serve` summary."},
    ]


def _sglang_text(tokens):
    """A one-line sglang command from the launcher, laid out one option group per line. `$(seq 1 N)`
    stays as the launcher wrote it: the shell that runs the recipe expands it, as the launcher's eval does."""
    import oob
    text = " ".join(tokens)
    seqs = re.findall(r"\$\(seq \d+ \d+\)", text)
    for i, expr in enumerate(seqs):
        text = text.replace(expr, f"@@SEQ{i}@@", 1)
    laid_out = oob.format_command(text)
    for i, expr in enumerate(seqs):
        laid_out = laid_out.replace(f"@@SEQ{i}@@", expr)
    return _by_hand(laid_out)


def sglang_disagg_oob_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    """The two-node sglang run by hand: the prefill server and the router on node 0, the decode
    server on node 1, then the benchmark from node 0. The commands are the ones
    sglang_disagg_mori_io_ep.sh's DRY_RUN printed (oob.extract_disagg); the container options
    mirror run_xPyD_models.slurm and the benchmark loop mirrors benchmark_xPyD.sh."""
    import oob

    data = row["oob"][ISA_OF[sku]]
    d = data["disagg"]
    image = image_name(row)
    model = d["model"]
    mori = d["connector"] == "mori"
    prefill_env, decode_env = d["prefill"]["env"], d["decode"]["env"]
    common = {k: v for k, v in prefill_env.items() if decode_env.get(k) == v}
    only = lambda env: {k: v for k, v in env.items() if k not in common}
    container = continued(f"docker run -it --rm --name {OOB_CONTAINER}", [
        "--network host --ipc host --privileged --group-add video",
        "--cap-add SYS_PTRACE --security-opt seccomp=unconfined",
        "--device /dev/kfd --device /dev/dri --device /dev/infiniband",
        "--shm-size 64G",
        "-v <MODEL_DIR>:/models",
        image,
        "bash",
    ])
    env_step = _exports(common) + (
        "\n\n# The launcher also puts the image's AITER on the path and starts in the sglang checkout:\n"
        "[ -d /sgl-workspace/aiter ] && export PYTHONPATH=/sgl-workspace/aiter:${PYTHONPATH:-}\n"
        "cd /sgl-workspace/sglang")
    with_env = lambda env, text: (_exports(env) + "\n\n" if env else "") + text
    router_port = d["router"][d["router"].index("--port") + 1]
    combos = d["benchmark"]["combos"]
    warm, sweep = oob.SGLANG_BENCH_DEFAULTS["warmup"], oob.SGLANG_BENCH_DEFAULTS
    bench_serving = ("python3 -m sglang.bench_serving --model $MODEL --backend sglang --host 127.0.0.1 --port $PORT "
                     "--dataset-name random --random-range-ratio 1.0 --pd-separated")
    bench = "\n".join([
        f"MODEL=/models/{model}",
        f"PORT={router_port}",
        "",
        "# warmup",
        f"{bench_serving} \\",
        f"  --random-input {warm['isl']} --random-output {warm['osl']} --max-concurrency {warm['con']} --num-prompt {warm['prompts']}",
        "",
        "# sweep",
        f"for combo in {combos}; do",
        '  isl=${combo%/*}; osl=${combo#*/}',
        f"  for con in {sweep['con']}; do",
        "    prompts=$((con * 2)); [ \"$prompts\" -lt 16 ] && prompts=16",
        f"    {bench_serving} \\",
        "      --random-input $isl --random-output $osl --max-concurrency $con --num-prompt $prompts",
        "  done",
        "done",
    ])
    backend = "MoRI IO" if mori else "Mooncake"
    return [
        {"title": "Plan the two nodes",
         "code": "# Node 0 runs the prefill server and the router; node 1 runs the decode server.\n"
                 "# <PREFILL_NODE_IP>  node 0's address on the RDMA network\n"
                 "# <DECODE_NODE_IP>   node 1's address\n"
                 f"# <MODEL_DIR>        a directory on both nodes that holds {model}",
         "note": "Fill the three placeholders in below. This run needs no SLURM: you start a container on each node yourself. "
                 f"KV cache moves between the nodes with the {backend} transfer backend. "
                 "The RDMA settings below are the values MAD runs with. Set --disaggregation-ib-device and the "
                 "IB_DEVICES, NCCL_IB_HCA, MORI_RDMA_DEVICES, NCCL_IB_GID_INDEX and *_SOCKET_IFNAME variables to your fabric's "
                 "(the launcher takes the socket interface from the default route; eth0 stands in here)."},
        {"title": "Get MAD", "code": get_mad(row, ref, repo)},
        {"title": "Dockerfile", "code": data["dockerfile"].rstrip("\n"),
         "note": f"{data['dockerfile_path']} in the MAD checkout. It is the SGLang image with MoRI and sglang-router; MAD runs the {backend} cards in it."},
        {"title": "Build the image (both nodes)", "code": build_command(row, sku, image),
         "note": _arch_note(sku, data["build_args"])},
        {"title": "Start a container (both nodes)", "code": container},
        {"title": "Set the environment (both nodes)", "code": env_step,
         "note": "Run these in the container's shell, once per shell you start a server or the router in."},
        {"title": "Start the decode server (node 1)", "code": with_env(only(decode_env), _sglang_text(d["decode"]["argv"])),
         "note": "Stays in the foreground. It is ready when the log shows `The server is fired up and ready to roll!`"},
        {"title": "Start the prefill server (node 0)", "code": with_env(only(prefill_env), _sglang_text(d["prefill"]["argv"])),
         "note": "Stays in the foreground. Wait for the same line on both servers before you start the router."},
        {"title": "Start the router (node 0)",
         "code": ("# In a second terminal on node 0:\n"
                  f"docker exec -it {OOB_CONTAINER} bash\n\n# Then, in that shell:\n" + _sglang_text(d["router"])),
         "note": "The router sends each request to a prefill server, then to the decode server. MAD runs one prefill server "
                 "and gives the router no bootstrap port; with more than one, upstream gives each its own: "
                 "`--prefill <url> <bootstrap-port>`, matching the server's `--disaggregation-bootstrap-port`."},
        {"title": "Run the benchmark (node 0)",
         "code": ("# In a third terminal on node 0:\n"
                  f"docker exec -it {OOB_CONTAINER} bash\n\n# Then, in that shell:\n" + bench),
         "note": "The same warmup and concurrency sweep MAD runs, without its pauses between runs. MAD also writes the results to "
                 "perf.csv; here you read each `sglang.bench_serving` summary."},
    ]


def oob_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    """The run by hand: build the image, start a container, then run the model inside it.

    A model with a recipe mode (vLLM) gets its server and benchmark as separate steps; any other
    model runs its own script. The commands are the ones oob.extract took from madengine's dry
    runs and the model's recipe mode; this only lays them out."""
    import oob  # oob imports this module for ISA_OF, so it cannot be imported at the top

    data = row["oob"][ISA_OF[sku]]
    if "disagg" in data:
        if data["disagg"].get("family") == "sglang":
            return sglang_disagg_oob_steps(row, sku, ref, repo)
        return disagg_oob_steps(row, sku, ref, repo)
    image = image_name(row)
    # `vllm serve` and `vllm bench serve` read no MAD_* variable: run_vllm.py --recipe already
    # applied the architecture and the benchmark when it wrote them, and HF_TOKEN is what vLLM
    # reads. A card that runs its own script (no server_cmd) still needs them.
    options = oob.for_product(data["run_options"], sku)
    token = ['-e MAD_SECRETS_HFTOKEN="$HF_TOKEN"']
    if "server_cmd" in data:
        options, token = oob.without_mad_env(options), []
    container = continued(f"docker run -it --rm --name {OOB_CONTAINER}", [
        *options,
        '-v "$PWD":/myworkspace -w /myworkspace',
        "-e HF_TOKEN",
        *token,
        image,
        "bash",
    ])
    steps = [
        {"title": "Get MAD", "code": get_mad(row, ref, repo)},
        {"title": "Dockerfile", "code": data["dockerfile"].rstrip("\n"),
         "note": f"{data['dockerfile_path']} in the MAD checkout. It is the image the benchmark runs in."},
        {"title": "Build the image", "code": oob.build_command(data["build_command"], data["built_image"], image)},
        {"title": "Start a container",
         "code": f"export HF_TOKEN=<your-hf-token>   {HF_TOKEN_NOTE}\n{container}",
         "note": "Gives the container all GPUs and mounts the current directory at /myworkspace."},
    ]
    if "server_cmd" not in data:
        steps.append({
            "title": "Run the model",
            "code": _model_run(row),
            "note": "The script prints a `performance: <value> <unit>` line, which is the result. "
                    f"Its results file is {row['run']['multiple_results']}.",
        })
        return steps
    ready = {  # what shows that the server can take requests, as the card's own runner waits for it
        "vllm": "the log shows `Application startup complete.`",
        "sglang": "`curl -s http://localhost:8000/health` answers",
    }.get(row["registry"], "`curl -s http://localhost:8000/v1/models` answers")
    server_note = ("Run this inside the container, in the shell the previous step opened. It stays in the "
                   f"foreground: start the benchmark once {ready}")
    if data["omitted"]:
        server_note += (f" The card's config has {data['omitted']} more server "
                        f"setup{'s' if data['omitted'] > 1 else ''}, not shown here.")
    warmups = data.get("warmup_cmds") or []
    commands = []
    for index, cmd in enumerate(data["bench_cmds"]):
        if index < len(warmups) and warmups[index]:
            commands.append(oob.format_command(warmups[index]))
        commands.append(oob.format_command(cmd))
    benchmark = "\n\n".join(commands)
    bench_note = (f"Results are saved as {', '.join(data['result_filenames'])} in /myworkspace, which is the "
                  "directory you started the container from.")
    if any(warmups):
        bench_note += (" The command before each benchmark is the warmup MAD runs first, so compilation "
                       "is not part of the measured time.")
    steps += [
        {"title": "Start the model server", "code": oob.format_command(data["server_cmd"]), "note": server_note},
        {"title": "Run the benchmark",
         "code": ("# In a second terminal, open a shell in the running container:\n"
                  f"docker exec -it {OOB_CONTAINER} bash\n\n"
                  "# Then, in that shell:\n" + benchmark),
         "note": bench_note},
    ]
    return steps


def slurm_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    run = row["run"]
    image = "<registry>/<repo>:" + image_name(row).split("/", 1)[1]
    # Submit from the registry directory (the launchers find their helpers via
    # SLURM_SUBMIT_DIR), naming the script relative to it.
    submit_dir = os.path.join("scripts", row["registry"])
    script = os.path.relpath(run["scripts"], submit_dir)
    # The launchers start one container per node from DOCKER_IMAGE_NAME, except Large-EP's, which
    # reads DOCKER_IMAGE and has the card pin it to a prebuilt image.
    image_vars = ["DOCKER_IMAGE_NAME"] + (["DOCKER_IMAGE"] if "DOCKER_IMAGE" in run["env_vars"] else [])
    exports = [f"export {k}={shlex.quote(image)}" for k in image_vars]
    exports += [f"export {k}={shlex.quote(v)}" for k, v in run["env_vars"].items() if k not in image_vars]
    exports.append(f"export MAD_MODEL_NAME={shlex.quote(row['name'])}")
    if row["registry"] == "vllm_dissag":
        # connectors/*.env pins MORI_GPU_ARCHS=gfx942 (a submit-time export wins): name this GPU's.
        exports.append(f"export MORI_GPU_ARCHS={ISA_OF[sku]}")
    if run["multiple_results"]:
        exports.append(f"export MAD_OUTPUT_CSV={shlex.quote(run['multiple_results'])}")
    sbatch_opts = run["args"] or f"-N {row['nodes']} -n {row['nodes']}"
    steps = [
        {"title": "Get MAD", "code": get_mad(row, ref, repo)},
        {"title": "Build and push an image every node can pull",
         "code": build_command(row, sku, image) + f"\ndocker push {shlex.quote(image)}"},
        {"title": f"Submit the {row['nodes']}-node job",
         "code": f"cd {submit_dir}\n" + "\n".join(exports)
                 + f"\nsbatch -p <partition> {sbatch_opts} {script}",
         "note": "Replace the <placeholders>. See the framework guide for node, NIC and shared-storage "
                 "prerequisites."},
    ]
    if is_xpyd(row):
        steps.append({
            "title": "Other topologies: xP prefill + yD decode nodes",
            "code": f"export xP=2 yD=2\nsbatch -p <partition> -N $((xP + yD)) -n $((xP + yD)) {script}",
            "note": "Run in the same shell as the previous step; the launcher reads xP and yD from the environment.",
        })
    return steps


# --------------------------------------------------------------------------- opt-in multi-node


def opt_in_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    """madengine's primus launcher on SLURM for a config discovery hides unless its switch is set."""
    # --config_path x or --config_path=x, as collect.arg_value reads it.
    config = re.search(r"(?:^|\s)--config_path[\s=]+(\S+)", row["run"]["args"]).group(1)
    context = {
        "slurm": {"partition": "<partition>", "nodes": "<nodes>", "gpus_per_node": GPUS_PER_NODE},
        "distributed": {"launcher": "primus", "nnodes": "<nodes>", "nproc_per_node": GPUS_PER_NODE,
                        "primus": {"config_path": config}},
    }
    # <nodes> is a number to fill in, not a string.
    context_json = json.dumps(context, indent=2).replace('"<nodes>"', "<nodes>")
    switch = row["deployment"]["switch"]
    return [
        {"title": "Get MAD and madengine", "code": get_mad(row, ref, repo) + "\npip install -r requirements.txt"},
        {"title": "Describe the multi-node run",
         "code": f"cat > multinode.json <<'EOF'\n{context_json}\nEOF",
         "note": "Replace <partition>, and <nodes> with 2 or more in both places; the config's dcn_* = -1 axes "
                 "scale with the node count."},
        {"title": "Build on a compute node and push",
         "code": f"export {switch}=1   # discover the multi-node-only configs\n"
                 f"export MAD_SECRETS_HFTOKEN=<your-hf-token>   {HF_TOKEN_NOTE}\n"
                 + continued(f"madengine build --tags {row['name']}",
                             ["--registry <namespace>/<repo> --build-on-compute",
                              "--additional-context-file multinode.json"])},
        {"title": "Run",
         "code": "madengine run --manifest-file build_manifest.json",
         "note": "Experimental: MAD does not validate this config. On multi-node MaxText, Primus may apt-install "
                 "InfiniBand packages inside the container; madengine warns when it detects this."},
    ]


# --------------------------------------------------------------------------- manual per-node


def kvcache_manual_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    """run_node.sh on each of the two nodes, the readme's path for Kubernetes and bare metal."""
    env = row["run"]["env_vars"]
    image = "<registry>/<repo>:" + image_name(row).split("/", 1)[1]
    bench = "/workspace/kvcache_transfer_bench"
    run_cmd = continued("docker run --rm", [
        "--device /dev/dri --device /dev/kfd --device /dev/infiniband",
        '--network host --hostname "$(hostname)" --add-host "$(hostname):$(hostname -I | awk \'{print $1}\')"',
        "--ipc host --group-add video --cap-add SYS_PTRACE --privileged=true",
        "--security-opt seccomp=unconfined --ulimit memlock=-1:-1 --shm-size 64G",
        f'-v /sys:/sys -v "$PWD/scripts/{row["registry"]}":{bench}',
        "-e JOB_ID",
        shlex.quote(image),
        f"{bench}/scripts/run_node.sh",
        "--node1 <target-hostname> --node2 <initiator-hostname>",
        f"--kv-cache-test-path {bench} --shared-folder {bench}",
        f"--backends {shlex.quote(env.get('BENCH_BACKENDS', 'all'))}"
        f" --start-size {env.get('START_SIZE', '4096')} --stop-size {env.get('STOP_SIZE', '1073741824')}",
        f"--ibdevice {env.get('IBDEVICE', 'mlx5_0')} --sync-port {env.get('SYNC_PORT', '9999')}",
        f"--model-name {shlex.quote(env.get('BENCH_MODEL_NAME', row['name'].rsplit('/', 1)[-1]))}",
    ])
    return [
        {"title": "Get MAD on storage both nodes mount", "code": get_mad(row, ref, repo)},
        {"title": "Build and push an image both nodes can pull",
         "code": build_command(row, sku, image) + f"\ndocker push {shlex.quote(image)}"},
        {"title": "Run on both nodes",
         "code": "export JOB_ID=<same-id-on-both-nodes>   # names the shared results folder\n" + run_cmd,
         "note": "Run the same command from the MAD directory on each node. The node whose hostname is --node1 "
                 "is the target, the other the initiator; results land in shared/results_<JOB_ID>. On Kubernetes, "
                 "run it in one privileged pod per node with host networking, /dev/infiniband and the shared "
                 "volume (e.g. a PVC)."},
    ]


# Registries with `k8s: manual` in status.yaml, and the recipe for their manual run.
MANUAL_STEPS = {"kvcache_transfer_bench": kvcache_manual_steps}


def recipe(row, sku, ref=None, repo=DEFAULT_REPO):
    """{cluster: {method: steps}} for one model on one GPU product; `ref` pins the MAD commit (frozen releases)."""
    dep = row["deployment"]
    if dep["status"] == "opt-in":
        out = {"slurm": {"madengine": opt_in_steps(row, sku, ref, repo)}}
    else:
        out = {clusters(row)[0]: {
            "madengine": madengine_steps(row, sku, ref, repo),
            "docker": docker_steps(row, sku, ref, repo),
        }}
        if ISA_OF[sku] in row.get("oob", {}):
            out[clusters(row)[0]]["oob"] = oob_steps(row, sku, ref, repo)
    if dep["k8s"] == "manual":
        out["k8s"] = {"docker": MANUAL_STEPS[row["registry"]](row, sku, ref, repo)}
    return out


def differences(by_sku, sku):
    """What the recipe for `sku` does differently from the same variant's recipe on the other architectures.

    `by_sku` maps product -> card row. Products that share an ISA (MI300X/MI325X) run the same recipe, so
    only other ISAs are compared. Returns short sentences; empty when nothing differs."""
    row, isa = by_sku[sku], ISA_OF[sku]
    notes = []
    others = {}
    for other, orow in by_sku.items():
        if ISA_OF[other] != isa:
            others.setdefault(ISA_OF[other], (other, orow))
    for oisa, (other, orow) in sorted(others.items()):
        if orow["name"] != row["name"]:
            notes.append(f"Runs card {row['name']}; {oisa} ({other}) uses {orow['name']}.")
        if orow["image"] != row["image"]:
            notes.append(f"Base image {row['image']}; {oisa} uses {orow['image']}.")
        if orow["rocm"] != row["rocm"]:
            notes.append(f"ROCm {row['rocm']}; {oisa} uses {orow['rocm']}.")
        mine, theirs = row.get("arch_build_args", {}).get(isa), row.get("arch_build_args", {}).get(oisa)
        if mine != theirs:
            notes.append(f"Image build arguments for {isa} differ from {oisa}: {mine or 'defaults'} vs {theirs or 'defaults'}.")
        if row.get("oob", {}).get(isa) != row.get("oob", {}).get(oisa) and isa in row.get("oob", {}):
            notes.append(f"The out-of-box commands are generated for {isa}; {oisa} gets its own.")
    return notes
