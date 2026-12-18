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

A fourth method, uni-docker (`unidocker`), shows the `madengine run` command that carries the
uni-docker --additional-context. It exists only for a single-node model whose model card builds
from docker/global_univ2.* (unidocker_display_eligibility).
"""
import json
import os
import re
import shlex
from pathlib import Path

import yaml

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

# CONFIG_ENABLE_UNIDOCKER_DISPLAY_CMDS = 1 adds the uni-docker recipe (method `unidocker`), which
# holds the uni-docker `madengine run` steps, to a single-node model whose model card builds from
# docker/global_univ2.* (unidocker_display_eligibility); 0 adds the uni-docker recipe to no model.

CONFIG_ENABLE_UNIDOCKER_DISPLAY_CMDS = 1


def unidocker_display_eligibility(row):
    """
    Decide whether one model gets the uni-docker recipe, which displays the uni-docker `madengine run` steps.

    A model is eligible when the `dockerfile` field of its entry in scripts/<registry>/models.json
    names the uni-docker Dockerfile, docker/global_univ2.*; any other model gets 0, which turns
    CONFIG_ENABLE_UNIDOCKER_DISPLAY_CMDS off for that model only.

    Input:
        row: snapshot row of the model, dict
            dockerfile: `dockerfile` field of the model card, as a path from the MAD checkout
                without the .ubuntu.amd.Dockerfile ending (docker/global_univ2), str
            ...
    Output:
        unidocker_display_enabled: CONFIG_ENABLE_UNIDOCKER_DISPLAY_CMDS for a model on
            docker/global_univ2.*; 0 for any other model, int
    """
    if not re.fullmatch(r"docker/global_univ2(\..*)?", row["dockerfile"]):
        return 0
    return CONFIG_ENABLE_UNIDOCKER_DISPLAY_CMDS


# CONFIG_ENABLE_DYN_CMD_IMAGE_SPEC = 1 adds the BUILD CONFIGURATION drop-down list and its text boxes
# below Method on the recipe page of a model that a compat/rocm.yaml `verified:` entry selects by
# its `scope` and `tag`. On that recipe page the madengine recipe of a single-node model also names
# its run step "Run (madengine)", and the build configuration picked in the drop-down list fills
# the mapped fields of the "Build the image" step of the Docker recipe and of the steps of the
# uni-docker recipe. 0 leaves the recipe page as it was.

CONFIG_ENABLE_DYN_CMD_IMAGE_SPEC = 1

# `tag` of a compat/rocm.yaml `verified:` entry that selects every model card of its `scope`.

BUILD_CONFIG_TAG_ALL = "all"

# Field of a compat/rocm.yaml `verified:` entry in the earlier format, mapped to the field that
# took its place in the latest format; a build configuration carries it under the latest name.

BUILD_CONFIG_RENAMED_FIELDS = {"docker": "base"}

# Field of a compat/rocm.yaml `verified:` entry that no build configuration carries, so it gets
# no text box and fills no command.

BUILD_CONFIG_IGNORED_FIELDS = ("contents",)

# Field that gather_build_configs adds after the fields of the compat/rocm.yaml `verified:` entries:
# the first BUILD_CONFIG_COMMIT_LENGTH characters of the last commit of the MAD checkout.

BUILD_CONFIG_COMMIT_FIELD = "commit6"
BUILD_CONFIG_COMMIT_LENGTH = 6

# docker_build_arg values the uni-docker command shows when no jsonlib file matches the model.

UNI_DOCKER_STATIC_DOCKER_ARGS = {
    "BASE_DOCKER": "<placeholder>",
    "COMPONENT_RELEASE_URL_THEROCK": "<placeholder>",
    "COMPONENT_REPOS": "<placeholder>",
    "PIP_PREREQS_EXTRA": "<placeholder>",
}

# Titles of the uni-docker steps, in display order; every step shows the same command.

UNI_DOCKER_STEP_TITLES = ("Run (uni-docker option 2: fully formed madengine command)",)

# Build configuration field (text box label) mapped to the key path, inside the --additional-context
# value of the uni-docker `madengine run` command, that takes the value of that field. A key path
# keeps the value of the context where the build configuration has no value for its field, and a
# key path left with no value, or with a <placeholder>, is not displayed in the command.

MAP_BUILD_CONFIG_FIELD_TO_UNIDOCKER = {
    "base": ("docker_build_arg", "BASE_DOCKER"),
    "component_release_url_therock": ("docker_build_arg", "COMPONENT_RELEASE_URL_THEROCK"),
    "component_release_url_legacy": ("docker_build_arg", "COMPONENT_RELEASE_URL_LEGACY"),
    "pip_prereqs_extra": ("docker_build_arg", "PIP_PREREQS_EXTRA"),
    "component_repos": ("docker_build_arg", "COMPONENT_REPOS"),
}

# Build configuration field (text box label) mapped to the `docker build` command line argument
# that the value of that field follows in the "Build the image" step of the Docker recipe; an
# argument that the model card sets as well keeps its place, any other comes after them.

MAP_BUILD_CONFIG_FIELD_TO_DOCKER_BUILD_RUN = {
    "rocm": "--build-arg ROCM=",
    "base": "--build-arg BASE_DOCKER=",
}

# Stands for the value of one build configuration field inside the `build_config_code` of a step;
# dashboard/templates/recipe.html.j2 replaces it with the value of that field in the build
# configuration picked in the drop-down list.

BUILD_CONFIG_TOKEN = "<build-config:{}>"

# File in a model's registry directory (scripts/<registry>/) whose components give the wheel URLs
# of the uni-docker command, and the docker_build_arg key that carries those wheel URLs.

IMAGE_SPEC_FILE_NAME = "image_spec.yaml"
COMPONENT_RELEASE_URL_BUILD_ARG = "COMPONENT_RELEASE_URL_THEROCK"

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


def resolve_uni_docker_additional_context(tag, jsonlib_directory="jsonlib"):
    """
    Resolve the --additional-context value of the uni-docker `madengine run` command for one model.

    Input:
        tag: model name; its last "/" segment is matched against jsonlib file names, str
        jsonlib_directory: directory searched recursively for *.json context files; a relative
            path is taken from the MAD checkout that holds this module, str
    Output:
        uni_docker_context: value passed to --additional-context, dict
            docker_build_arg: Docker build argument name mapped to its value, dict
            ...
        uni_docker_context_source: where uni_docker_context came from, shown in the step note, str
    """
    jsonlib_path = Path(__file__).resolve().parents[2] / jsonlib_directory
    tag_token = tag.rsplit("/", 1)[-1]
    file_name_pattern = re.compile(rf"(^|_){re.escape(tag_token)}(_|\.)")

    # The first jsonlib file, in sorted path order, whose name holds the tag token as a whole
    # "_"-delimited token supplies the context; a missing directory leaves no candidates.

    candidate_files = sorted(jsonlib_path.rglob("*.json")) if jsonlib_path.is_dir() else []
    matched_files = [candidate_file for candidate_file in candidate_files
                     if file_name_pattern.search(candidate_file.name)]

    # A matched file that cannot be read or parsed falls back to the static placeholders,
    # so the recipe page still shows a complete command.

    if matched_files:
        try:
            with matched_files[0].open("r", encoding="utf-8") as jsonlib_file:
                return json.load(jsonlib_file), f"resolved from {matched_files[0].as_posix()}"
        except (OSError, ValueError):
            pass
    return ({"docker_build_arg": dict(UNI_DOCKER_STATIC_DOCKER_ARGS)},
            "resolved from static placeholder docker_build_arg values")


def customize_uni_docker_cmd(row, uni_docker_context, uni_docker_context_source, repo_root=None):
    """
    Customize the --additional-context value of the uni-docker `madengine run` command for one model.

    A model whose registry directory holds image_spec.yaml gets COMPONENT_RELEASE_URL_THEROCK formed
    from that file by collect.component_release_urls; any other model keeps its context as given.

    Input:
        row: snapshot row of the model, dict
            registry: directory of the model under scripts/, looked up for image_spec.yaml, str
            ...
        uni_docker_context: value passed to --additional-context before the customization, dict
            docker_build_arg: Docker build argument name mapped to its value, dict
            ...
        uni_docker_context_source: where uni_docker_context came from, shown in the step note, str
        repo_root: MAD checkout that holds scripts/ and compat/rocm.yaml; the checkout of this
            module when not given, str
    Output:
        uni_docker_context: value passed to --additional-context after the customization, dict
            docker_build_arg: Docker build argument name mapped to its value, dict
            ...
        uni_docker_context_source: where uni_docker_context came from, naming image_spec.yaml
            when it formed COMPONENT_RELEASE_URL_THEROCK, str
    """
    import collect  # collect imports this module through oob, so it cannot be imported at the top

    image_spec_relative_path = os.path.normpath(os.path.join("scripts", row["registry"], IMAGE_SPEC_FILE_NAME))
    image_spec_path = os.path.join(repo_root or collect.REPO_ROOT, image_spec_relative_path)
    if not os.path.isfile(image_spec_path):
        return uni_docker_context, uni_docker_context_source

    # The wheel URLs of the image_spec.yaml components replace COMPONENT_RELEASE_URL_THEROCK in a
    # copy of the context, so the context the caller holds (jsonlib file or placeholders) stays as read.

    docker_build_arguments = dict(uni_docker_context.get("docker_build_arg") or {})
    docker_build_arguments[COMPONENT_RELEASE_URL_BUILD_ARG] = collect.component_release_urls(image_spec_path)
    customized_context = dict(uni_docker_context, docker_build_arg=docker_build_arguments)
    return (customized_context,
            f"{uni_docker_context_source}, with {COMPONENT_RELEASE_URL_BUILD_ARG} formed from {image_spec_relative_path}")


def gather_build_configs(repo_root=None, model_rows=None):
    """
    Gather the build configurations of the BUILD CONFIGURATION drop-down list of a model recipe page.

    A build configuration is one {} entry under the top-level `verified:` key of compat/rocm.yaml,
    as merged from branch pr-341. `scope` and `tag` of an entry decide the recipe pages that display
    it: `scope` is the scripts/<scope> directory of the model cards, and `tag` is `all` (or missing)
    for every model card of that directory, or a comma separated list of model card names for the
    recipe pages of those model cards. An entry of the latest format has no `scope`; its `framework`
    is the scripts/ directory then. A `docker` field is gathered as `base` (BUILD_CONFIG_RENAMED_FIELDS)
    and the BUILD_CONFIG_IGNORED_FIELDS fields are left out. An entry of the latest format names its
    image by `rocm`, `framework` and `image`; its `base` is the `base` of that image in the file that
    `releases` of compat/rocm.yaml lists for `rocm` (compat/rocm-<rocm>.yaml). Every build configuration
    ends with the BUILD_CONFIG_COMMIT_FIELD field, which no entry carries: the last commit of the MAD checkout.

    Input:
        repo_root: MAD checkout that holds compat/rocm.yaml and whose last commit fills
            BUILD_CONFIG_COMMIT_FIELD; the checkout of this module when not given, str
        model_rows: snapshot rows of the model cards of one recipe page; every `verified:` entry is
            gathered when not given, list of dict
            registry: directory of the model card under scripts/, compared with `scope`, or with
                `framework` for an entry without `scope`, str
            name: model card name, compared with the names in `tag` with and without its
                <registry>/ prefix, str
            ...
    Output:
        build_configs: field names, then one build configuration per displayed `verified:` entry;
            empty when compat/rocm.yaml is missing or no entry is displayed, list of list of str
            build_configs[0]: field names found inside the {} of all entries, in first-seen order
                (framework, tag, scope, gfx, base, evidence, rocm, image), then BUILD_CONFIG_COMMIT_FIELD (commit6)
            build_configs[1:]: values of one displayed entry each, in the field order of
                build_configs[0]; "" where the entry does not have the field, and the first
                BUILD_CONFIG_COMMIT_LENGTH characters of the last commit of the MAD checkout last
    """
    import collect  # collect imports this module through oob, so it cannot be imported at the top

    compatibility_matrix_path = os.path.join(repo_root or collect.REPO_ROOT, collect.COMPATIBILITY_MATRIX_RELATIVE_PATH)
    if not os.path.isfile(compatibility_matrix_path):
        return []
    with open(compatibility_matrix_path) as compatibility_matrix_file:
        compatibility_matrix = yaml.safe_load(compatibility_matrix_file) or {}
    verified_entries = compatibility_matrix.get("verified") or []

    # Every entry is brought to the field names of the latest format before anything reads it:
    # `docker` of the earlier format is carried as `base`, so one field holds the image that
    # BASE_DOCKER takes whichever format the entry is in, and the fields the latest format added
    # are left out.

    verified_entries = [
        {BUILD_CONFIG_RENAMED_FIELDS.get(field_name, field_name): field_value
         for field_name, field_value in verified_entry.items() if field_name not in BUILD_CONFIG_IGNORED_FIELDS}
        for verified_entry in verified_entries]

    # An entry of the latest format names its image by `rocm`, `framework` and `image` and carries no
    # `base`. The `base` of that image is read from the file that `releases` of compat/rocm.yaml lists
    # for its `rocm` (compat/rocm-<rocm>.yaml), so the entry carries the image that BASE_DOCKER takes,
    # as an entry of the earlier format does. An entry whose image is not found there gets no `base`.

    release_file_names = compatibility_matrix.get("releases") or {}
    for verified_entry in verified_entries:
        release_file_name = release_file_names.get(str(verified_entry.get("rocm")))
        if not verified_entry.get("image") or verified_entry.get("base") or not release_file_name:
            continue
        with open(os.path.join(os.path.dirname(compatibility_matrix_path), release_file_name)) as release_file:
            release_frameworks = (yaml.safe_load(release_file) or {}).get("frameworks") or {}
        release_images = (release_frameworks.get(verified_entry.get("framework")) or {}).get("images") or {}
        image_base = (release_images.get(verified_entry["image"]) or {}).get("base")
        if image_base:
            verified_entry["base"] = image_base

    # The entries do not all carry the same fields (only some name `model` and `gfx`), so the field
    # names are gathered across every entry first and each entry is then laid out in that one order:
    # the recipe page finds a field at the same position, whichever build configuration is selected.

    field_names = []
    for verified_entry in verified_entries:
        field_names += [field_name for field_name in verified_entry if field_name not in field_names]

    # An entry is displayed on the recipe page when its `scope` is the scripts/ directory of a model
    # card of the page and its `tag` selects the page: a missing `tag` or `tag: all` selects every
    # page of the scope, and any other `tag` is split at "," and selects the pages of the model cards
    # it names. An entry without `scope` takes its `framework` as the scripts/ directory
    # (framework: vllm selects the pages of scripts/vllm).

    displayed_entries = verified_entries
    if model_rows is not None:
        registry_directories = {model_row["registry"] for model_row in model_rows}
        selecting_tags = {BUILD_CONFIG_TAG_ALL}
        for model_row in model_rows:
            selecting_tags.update((model_row["name"], model_row["name"].rsplit("/", 1)[-1]))
        displayed_entries = [
            verified_entry for verified_entry in verified_entries
            if verified_entry.get("scope", verified_entry.get("framework")) in registry_directories
            and selecting_tags.intersection(
                entry_tag.strip() for entry_tag in str(verified_entry.get("tag") or BUILD_CONFIG_TAG_ALL).split(","))]
    if not displayed_entries:
        return []

    # BUILD_CONFIG_COMMIT_FIELD comes after the fields of the entries and holds the same value in every
    # build configuration: the last commit of the MAD checkout, cut to BUILD_CONFIG_COMMIT_LENGTH characters.

    last_commit = collect.git_commit(repo_root or collect.REPO_ROOT)[:BUILD_CONFIG_COMMIT_LENGTH]
    return [field_names + [BUILD_CONFIG_COMMIT_FIELD]] + [
        [str(verified_entry.get(field_name, "")) for field_name in field_names] + [last_commit]
        for verified_entry in displayed_entries]


def fill_build_config_code(steps, build_configs):
    """
    Give every step that follows the build configuration the command it displays first.

    Input:
        steps: steps of one recipe in display order, list of dict
            title: step title, which the recipe page numbers, str
            build_config_code: command with a BUILD_CONFIG_TOKEN in place of every value that a
                build configuration fills; only on a step that follows the build configuration, str
            ...
        build_configs: build configurations of the recipe page, as gather_build_configs returns
            them; read only when a step has `build_config_code`, list of list of str
            build_configs[0]: field names
            build_configs[1:]: values of one build configuration each; build_configs[1] fills `code`
    Output:
        steps: the steps given, in the same order, list of dict
            code: on a step with `build_config_code`, that command with every token replaced by
                the value of that field in build_configs[1]; as given on any other step, str
            ...
    """

    # A step that follows the build configuration shows, as its `code`, its `build_config_code`
    # with every token replaced by the value of that field in the first build configuration,
    # which is the build configuration the drop-down list starts on.

    for step in steps:
        if "build_config_code" in step:
            step["code"] = step["build_config_code"]
            for field_name, field_value in zip(build_configs[0], build_configs[1]):
                step["code"] = step["code"].replace(BUILD_CONFIG_TOKEN.format(field_name), field_value)
    return steps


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


def madengine_steps(row, sku, ref=None, repo=DEFAULT_REPO, build_configs=None):
    """
    Lay out the steps of the madengine recipe of one model on one GPU product.

    With CONFIG_ENABLE_DYN_CMD_IMAGE_SPEC = 1 and a build configuration on the recipe page, a
    single-node model gets "Run (madengine)" in place of "Run". The `docker build` command that
    follows the build configuration is laid out by docker_steps, the uni-docker steps by unidocker_steps.

    Input:
        row: snapshot row of the model, dict
            name: model card name, passed to `madengine run --tags`, str
            ...
        sku: GPU product the recipe is for (a key of ISA_OF), str
        ref: MAD commit that a frozen release pins; a live build when not given, str
        repo: GitHub <owner>/<name> that the recipe clones, str
        build_configs: build configurations of the recipe page, as gather_build_configs returns
            them; the run step keeps the title "Run" when not given, list of list of str
            build_configs[0]: field names
            build_configs[1:]: values of one build configuration each
    Output:
        steps: steps of the recipe in display order, list of dict
            title: step title, which the recipe page numbers, str
            code: command that the step shows, str
            note: remark under the command; only on some steps, str
    """
    tag = row["name"]
    follows_build_config = bool(CONFIG_ENABLE_DYN_CMD_IMAGE_SPEC and build_configs)
    steps = [
        {"title": "Get MAD and madengine", "code": get_mad(row, ref, repo) + "\npip install -r requirements.txt"},
    ]
    if not is_multi_node(row):
        steps.append({
            "title": "Run (madengine)" if follows_build_config else "Run",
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
    steps.append({
        "title": "Build on a compute node and push",
        "code": f"export MAD_SECRETS_HFTOKEN=<your-hf-token>   {HF_TOKEN_NOTE}\n" + continued(
            f"madengine build --tags {tag}",
            ["--registry <namespace>/<repo> --build-on-compute",
             "--additional-context " + shlex.quote(json.dumps({"slurm": slurm}))]),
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


# --------------------------------------------------------------------------- uni-docker


def unidocker_steps(row, ref=None, repo=DEFAULT_REPO, build_configs=None):
    """
    Lay out the steps of the uni-docker recipe of one single-node model on docker/global_univ2.*.

    The recipe holds the "Get MAD and madengine" step and one step per UNI_DOCKER_STEP_TITLES title.
    With CONFIG_ENABLE_DYN_CMD_IMAGE_SPEC = 1 and a build configuration on the recipe page, the
    MAP_BUILD_CONFIG_FIELD_TO_UNIDOCKER fields of the uni-docker steps follow the build configuration:
    each key path takes the value of its field, or keeps the value of the context where the build
    configuration has none, and is displayed only when that value is neither empty nor a <placeholder>.

    Input:
        row: snapshot row of the model, dict
            name: model card name, passed to `madengine run --tags`, str
            registry: directory of the model under scripts/, looked up for image_spec.yaml, str
            uni_docker_context: --additional-context value saved for a frozen release, dict
            uni_docker_context_source: where the saved context came from, shown in the step note, str
            ...
        ref: MAD commit that a frozen release pins; a live build when not given, str
        repo: GitHub <owner>/<name> that the recipe clones, str
        build_configs: build configurations of the recipe page, as gather_build_configs returns
            them; no step follows a build configuration when not given, list of list of str
            build_configs[0]: field names
            build_configs[1:]: values of one build configuration each; build_configs[1] fills `code`
    Output:
        steps: steps of the recipe in display order, list of dict
            title: step title, which the recipe page numbers, str
            code: command that the step shows, str
            note: remark under the command; only on the uni-docker steps, str
            build_config_codes: command of the step for each build configuration, in the order of
                build_configs[1:]; only on a step that follows the build configuration, list of str
    """
    tag = row["name"]
    follows_build_config = bool(CONFIG_ENABLE_DYN_CMD_IMAGE_SPEC and build_configs)
    steps = [
        {"title": "Get MAD and madengine", "code": get_mad(row, ref, repo) + "\npip install -r requirements.txt"},
    ]

    # A frozen release shows the context saved in its snapshot row, so its command stays
    # the one the release was frozen with; a live build resolves the context from jsonlib.

    if ref:
        if "uni_docker_context" not in row:
            raise ValueError(f"Frozen snapshot for {tag} has no saved uni-docker context; regenerate the snapshot.")
        uni_docker_context = row["uni_docker_context"]
        uni_docker_context_source = row.get("uni_docker_context_source", "saved in frozen snapshot")
    else:
        uni_docker_context, uni_docker_context_source = customize_uni_docker_cmd(
            row, *resolve_uni_docker_additional_context(tag))

    # One context is laid out per build configuration of the recipe page. A
    # MAP_BUILD_CONFIG_FIELD_TO_UNIDOCKER field puts the value of the build configuration at its key
    # path, or keeps the value of the context where the build configuration has none; a key path
    # whose value is then empty or a <placeholder> is left out, so the command does not display it.
    # Every change goes into a copy, so the context that the row or the jsonlib file holds stays as read.

    displayed_contexts = []
    for build_config in (build_configs[1:] if follows_build_config else []):
        build_config_values = dict(zip(build_configs[0], build_config))
        displayed_context = uni_docker_context
        for field_name, (context_section_name, context_key) in MAP_BUILD_CONFIG_FIELD_TO_UNIDOCKER.items():
            context_section = dict(displayed_context.get(context_section_name) or {})
            field_value = build_config_values.get(field_name) or context_section.get(context_key) or ""
            if placeholder(str(field_value)) or not field_value:
                context_section.pop(context_key, None)
            else:
                context_section[context_key] = field_value
            displayed_context = dict(displayed_context, **{context_section_name: context_section})
        displayed_contexts.append(displayed_context)

    # A recipe page without a build configuration displays the context as resolved, in one command.

    uni_docker_commands = []
    for displayed_context in displayed_contexts or [uni_docker_context]:
        displayed_context_json = json.dumps(displayed_context, separators=(",", ":"))
        uni_docker_commands.append(f"export MAD_SECRETS_HFTOKEN=<your-hf-token>   {HF_TOKEN_NOTE}\n" + continued(
            f"madengine run --tags {tag}",
            ["--live-output", "--additional-context " + shlex.quote(displayed_context_json)]))

    # Every uni-docker step carries the same commands and note; the command of the first build
    # configuration, which the drop-down list starts on, is the command the step displays first.

    for uni_docker_step_title in UNI_DOCKER_STEP_TITLES:
        steps.append({
            "title": uni_docker_step_title,
            "code": uni_docker_commands[0],
            "note": "All uni-docker parameters are resolved in recipe generation; "
                    f"additional context is {uni_docker_context_source}.",
        })
        if follows_build_config:
            steps[-1]["build_config_codes"] = uni_docker_commands
    return steps


# --------------------------------------------------------------------------- docker


def build_command(row, sku, image, follows_build_config=False):
    """
    Form the `docker build` command of one model on one GPU product.

    Input:
        row: snapshot row of the model, dict
            run: what madengine builds and runs, dict
                dockerfile_path: Dockerfile of the model card, as a path from the MAD checkout, str
                context: Docker build context, as a path from the MAD checkout, str
                build_args: Docker build argument name mapped to its value, dict
                ...
            ...
        sku: GPU product the image is built for (a key of ISA_OF), str
        image: name the image is tagged with (-t), str
        follows_build_config: True gives every MAP_BUILD_CONFIG_FIELD_TO_DOCKER_BUILD_RUN argument
            a BUILD_CONFIG_TOKEN as its value; False keeps the command as the model card gives it, bool
    Output:
        docker_build_command: `docker build` command, one option group per line, str
    """
    run = row["run"]
    build_args = {"MAD_SYSTEM_GPU_ARCHITECTURE": ISA_OF[sku], **run["build_args"]}
    build_argument_values = {f"--build-arg {build_argument_name}=": shlex.quote(str(build_argument_value))
                             for build_argument_name, build_argument_value in build_args.items()}

    # A MAP_BUILD_CONFIG_FIELD_TO_DOCKER_BUILD_RUN argument that the model card sets as well keeps
    # its place in the command and takes the token as its value; an argument that the model card
    # does not set comes after the build arguments of the model card.

    if follows_build_config:
        for field_name, docker_build_argument in MAP_BUILD_CONFIG_FIELD_TO_DOCKER_BUILD_RUN.items():
            build_argument_values[docker_build_argument] = BUILD_CONFIG_TOKEN.format(field_name)
    return continued("docker build --network=host --pull", [
        f"-t {shlex.quote(image)}",
        f"-f {shlex.quote(run['dockerfile_path'])}",
        *(docker_build_argument + build_argument_value
          for docker_build_argument, build_argument_value in build_argument_values.items()),
        shlex.quote(run["context"]),
    ])


def image_spec_build_command(row, build_config):
    """
    Form the `docker build` command of the image that one build configuration names.

    A build configuration names an image for a model when it carries `rocm`, `framework`, `image`
    and the `base` that gather_build_configs read for that image from compat/rocm-<rocm>.yaml, and
    the model card builds from the Dockerfile of that framework, docker/<framework>.*. The command
    is the one docker/vllm.ubuntu.amd.Dockerfile documents: BASE_DOCKER picks the image by the name
    of its `base`, without the digest.

    Input:
        row: snapshot row of the model, dict
            dockerfile: `dockerfile` field of the model card, as a path from the MAD checkout
                without the .ubuntu.amd.Dockerfile ending (docker/vllm), str
            run: what madengine builds and runs, dict
                dockerfile_path: Dockerfile of the model card, as a path from the MAD checkout, str
                context: Docker build context, as a path from the MAD checkout, str
                ...
            ...
        build_config: field name mapped to its value in one build configuration, dict
            rocm: ROCm release whose file in compat/ lists the image (10.0), str
            framework: framework of the image, which names its Dockerfile docker/<framework> (vllm), str
            image: name of the image in compat/rocm-<rocm>.yaml (vllm-0.34), str
            base: `base` of that image (vllm/vllm-openai-rocm:v0.34.0@sha256:...), str
            ...
    Output:
        image_tag: name the image is tagged with (-t), mad/<framework>:<image without "<framework>-">;
            "" when the build configuration names no image for the model, str
        docker_build_command: `docker build` command of the image; "" when the build
            configuration names no image for the model, str
    """
    framework, image, base = (build_config.get(field_name, "") for field_name in ("framework", "image", "base"))
    if not (build_config.get("rocm") and image and base) or row["dockerfile"] != f"docker/{framework}":
        return "", ""
    run = row["run"]
    image_tag = f"mad/{framework}:{image.removeprefix(framework + '-')}"
    return image_tag, continued(
        f"docker build -f {shlex.quote(run['dockerfile_path'])} -t {shlex.quote(image_tag)}",
        [f"--build-arg BASE_DOCKER={shlex.quote(base.split('@', 1)[0])} {shlex.quote(run['context'])}"])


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


def docker_steps(row, sku, ref=None, repo=DEFAULT_REPO, build_configs=None):
    """
    Lay out the steps of the Docker recipe of one model on one GPU product.

    A multi-node model gets the sbatch steps of slurm_steps. With CONFIG_ENABLE_DYN_CMD_IMAGE_SPEC = 1
    and a build configuration on the recipe page, the "Build the image" step of a single-node model
    follows the build configuration in its MAP_BUILD_CONFIG_FIELD_TO_DOCKER_BUILD_RUN arguments;
    -t of that step and the "Run the benchmark" step keep the image name that image_name gives.
    A build configuration that names an image of compat/rocm-<rocm>.yaml (image_spec_build_command)
    replaces the command of the "Build the image" step with the `docker build` command of that image,
    and the "Run the benchmark" step takes the image tag of that command.

    Input:
        row: snapshot row of the model, dict
            name: model card name, passed to the container as MAD_MODEL_NAME, str
            run: what madengine builds and runs; forms the `docker build` and `docker run` commands, dict
            ...
        sku: GPU product the recipe is for (a key of ISA_OF), str
        ref: MAD commit that a frozen release pins; a live build when not given, str
        repo: GitHub <owner>/<name> that the recipe clones, str
        build_configs: build configurations of the recipe page, as gather_build_configs returns
            them; no step follows a build configuration when not given, list of list of str
            build_configs[0]: field names
            build_configs[1:]: values of one build configuration each; build_configs[1] fills `code`
    Output:
        steps: steps of the recipe in display order, list of dict
            title: step title, which the recipe page numbers, str
            code: command that the step shows, str
            note: remark under the command; only on some steps, str
            build_config_code: `code` with a BUILD_CONFIG_TOKEN in place of every value that a build
                configuration fills; only on a step that follows the build configuration, str
            build_config_codes: command of the step for each build configuration, in the order of
                build_configs[1:]; only on the "Build the image" and "Run the benchmark" steps of a
                recipe page where a build configuration names an image, list of str
    """
    if is_multi_node(row):
        return slurm_steps(row, sku, ref, repo)
    run = row["run"]
    image = image_name(row)
    n = gpu_count(run)
    follows_build_config = bool(CONFIG_ENABLE_DYN_CMD_IMAGE_SPEC and build_configs)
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
    run_options = [*DOCKER_RUN_OPTS, '-v "$PWD":/myworkspace -w /myworkspace', *env]

    # One command per line inside the quotes; the indent is whitespace to the inner shell.

    container_command = "bash -c " + shlex.quote(script).replace("\n", "\n    ")
    run_cmd = continued("docker run --rm -it", [*run_options, image, container_command])
    if run["multiple_results"]:
        result = f"Results are written to {model_dir}/{run['multiple_results']} in the MAD directory."
    else:
        result = "The script prints the result as a `performance: <value> <unit>` line."
    steps = fill_build_config_code([
        {"title": "Get MAD", "code": get_mad(row, ref, repo)},
        {"title": "Build the image",
         "build_config_code" if follows_build_config else "code": build_command(row, sku, image, follows_build_config)},
        {"title": "Run the benchmark", "code": f"export HF_TOKEN=<your-hf-token>   {HF_TOKEN_NOTE}\n{run_cmd}",
         "note": f"Uses {'all ' + str(n) if n == GPUS_PER_NODE else n} GPU{'s' if n > 1 else ''}. {result}"},
    ], build_configs)

    # A build configuration that names an image of compat/rocm-<rocm>.yaml gives the `docker build`
    # command of that image (image_spec_build_command). A recipe page where no build configuration
    # names an image for the model keeps its steps as formed above.

    image_spec_commands = [image_spec_build_command(row, dict(zip(build_configs[0], build_config)))
                           for build_config in (build_configs[1:] if follows_build_config else [])]
    if not any(image_spec_command for image_spec_tag, image_spec_command in image_spec_commands):
        return steps

    # The two steps then carry one command per build configuration, which the drop-down list switches
    # between. A build configuration that names an image gives the command of that image to "Build the
    # image" and the image tag of that command to "Run the benchmark"; any other build configuration
    # gives both steps the commands formed above, with the tokens filled from that build configuration.

    build_step, run_step = steps[1], steps[2]
    token_build_step = {"build_config_code": build_step.pop("build_config_code")}
    build_step["build_config_codes"], run_step["build_config_codes"] = [], []
    for build_config, (image_spec_tag, image_spec_command) in zip(build_configs[1:], image_spec_commands):
        filled_build_step = fill_build_config_code([dict(token_build_step)], [build_configs[0], build_config])[0]
        build_step["build_config_codes"].append(image_spec_command or filled_build_step["code"])
        run_command = continued("docker run --rm -it", [*run_options, image_spec_tag or image, container_command])
        run_step["build_config_codes"].append(run_step["code"].replace(run_cmd, run_command))
    build_step["code"], run_step["code"] = build_step["build_config_codes"][0], run_step["build_config_codes"][0]
    return steps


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


def oob_steps(row, sku, ref=None, repo=DEFAULT_REPO):
    """The run by hand: build the image, start a container, then run the model inside it.

    A model with a recipe mode (vLLM) gets its server and benchmark as separate steps; any other
    model runs its own script. The commands are the ones oob.extract took from madengine's dry
    runs and the model's recipe mode; this only lays them out."""
    import oob  # oob imports this module for ISA_OF, so it cannot be imported at the top

    data = row["oob"][ISA_OF[sku]]
    image = image_name(row)
    container = continued(f"docker run -it --rm --name {OOB_CONTAINER}", [
        *oob.for_product(data["run_options"], sku),
        '-v "$PWD":/myworkspace -w /myworkspace',
        "-e HF_TOKEN",
        '-e MAD_SECRETS_HFTOKEN="$HF_TOKEN"',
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
    server_note = ("Run this inside the container, in the shell the previous step opened. It stays in the "
                   "foreground: start the benchmark once the log shows `Application startup complete.`")
    if data["omitted"]:
        server_note += (f" The card's config has {data['omitted']} more server "
                        f"setup{'s' if data['omitted'] > 1 else ''}, not shown here.")
    benchmark = "\n\n".join(oob.format_command(c) for c in data["bench_cmds"])
    steps += [
        {"title": "Start the model server", "code": oob.format_command(data["server_cmd"]), "note": server_note},
        {"title": "Run the benchmark",
         "code": ("# In a second terminal, open a shell in the running container:\n"
                  f"docker exec -it {OOB_CONTAINER} bash\n\n"
                  "# Then, in that shell:\n" + benchmark),
         "note": f"Results are saved as {', '.join(data['result_filenames'])} in /myworkspace, which is the "
                 "directory you started the container from."},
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


def recipe(row, sku, ref=None, repo=DEFAULT_REPO, build_configs=None):
    """{cluster: {method: steps}} for one model on one GPU product; `ref` pins the MAD commit (frozen releases);
    `build_configs` (from gather_build_configs) are the build configurations that the madengine, Docker and
    uni-docker steps follow."""
    dep = row["deployment"]
    if dep["status"] == "opt-in":
        out = {"slurm": {"madengine": opt_in_steps(row, sku, ref, repo)}}
    else:
        out = {clusters(row)[0]: {
            "madengine": madengine_steps(row, sku, ref, repo, build_configs),
            "docker": docker_steps(row, sku, ref, repo, build_configs),
        }}
        if ISA_OF[sku] in row.get("oob", {}):
            out[clusters(row)[0]]["oob"] = oob_steps(row, sku, ref, repo)
        if not is_multi_node(row) and unidocker_display_eligibility(row):
            out[clusters(row)[0]]["unidocker"] = unidocker_steps(row, ref, repo, build_configs)
    if dep["k8s"] == "manual":
        out["k8s"] = {"docker": MANUAL_STEPS[row["registry"]](row, sku, ref, repo)}
    return out
