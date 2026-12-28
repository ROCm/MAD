#!/usr/bin/env python3
"""What an SGLang ROCm release is made of, read from upstream, for the Update SGLang Base Image workflow.

  sglang_release.py --matrix compat/rocm.yaml --out <dir> [--tag v1.0.0] [--inspected <dir>]

Prints KEY=VALUE lines (for $GITHUB_OUTPUT): the tag (the SGLang version, vX.Y.Z), whether compat/
already records its images, and, when it does not, the names of the images that are not recorded and
<dir>/IMAGES: one line per such image, with what `rocm_sglang.py add-image` needs:

  <name> <base, by digest> <rocm> <python> <gpus> <wheels: <dir>/<name>.yaml>

SGLang ships one image per GPU family for a release (lmsysorg/sglang:vX.Y.Z-rocm10-mi35x and -mi30x).
Each is read from Docker Hub and its registry, without pulling it: its digest; and from its image
config, the GPUs it is built for (GPU_ARCH_LIST), the ROCm release it is built on (GPU_ARCH:
gfx950-rocm1000 is 10.0, gfx950-rocm720 is 7.2) and its Python (the pythonX.Y of its environment).
Its wheels come from the build steps in that config: the versions of the ROCm SDK, torch and Triton it
installs, each with the url of its file, and the repository and commit of what it builds from source
(git+<repo>@<commit>, whose version is the commit until the image is inspected). With --inspected (what
`rocm_sglang.py inspect` printed in each image, as <dir>/<name>.yaml), each package's version and ties
are the image's. Reads only.
"""

# Finding a wheel's file and reading an inspected image are vllm_release.py's, so the workflow installs
# the same pyyaml and packaging for both.

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "common", "rocm"))
import rocm as R  # noqa: E402
import rocm_sglang  # noqa: E402
import vllm_release  # noqa: E402

# What identifies an SGLang ROCm image upstream: where its tags and its config are read, and the ROCm
# variant and GPU families in the names of its tags. A new variant or family is added here.

REPOSITORY = "lmsysorg/sglang"
HUB = f"https://hub.docker.com/v2/repositories/{REPOSITORY}/tags"
REGISTRY_URL = f"https://registry-1.docker.io/v2/{REPOSITORY}"
TOKEN_URL = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPOSITORY}:pull"
ROCM_VARIANT = "rocm10"
GPU_FAMILIES = ("mi35x", "mi30x")
MANIFEST_TYPES = ("application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, "
                  "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json")
FW = "sglang"

# What an SGLang image builds from source: the build arguments that hold its repository and its commit.

SOURCE_ARGUMENTS = {"amd-aiter": ("AITER_REPO", "AITER_COMMIT"), "mooncake": ("MOONCAKE_REPO", "MOONCAKE_COMMIT"),
                    "tilelang": ("TILELANG_REPO", "TILELANG_COMMIT"), "fast-hadamard-transform": ("FHT_REPO", "FHT_COMMIT"),
                    "amd-mori": ("MORI_REPO", "MORI_COMMIT"), "nixl-rocm": ("NIXL_REPO", "NIXL_COMMIT"), "sglang": ("SGL_REPO", "SGL_BRANCH")}


def get(url, headers=None):
    """Overview: reads one upstream address (Docker Hub, or the Docker registry) as text.

    Input parameters:
        url: the address to read, str
        headers: the request headers (the registry token and the manifest types accepted), dict or None

    Output parameters:
        response_text: the body of the response, str
    """
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60) as r:
        return r.read().decode()


def latest_tag():
    """Overview: finds the SGLang release to record when no --tag is given: the highest stable version
    that has a ROCm image on Docker Hub.

    Input parameters:
        none: the tags are read from HUB

    Output parameters:
        tag: the tag of that version (vX.Y.Z), without its ROCm variant and GPU family, str
    """

    # Docker Hub orders tags by when they were pushed, so a rebuilt older release can come first: the
    # stable tags of the newest pages are collected, and the version number decides which is latest.

    stable_tag = rf"v\d+\.\d+\.\d+-{ROCM_VARIANT}-({'|'.join(GPU_FAMILIES)})"
    tags, url = [], f"{HUB}/?page_size=100&name={ROCM_VARIANT}-&ordering=last_updated"
    for _ in range(10):
        page = json.loads(get(url))
        tags += [t["name"].split("-")[0] for t in page.get("results", []) if re.fullmatch(stable_tag, t["name"])]
        url = page.get("next")
        if not url:
            break
    if not tags:
        sys.exit("sglang_release.py: no stable SGLang ROCm tag on Docker Hub")
    return max(tags, key=lambda t: tuple(int(x) for x in t[1:].split(".")))


def image_config(image_tag):
    """Overview: reads the image config of one tag from the Docker registry, for linux/amd64, without
    pulling the image.

    Input parameters:
        image_tag: the tag of the image in REPOSITORY (vX.Y.Z-rocm10-mi35x), str

    Output parameters:
        config: the image config, dict
            config: the run settings of the image, dict whose `Env` is a list of NAME=VALUE
            history: the build steps of the image, list of dict whose `created_by` is one command
    """
    token = json.loads(get(TOKEN_URL))["token"]
    request_headers = {"Authorization": f"Bearer {token}", "Accept": MANIFEST_TYPES}
    manifest = json.loads(get(f"{REGISTRY_URL}/manifests/{image_tag}", request_headers))

    # A tag built for several platforms is an index of manifests: the linux/amd64 one names the config.

    if "manifests" in manifest:
        platform_digests = [entry["digest"] for entry in manifest["manifests"]
                            if (entry.get("platform") or {}).get("os") == "linux" and (entry.get("platform") or {}).get("architecture") == "amd64"]
        if not platform_digests:
            sys.exit(f"sglang_release.py: {REPOSITORY}:{image_tag} has no linux/amd64 image")
        manifest = json.loads(get(f"{REGISTRY_URL}/manifests/{platform_digests[0]}", request_headers))
    return json.loads(get(f"{REGISTRY_URL}/blobs/{manifest['config']['digest']}", request_headers))


def describe_image(image_tag):
    """Overview: reads from the image config of one tag what `rocm_sglang.py add-image` records about
    the image: the ROCm release it is built on, its Python and its GPUs.

    Input parameters:
        image_tag: the tag of the image in REPOSITORY (vX.Y.Z-rocm10-mi35x), str

    Output parameters:
        rocm_release: the ROCm release of GPU_ARCH (gfx950-rocm1000 is 10.0, gfx950-rocm720 is 7.2), str
        python_version: the Python of the image (X.Y), str
        gpu_names: the GPUs of GPU_ARCH_LIST (gfx950), list of str
    """

    # SGLang publishes no wheel index to read a release from, so the variables its build leaves in the
    # image are the only record of the ROCm release and the GPUs it was built for.

    config = image_config(image_tag)
    environment = dict(entry.split("=", 1) for entry in (config.get("config") or {}).get("Env") or [] if "=" in entry)
    rocm_match = re.search(r"-rocm(\d{3,})$", environment.get("GPU_ARCH", ""))
    rocm_release = f"{rocm_match.group(1)[:-2]}.{rocm_match.group(1)[-2]}" if rocm_match else None
    gpu_names = [gpu_name for gpu_name in re.split(r"[;,\s]+", environment.get("GPU_ARCH_LIST", "")) if gpu_name]

    # Its Python: the pythonX.Y of the environment its Env points into (ROCM_PATH, PATH, ...), else the
    # PYTHON_VERSION its build was given.

    python_versions = sorted({version for value in environment.values() for version in re.findall(r"python(\d+\.\d+)", value)})
    if not python_versions:
        build_commands = [build_step.get("created_by", "") for build_step in config.get("history") or []]
        python_versions = sorted({version for command in build_commands for version in re.findall(r"PYTHON_VERSION=(\d+\.\d+)", command)})
    if not rocm_release or not gpu_names or len(python_versions) != 1:
        sys.exit(f"sglang_release.py: {REPOSITORY}:{image_tag}: its image config does not say its ROCm release, its GPUs and one Python "
                 f"(GPU_ARCH={environment.get('GPU_ARCH')!r}, GPU_ARCH_LIST={environment.get('GPU_ARCH_LIST')!r}, Python {python_versions}): it needs a person")
    return rocm_release, python_versions[0], gpu_names


def discover_stack(image_tag, python_version, gpu_names):
    """Overview: discovers the stack of one SGLang image from the build steps in its image config, and
    exits with the full list of what has no file or no commit.

    Input parameters:
        image_tag: the tag of the image in REPOSITORY (vX.Y.Z-rocm10-mi35x), str
        python_version: the Python of the image (X.Y), str
        gpu_names: the GPUs the image is built for (gfx950), list of str

    Output parameters:
        stack_entries: the packages in the order of rocm_sglang.py STACK, list of dict
            package: the name of the package, str
            version: its version, or its commit when it is built from source, str
            ties: the packages of other components its file requires exactly, list of str
            url: the url of its file, or git+<repo>@<commit>, str
    """

    # Each build step is recorded after the arguments it ran with, so the last value of an argument is
    # the one the image was built with.

    build_commands = [build_step.get("created_by", "") for build_step in image_config(image_tag).get("history") or []]
    build_arguments = {name: value for command in build_commands for name, value in re.findall(r"\b([A-Z][A-Z0-9_]*)=(\S*)", command.split("/bin/sh -c")[0])}

    # The step that installs the ROCm SDK pins torch and Triton with it. The torch pins of other steps
    # belong to other ROCm variants of the same Dockerfile, and are not installed in this image. A step
    # for several variants sets its versions in the case branch of the image's own (rocm1000).

    install_command = next((command for command in build_commands if "rocm-sdk-core==" in command), "")
    rocm_variant = build_arguments.get("GPU_ARCH", "").split("-")[-1]
    variant_branch = re.search(rf"\s{re.escape(rocm_variant)}\)(.*?);;", install_command, re.S)
    variant_versions = {name: build_arguments.get(argument, "") for name, argument in re.findall(r'(\w+)="\$\{(\w+)\}"', variant_branch.group(1) if variant_branch else "")}
    pinned_versions = {}
    for gpu_name in gpu_names:
        step_arguments = dict(build_arguments, **variant_versions, ROCM_DEVICE_ARCH=gpu_name)
        expanded_command = re.sub(r"\$\{(\w+)\}", lambda match: step_arguments.get(match.group(1), ""), install_command)
        pinned_versions.update(re.findall(r'"([a-z0-9-]+)==([^"\s]+)"', expanded_command))
    if "torch" not in pinned_versions:
        sys.exit(f"sglang_release.py: {REPOSITORY}:{image_tag}: no build step pins its ROCm SDK and torch: it needs a person")

    # A missing file or commit does not stop the discovery, so one run shows everything to resolve.

    index_urls = [build_arguments.get("ROCM_INDEX_URL") or vllm_release.THEROCK[0], *vllm_release.THEROCK, vllm_release.PYPI]
    stack_entries, missing_packages = [], []
    for package, version in pinned_versions.items():
        wheel_url = vllm_release.find(package, version, python_version, index_urls)
        if not wheel_url:
            missing_packages.append(f"{package}=={version}")
            continue
        exact_pins = R.metadata_pins(vllm_release.metadata(wheel_url))
        tied_steps = {R.step_of(FW, pinned_package) for pinned_package in exact_pins} - {None, R.step_of(FW, package)}
        stack_entries.append({"package": package, "version": version, "ties": sorted(R.STEPS[FW][step][0] for step in tied_steps), "url": wheel_url})

    # SGLang itself is built from a release tag, which git resolves to its commit (the last line is the
    # commit of an annotated tag).

    for package, (repository_argument, commit_argument) in SOURCE_ARGUMENTS.items():
        repository, commit = build_arguments.get(repository_argument, ""), build_arguments.get(commit_argument, "")
        if repository and commit and not re.fullmatch(r"[0-9a-f]{40}", commit):
            list_command = f"git ls-remote {shlex.quote(repository)} {shlex.quote(commit)} {shlex.quote(commit + '^{}')}"
            commit = (["", ""] + subprocess.run(list_command, shell=True, capture_output=True, text=True).stdout.split())[-2]
        if not repository or not commit:
            missing_packages.append(f"{package} ({repository_argument}, {commit_argument})")
            continue
        stack_entries.append({"package": package, "version": commit, "ties": [], "url": f"git+{repository}@{commit}"})
    if missing_packages:
        sys.exit(f"sglang_release.py: {REPOSITORY}:{image_tag}: not found: " + "; ".join(missing_packages))
    component_order = list(R.STEPS[FW])
    return sorted(stack_entries, key=lambda entry: component_order.index(R.step_of(FW, entry["package"])))


def main():
    """Overview: prints, for $GITHUB_OUTPUT, the SGLang release and whether compat/ records its images,
    and, when it does not, what `rocm_sglang.py add-image` needs, one line per image in <out>/IMAGES.

    Input parameters:
        none: the command line gives --matrix, --out, --tag and --inspected

    Output parameters:
        exit_status: 0 when the release was read, int
    """

    # rocm.py knows SGLang's packages from rocm_sglang.py's tables.

    for table, sglang_entry in rocm_sglang.TABLES:
        table.update(sglang_entry)

    # The tag is printed first, as every outcome needs it.

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", default="compat/rocm.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="", help="an SGLang version (v1.0.0; default: the latest stable one on Docker Hub)")
    p.add_argument("--inspected", default="", help="a directory with what `rocm_sglang.py inspect` printed in each image (<name>.yaml): "
                                                   "its versions and ties replace the discovered ones")
    a = p.parse_args()
    tag = a.tag or latest_tag()
    version = tag.lstrip("v")
    print(f"tag={tag}")

    # The images of this version, one per GPU family (one may be published later than the other).

    page = json.loads(get(f"{HUB}/?page_size=100&name={tag}-{ROCM_VARIANT}-"))
    digests = {t["name"]: t.get("digest") or "" for t in page.get("results", [])}
    families = [family for family in GPU_FAMILIES if f"{tag}-{ROCM_VARIANT}-{family}" in digests]
    if not families:
        sys.exit(f"sglang_release.py: no {REPOSITORY}:{tag}-{ROCM_VARIANT}-<{'|'.join(GPU_FAMILIES)}> on Docker Hub")

    # Already recorded (in any release)?

    matrix = R.load_matrix(a.matrix)
    recorded = {str((layer or {}).get("base", "")).split("@")[0] for rel in (matrix.get("releases") or {}).values()
                for layer in ((((rel or {}).get("frameworks") or {}).get(FW) or {}).get("images") or {}).values()}
    families = [family for family in families if f"{REPOSITORY}:{tag}-{ROCM_VARIANT}-{family}" not in recorded]
    print(f"recorded={'false' if families else 'true'}")
    if not families:
        return 0

    # The ROCm it is built on, its Python, its GPUs and its stack are read from each image, and the stack
    # goes into a file of its own, since it is many lines.

    os.makedirs(a.out, exist_ok=True)
    images = []
    for family in families:
        image_tag = f"{tag}-{ROCM_VARIANT}-{family}"
        if not digests[image_tag].startswith("sha256:"):
            sys.exit(f"sglang_release.py: no digest for {REPOSITORY}:{image_tag}")
        rocm, python, gpus = describe_image(image_tag)
        image_name = f"{FW}-{version}-{family}"
        stack_entries = discover_stack(image_tag, python, gpus)
        if a.inspected:
            stack_entries = vllm_release.merge_inspected(stack_entries, os.path.join(a.inspected, f"{image_name}.yaml"), python, [*vllm_release.THEROCK, vllm_release.PYPI])
        wheels_path = os.path.join(a.out, f"{image_name}.yaml")
        with open(wheels_path, "w") as f:
            f.write("".join(f"- {R.wheel_line(entry)}\n" for entry in stack_entries))
        images.append(f"{image_name} {REPOSITORY}:{image_tag}@{digests[image_tag]} {rocm} {python} {','.join(gpus)} {wheels_path}")

    # Hand the release to the next steps of the workflow: the images in a file, one line each, and the
    # rest as step outputs.

    with open(os.path.join(a.out, "IMAGES"), "w") as f:
        f.write("".join(f"{image}\n" for image in images))
    for k, v in (("names", ", ".join(image.split()[0] for image in images)), ("images", os.path.join(a.out, "IMAGES"))):
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
