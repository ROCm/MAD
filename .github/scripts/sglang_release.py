#!/usr/bin/env python3
"""What an SGLang ROCm release is made of, read from upstream, for the Update SGLang Base Image workflow.

  sglang_release.py --matrix compat/rocm.yaml --out <dir> [--tag v1.0.0]

Prints KEY=VALUE lines (for $GITHUB_OUTPUT): the tag (the SGLang version, vX.Y.Z), whether compat/
already records its images, and, when it does not, the names of the images that are not recorded and
<dir>/IMAGES: one line per such image, with what `rocm_sglang.py add-image` needs:

  <name> <base, by digest> <rocm> <python> <gpus>

SGLang ships one image per GPU family for a release (lmsysorg/sglang:vX.Y.Z-rocm10-mi35x and -mi30x).
Each is read from Docker Hub and its registry, without pulling it: its digest; and from its image
config, the GPUs it is built for (GPU_ARCH_LIST), the ROCm release it is built on (GPU_ARCH:
gfx950-rocm1000 is 10.0, gfx950-rocm720 is 7.2) and its Python (the pythonX.Y of its environment).
SGLang builds its image from commits, so there are no wheels to discover and none are recorded
(scripts/common/rocm/rocm_sglang.py, docs/images.md). Reads only.
"""

# Everything here is in the standard library, so the workflow installs only the pyyaml that rocm.py
# needs to read compat/.

import argparse
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "common", "rocm"))
import rocm as R  # noqa: E402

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


def main():
    """Overview: prints, for $GITHUB_OUTPUT, the SGLang release and whether compat/ records its images,
    and, when it does not, what `rocm_sglang.py add-image` needs, one line per image in <out>/IMAGES.

    Input parameters:
        none: the command line gives --matrix, --out and --tag

    Output parameters:
        exit_status: 0 when the release was read, int
    """

    # The tag is printed first, as every outcome needs it.

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", default="compat/rocm.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="", help="an SGLang version (v1.0.0; default: the latest stable one on Docker Hub)")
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

    # The ROCm it is built on, its Python and its GPUs are read from each image: there are no wheels.

    images = []
    for family in families:
        image_tag = f"{tag}-{ROCM_VARIANT}-{family}"
        if not digests[image_tag].startswith("sha256:"):
            sys.exit(f"sglang_release.py: no digest for {REPOSITORY}:{image_tag}")
        rocm, python, gpus = describe_image(image_tag)
        images.append(f"{FW}-{version}-{family} {REPOSITORY}:{image_tag}@{digests[image_tag]} {rocm} {python} {','.join(gpus)}")

    # Hand the release to the next steps of the workflow: the images in a file, one line each, and the
    # rest as step outputs.

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "IMAGES"), "w") as f:
        f.write("".join(f"{image}\n" for image in images))
    for k, v in (("names", ", ".join(image.split()[0] for image in images)), ("images", os.path.join(a.out, "IMAGES"))):
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
