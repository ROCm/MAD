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

# Everything here is in the standard library, so the workflow installs only the pyyaml that
# rocm_sglang needs to read compat/.

import argparse
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "common", "rocm"))
import rocm_sglang  # noqa: E402

# What identifies an SGLang ROCm image upstream: where its tags and its config are read, and the ROCm
# variant and GPU families in the names of its tags. A new variant or family is added here.

REPOSITORY = "lmsysorg/sglang"
HUB_TAGS_URL = f"https://hub.docker.com/v2/repositories/{REPOSITORY}/tags"
REGISTRY_URL = f"https://registry-1.docker.io/v2/{REPOSITORY}"
TOKEN_URL = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPOSITORY}:pull"
ROCM_VARIANT = "rocm10"
GPU_FAMILIES = ("mi35x", "mi30x")
MAXIMUM_TAG_PAGES = 10
MANIFEST_TYPES = ("application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, "
                  "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json")
FRAMEWORK = rocm_sglang.FRAMEWORK


def fetch_text(url, headers=None):
    """Overview: reads one upstream address (Docker Hub, or the Docker registry) as text.

    Input parameters:
        url: the address to read, str
        headers: the request headers (the registry token and the manifest types accepted), dict or None

    Output parameters:
        response_text: the body of the response, str
    """
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read().decode()


def release_tags():
    """Overview: lists the stable SGLang ROCm versions on Docker Hub with the GPU families each one has
    an image for (no rc, no post, no build for one model).

    Input parameters:
        none: the tags are read from HUB_TAGS_URL

    Output parameters:
        families_by_version: the images of each SGLang version, dict
            key: the SGLang version (vX.Y.Z), str
            value: the GPU families that version has an image for (mi35x, mi30x), list of str
    """

    # Only a tag that is exactly a version, the ROCm variant and a GPU family counts as a release, which
    # leaves out release candidates, post releases and builds made for one model.

    families_by_version = {}
    tag_pattern = rf"(v\d+\.\d+\.\d+)-{ROCM_VARIANT}-({'|'.join(GPU_FAMILIES)})"
    page_url = f"{HUB_TAGS_URL}/?page_size=100&name={ROCM_VARIANT}-&ordering=last_updated"
    page_count = 0

    # Docker Hub returns the tags in pages, newest first: each page names the next one, and the
    # newest MAXIMUM_TAG_PAGES pages are enough to hold the latest release.

    while page_url and page_count < MAXIMUM_TAG_PAGES:
        page = json.loads(fetch_text(page_url))
        for tag_entry in page.get("results", []):
            tag_match = re.fullmatch(tag_pattern, tag_entry["name"])
            if tag_match:
                families_by_version.setdefault(tag_match.group(1), []).append(tag_match.group(2))
        page_url, page_count = page.get("next"), page_count + 1
    return families_by_version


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
    token = json.loads(fetch_text(TOKEN_URL))["token"]
    request_headers = {"Authorization": f"Bearer {token}", "Accept": MANIFEST_TYPES}
    manifest = json.loads(fetch_text(f"{REGISTRY_URL}/manifests/{image_tag}", request_headers))

    # A tag built for several platforms is an index of manifests: the linux/amd64 one names the config.

    if "manifests" in manifest:
        platform_digests = [entry["digest"] for entry in manifest["manifests"]
                            if (entry.get("platform") or {}).get("os") == "linux" and (entry.get("platform") or {}).get("architecture") == "amd64"]
        if not platform_digests:
            sys.exit(f"sglang_release.py: {REPOSITORY}:{image_tag} has no linux/amd64 image")
        manifest = json.loads(fetch_text(f"{REGISTRY_URL}/manifests/{platform_digests[0]}", request_headers))
    return json.loads(fetch_text(f"{REGISTRY_URL}/blobs/{manifest['config']['digest']}", request_headers))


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
    """Overview: prints, for $GITHUB_OUTPUT, the latest stable SGLang version (or --tag) and whether
    compat/ records its images, and writes one line per image that is not recorded.

    Input parameters:
        none: the command line gives --matrix, --out and --tag

    Output parameters:
        exit_status: 0 when the release was read, int
    """

    # The workflow passes --tag only when a person overrides the version; a scheduled run leaves it out and
    # gets the latest release.

    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--matrix", default="compat/rocm.yaml")
    argument_parser.add_argument("--out", required=True)
    argument_parser.add_argument("--tag", default="", help="an SGLang version (v1.0.0; default: the latest stable one on Docker Hub)")
    arguments = argument_parser.parse_args()

    # Settle on one version before anything else is read. A version asked for that has no image stops the
    # run here, so a mistyped override is not reported as a release with nothing new.

    families_by_version = release_tags()
    if not families_by_version or (arguments.tag and arguments.tag not in families_by_version):
        sys.exit(f"sglang_release.py: no {REPOSITORY}:{arguments.tag or 'vX.Y.Z'}-{ROCM_VARIANT}-<{'|'.join(GPU_FAMILIES)}> on Docker Hub")
    version = arguments.tag or max(families_by_version, key=lambda version_tag: tuple(int(number) for number in version_tag[1:].split(".")))
    print(f"tag={version}")

    # The images of this version that no release records yet: an image is recorded when an `images`
    # entry of the framework, in any release file, has its tag as its base.

    releases = rocm_sglang.load_matrix(arguments.matrix).get("releases") or {}
    recorded_bases = {str((layer or {}).get("base", "")).split("@")[0]
                      for release in releases.values()
                      for layer in ((((release or {}).get("frameworks") or {}).get(FRAMEWORK) or {}).get("images") or {}).values()}
    new_families = [family for family in GPU_FAMILIES
                    if family in families_by_version[version] and f"{REPOSITORY}:{version}-{ROCM_VARIANT}-{family}" not in recorded_bases]
    print(f"recorded={'false' if new_families else 'true'}")
    if not new_families:
        return 0

    # Each GPU family has its own image, and may be published later than the others, so each one is
    # described by itself. The base is pinned by digest because a tag can be pushed again.

    image_lines = []
    for family in new_families:
        image_tag = f"{version}-{ROCM_VARIANT}-{family}"
        image_digest = json.loads(fetch_text(f"{HUB_TAGS_URL}/{image_tag}")).get("digest", "")
        if not image_digest.startswith("sha256:"):
            sys.exit(f"sglang_release.py: no digest for {REPOSITORY}:{image_tag}")
        rocm_release, python_version, gpu_names = describe_image(image_tag)
        image_lines.append(f"{FRAMEWORK}-{version.lstrip('v')}-{family} {REPOSITORY}:{image_tag}@{image_digest} {rocm_release} {python_version} {','.join(gpu_names)}")

    # Hand the images to the next steps of the workflow: one line each in a file, for add-image, and their
    # names as a step output.

    os.makedirs(arguments.out, exist_ok=True)
    images_path = os.path.join(arguments.out, "IMAGES")
    with open(images_path, "w") as images_file:
        images_file.write("".join(f"{image_line}\n" for image_line in image_lines))
    print(f"names={', '.join(image_line.split()[0] for image_line in image_lines)}")
    print(f"images={images_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
