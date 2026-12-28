#!/usr/bin/env python3
"""What a vLLM ROCm release is made of, read from upstream, for the Update vLLM Base Image workflow.

  vllm_release.py --matrix compat/rocm.yaml --out <dir> [--tag v0.35.0]

Prints KEY=VALUE lines (for $GITHUB_OUTPUT): the tag, whether compat/rocm.yaml already records it,
and, when it does not, what `rocm.py add-image` needs: the image (by digest), the ROCm release it is
built on (the folder of vLLM's wheel index: rocm101 is 10.1), its Python (its vLLM wheel's: cp314 is
3.14), and <dir>/WHEELS: its wheels, one {package, version, ties, url} entry per line.

Which packages: those of the components rocm.py has a Dockerfile step for (rocm.py STEPS), reached
from vLLM's wheel through the requirements of each (vLLM requires torch, AITER, tilelang, ...; AITER
FlyDSL; tilelang torch-c-dlpack-ext), each requirement's markers read for the image's Python; the ROCm
SDK its torch is built on (2.13.0+rocm10.1.0: 10.1.0) and its parts; and each device wheel the ROCm
SDK's, torch's and torchvision's extras require for each GPU vLLM's wheel requires them for. A version
is the one required exactly, else the newest on PyPI the requirement allows. A wheel's ties here are
what it requires exactly. With --inspected (what `rocm.py inspect` printed in the release image),
each package's version and ties are the image's: what it loads, names and pins, read from what is
installed; a version the image holds differently than discovered gets that version's file. The
indexes are only where the files are found: what is recorded is each file's url (after redirects).
Reads only: a wheel's METADATA comes from the zip's directory and that one file (HTTP ranges).
"""

# Everything here is in the standard library except packaging, which the workflow installs with
# pyyaml, so the script runs on a plain GitHub runner without a ROCm image.

import argparse
import io
import json
import os
import re
import sys
import tarfile
import urllib.parse
import urllib.request

from packaging.requirements import Requirement
from packaging.version import Version

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "common", "rocm"))
import rocm as R  # noqa: E402

# The upstream places a release is read from: Docker Hub for the image, then the wheel indexes, where
# vLLM's own index, AMD's ROCm indexes and PyPI together hold every file the image installs.

HUB = "https://hub.docker.com/v2/repositories/vllm/vllm-openai-rocm/tags"
WHEELS = "https://wheels.vllm.ai/rocm"
THEROCK = ("https://stable.repo.amd.com/rocm/core/whl-next/", "https://stable.repo.amd.com/rocm/pytorch/whl-next/")
PYPI = "https://pypi.org/simple/"
# The ROCm SDK is TheRock's `rocm` (a source archive) and these parts of it.
SDK_PARTS = ("rocm-sdk-core", "rocm-sdk-libraries", "rocm-sdk-devel")
# The packages whose extras device-<gfx> require their device wheels.
DEVICES = ("rocm", "torch", "torchvision")
FW = "vllm"


def get(url):
    """Overview: reads one upstream address (Docker Hub, a wheel index, or PyPI) as text.

    Input parameters:
        url: the address to read, str

    Output parameters:
        response_text: the body of the response, str
    """
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def latest_tag():
    """Overview: finds the vLLM release to record when no --tag is given: the highest stable version
    that has a ROCm image on Docker Hub.

    Input parameters:
        none: the tags are read from HUB

    Output parameters:
        tag: the tag of that version (vX.Y.Z), str
    """

    # Docker Hub orders tags by when they were pushed, so a rebuilt older release can come first: the
    # stable tags of the newest pages are collected, and the version number decides which is latest.

    tags, url = [], f"{HUB}/?page_size=100&ordering=last_updated"
    for _ in range(10):
        page = json.loads(get(url))
        tags += [t["name"] for t in page.get("results", []) if re.fullmatch(r"v\d+\.\d+\.\d+", t["name"])]
        url = page.get("next")
        if not url:
            break
    if not tags:
        sys.exit("vllm_release.py: no stable vLLM ROCm tag on Docker Hub")
    return max(tags, key=lambda t: tuple(int(x) for x in t[1:].split(".")))


def links(index_url, package):
    """Overview: lists the files of a package on a PEP 503 index.

    Input parameters:
        index_url: the root of the index, str
        package: the name of the package, in any spelling, str

    Output parameters:
        out: the (file name, url) of each file, list of tuple; empty when the index cannot be read
    """

    # Most packages are on only some of the indexes, so one that does not answer for a package counts as
    # having no files for it, which lets find() go on to the next index.

    url = index_url.rstrip("/") + "/" + R._norm(package) + "/"
    try:
        html = get(url)
    except OSError:
        return []
    out = []
    for href in re.findall(r'href="([^"]+)"', html):
        full = urllib.parse.urljoin(url, href).split("#")[0]
        out.append((urllib.parse.unquote(full.rsplit("/", 1)[-1]), full))
    return out


def find(package, version, python, indexes):
    """Overview: finds the file of one package version that the image's Python can install on Linux
    x86_64: a wheel for that Python (or any Python), or the source archive.

    Input parameters:
        package: the name of the package, str
        version: the exact version, with its local part (2.13.0+rocm10.1.0), str
        python: the Python of the image (X.Y), str
        indexes: the roots of the indexes, in the order they are tried, list of str

    Output parameters:
        url: the url of the file after redirects, from the first index that has one, str; None when none has
    """

    # compat/rocm.yaml records exact files, not indexes, so the search ends at the address the file is
    # really served from. The order of the indexes makes a ROCm build win over PyPI's of the same version.

    stem = re.sub(r"[-_.]+", "[-_.]", package)
    tags = (f"-cp{python.replace('.', '')}-", "-py3-none-", "-abi3-")
    for index_url in indexes:
        for name, url in links(index_url, package):
            if (re.match(rf"{stem}-{re.escape(version)}-", name, re.I) and name.endswith(".whl")
                    and (("linux" in name and "x86_64" in name) or name.endswith("-any.whl")) and any(t in name for t in tags)) \
                    or re.fullmatch(rf"{stem}-{re.escape(version)}\.tar\.gz", name, re.I):
                with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
                    return r.geturl()
    return None


def newest(req, python):
    """Overview: chooses a version for a requirement that does not pin one.

    Input parameters:
        req: the requirement, Requirement
        python: the Python of the image (X.Y), str

    Output parameters:
        version: the newest stable version on PyPI that the requirement allows and that has a file for
            this Python, str; None when there is none
    """

    # A new version can be on PyPI before it has a wheel for the image's Python, so the versions are
    # tried from the newest down until one can be installed.

    releases = json.loads(get(f"https://pypi.org/pypi/{R._norm(req.name)}/json"))["releases"]
    for v in sorted((Version(v) for v in releases if releases[v]), reverse=True):
        if not v.is_prerelease and req.specifier.contains(v) and find(req.name, str(v), python, [PYPI]):
            return str(v)
    return None


def metadata(url):
    """Overview: reads the metadata of a package file, where its requirements are.

    Input parameters:
        url: the url of a wheel or of a source archive (.tar.gz), str

    Output parameters:
        metadata_text: a wheel's METADATA, or a source archive's PKG-INFO, str
    """

    # ROCm wheels are large, so only their METADATA is fetched. A source archive cannot be read in part,
    # but it is small (TheRock's `rocm` is one), so it is downloaded whole.

    if not url.endswith(".tar.gz"):
        return R._remote_metadata(url)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        member = next(m for m in t.getmembers() if m.name.endswith("/PKG-INFO") and m.name.count("/") == 1)
        return t.extractfile(member).read().decode()


def requirements(meta, python, extra=""):
    """Overview: reads what a file requires when it is installed in the image (Linux x86_64).

    Input parameters:
        meta: the text of the file's metadata, str
        python: the Python of the image (X.Y), str
        extra: an extra of the package (device-gfx950), str; empty for what it requires without extras

    Output parameters:
        out: the requirements that apply, list of Requirement: with an extra, only those of that extra
    """

    # The script runs on the workflow's runner, not in the image, so the markers are evaluated against a
    # description of the image. Extras are kept apart because stack() reads the device wheels from them.

    env = {"python_version": python, "python_full_version": python + ".0", "sys_platform": "linux",
           "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix",
           "implementation_name": "cpython", "platform_python_implementation": "CPython", "extra": extra}
    out = []
    for line in meta.splitlines():
        if line.startswith("Requires-Dist:"):
            req = Requirement(line.split(":", 1)[1].strip())
            of_extra = bool(req.marker) and "extra" in str(req.marker)
            if of_extra == bool(extra) and (not req.marker or req.marker.evaluate(env)):
                out.append(req)
    return out


def pinned(req):
    """Overview: reads the version a requirement pins exactly.

    Input parameters:
        req: the requirement, Requirement

    Output parameters:
        version: the version of its only specifier when that is ==, str; None otherwise
    """
    specs = list(req.specifier)
    return specs[0].version if len(specs) == 1 and specs[0].operator == "==" else None


def own(package):
    """Overview: names the main package of the component that installs a package (a torch device wheel's:
    torch), which is how ties are recorded.

    Input parameters:
        package: the name of a package that has a Dockerfile step, str

    Output parameters:
        component_package: the first package of that step in rocm.py STEPS, str
    """
    return R.STEPS[FW][R.step_of(FW, package)][0]


def stack(vllm_url, vllm_version, python, index_url):
    """Overview: discovers every wheel of the release, starting from vLLM's own, and exits with the full
    list of what is missing when any of them has no file.

    Input parameters:
        vllm_url: the url of the vLLM wheel, str
        vllm_version: its version, with its ROCm part (0.35.0+rocm101), str
        python: the Python of the image (X.Y), str
        index_url: the root of vLLM's wheel index for this release and ROCm, str

    Output parameters:
        out: the wheels in the order of the Dockerfile's steps, list of dict
            package: the name of the package, str
            version: its version, str
            ties: the packages of other components it requires exactly, list of str
            url: the url of its file, str
    """
    indexes = [index_url, *THEROCK, PYPI]
    found, metas, todo, missing = {"vllm": (vllm_version, vllm_url)}, {}, ["vllm"], []

    def add(name, version, why):
        """Overview: records a package in `found`, or in `missing` when it has no version or no file.

        Input parameters:
            name: the name of the package, str
            version: the version to find, str or None
            why: what asked for the package, for the error message, str

        Output parameters:
            added: whether the package was found, bool
        """

        # A missing file does not stop the discovery: the misses are gathered with their reasons, so one
        # failed run of the workflow shows everything that has to be resolved.

        url = version and find(name, version, python, indexes)
        if url:
            found[name] = (version, url)
        else:
            missing.append(f"{name}=={version} ({why})")
        return bool(url)

    # Every component reached through requirements, from vLLM's.

    while todo:
        package = todo.pop(0)
        metas[package] = metadata(found[package][1])
        for req in requirements(metas[package], python):
            name = R._norm(req.name)
            if name not in found and R.step_of(FW, name) and add(name, pinned(req) or newest(req, python),
                                                                f"required by {package}: {req}"):
                todo.append(name)

    # The ROCm SDK its torch is built on, and its parts.

    m = re.search(r"\+rocm(\d+\.\d+\.\d+)", found.get("torch", ("",))[0])
    if not m:
        sys.exit(f"vllm_release.py: no ROCm version in torch's ({found.get('torch')})")
    for package in ("rocm",) + SDK_PARTS:
        add(package, m.group(1), "the ROCm SDK of torch")
    if "rocm" in found:
        metas["rocm"] = metadata(found["rocm"][1])

    # Each device wheel of the GPUs vLLM requires torch's for: what each one's extra device-<gfx> requires.

    gpus = sorted({e for r in requirements(metas["vllm"], python) if R._norm(r.name) == "torch" for e in r.extras})
    for owner in DEVICES:
        for gpu in gpus:
            for req in requirements(metas.get(owner, ""), python, extra=gpu):
                name = R._norm(req.name)
                if name not in found and R.step_of(FW, name):
                    add(name, pinned(req), f"the {gpu} extra of {owner}")
    if missing:
        sys.exit("vllm_release.py: not found: " + "; ".join(missing))

    # The entries follow the order the Dockerfile installs them in, each component's main package first.
    # Ties are kept only between components of this release, since those are what must be updated together.

    order = list(R.STEPS[FW])
    comps = {own(p) for p in found}
    out = []
    for p, (version, url) in sorted(found.items(), key=lambda kv: (order.index(R.step_of(FW, kv[0])), kv[0] != own(kv[0]))):
        ties = {own(t) for t in R.metadata_pins(metas[p]) if R.step_of(FW, t)} if p in metas else set()
        out.append({"package": p, "version": version, "ties": sorted(ties & comps - {own(p)}), "url": url})
    return out


def merge_inspected(wheels, path, python, indexes):
    """Overview: replaces what was discovered with what the release image holds (the output of
    `rocm.py inspect` run in it), and exits when the two cannot be reconciled.

    Input parameters:
        wheels: the discovered wheels, as stack() returns them, list of dict
        path: the file with the output of `rocm.py inspect`, str
        python: the Python of the vLLM wheel (X.Y), str
        indexes: the roots of the indexes, in the order they are tried, list of str

    Output parameters:
        out: the same packages with the image's versions and ties, list of dict (the keys of stack())
    """
    data = R._yaml(path)
    if str(data.get("python")) != python:
        sys.exit(f"vllm_release.py: the image's Python is {data.get('python')}, its vLLM wheel's {python}")

    # The image is the authority on what was shipped: requirements only say what could have been. A url
    # stays valid while the versions agree; otherwise the image's version needs a file of its own.

    held = {w["package"]: w for w in data.get("wheels") or []}
    out, missing = [], []
    for w in wheels:
        i = held.get(w["package"])
        if i is None:
            missing.append(f"{w['package']} (not in the inspected image)")
            continue
        version = str(i["version"])
        url = w["url"] if version == str(w["version"]) or w["url"].startswith("git+") else find(w["package"], version, python, indexes)
        if not url:
            missing.append(f"{w['package']}=={version} (the image's version; no file on {', '.join(indexes)})")
            continue
        out.append({"package": w["package"], "version": version, "ties": list(i.get("ties") or []), "url": url})
    if missing:
        sys.exit("vllm_release.py: " + "; ".join(missing))
    return out


def main():
    """Overview: prints, for $GITHUB_OUTPUT, the vLLM release and whether compat/rocm.yaml records it, and,
    when it does not, what `rocm.py add-image` needs, with the wheels in <out>/WHEELS.

    Input parameters:
        none: the command line gives --matrix, --out, --tag and --inspected

    Output parameters:
        exit_status: 0 when the release was read, int
    """

    # The workflow runs this twice for a new release: first to discover it, then with --tag and
    # --inspected to correct the wheels from the image. The tag is printed first, as every outcome needs it.

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", default="compat/rocm.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="", help="a vLLM tag (default: the latest stable one on Docker Hub)")
    p.add_argument("--inspected", default="", help="what `rocm.py inspect` printed in the release image: "
                                                   "its versions and ties replace the discovered ones")
    a = p.parse_args()
    tag = a.tag or latest_tag()
    version = tag.lstrip("v")
    print(f"tag={tag}")

    # Already recorded (in any release)?

    matrix = R.load_matrix(a.matrix)
    for rel in (matrix.get("releases") or {}).values():
        for layer in ((((rel or {}).get("frameworks") or {}).get(FW) or {}).get("images") or {}).values():
            if str((layer or {}).get("base", "")).split("@")[0] == f"vllm/vllm-openai-rocm:{tag}":
                print("recorded=true")
                return 0
    print("recorded=false")

    digest = json.loads(get(f"{HUB}/{tag}")).get("digest", "")
    if not digest.startswith("sha256:"):
        sys.exit(f"vllm_release.py: no digest for vllm/vllm-openai-rocm:{tag}")

    # The ROCm it is built on: vLLM's index has one folder per ROCm (rocm101 = 10.1).

    folders = sorted(set(re.findall(r'href="(rocm\d+)/"', get(f"{WHEELS}/{version}/"))))
    if len(folders) != 1:
        sys.exit(f"vllm_release.py: {tag} has wheels for {folders or 'no ROCm'} on {WHEELS}/{version}/: "
                 "one is expected (which one its image is built on needs a person)")
    variant = folders[0]
    digits = variant[len("rocm"):]
    rocm = f"{digits[:-1]}.{digits[-1]}"
    index_url = f"{WHEELS}/{version}/{variant}/"

    # Its vLLM wheel, and its Python.

    python = next((f"{m.group(1)}.{m.group(2)}" for name, _ in links(index_url, "vllm")
                   for m in [re.match(rf"vllm-{re.escape(version)}\+{variant}-cp(\d)(\d+)-.*x86_64", name)] if m), None)
    vllm_url = python and find("vllm", f"{version}+{variant}", python, [index_url])
    if not vllm_url:
        sys.exit(f"vllm_release.py: no vllm=={version}+{variant} wheel on {index_url}")
    wheels = stack(vllm_url, f"{version}+{variant}", python, index_url)
    if a.inspected:
        wheels = merge_inspected(wheels, a.inspected, python, [index_url, *THEROCK, PYPI])

    # Hand the release to the next steps of the workflow: the wheels in a file, since they are many lines,
    # and the rest as step outputs. The image is named by its shortest version (0.35.0 is vllm-0.35).

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "WHEELS"), "w") as f:
        f.write("".join(f"- {R.wheel_line(w)}\n" for w in wheels))
    minor = version.rsplit(".", 1)[0] if version.endswith(".0") else version
    for k, v in (("name", f"vllm-{minor}"), ("base", f"vllm/vllm-openai-rocm:{tag}@{digest}"), ("rocm", rocm),
                 ("python", python), ("wheels", os.path.join(a.out, "WHEELS"))):
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
