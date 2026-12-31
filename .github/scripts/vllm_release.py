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
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def latest_tag():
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
    """[(file name, url)] of a package on a PEP 503 index."""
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
    """The url of package==version, after redirects: a wheel for Python cpXY (or any Python) on Linux
    x86_64, else its source archive, on the first index that has one; None when none has."""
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
    """The newest version on PyPI that a requirement allows and that has a file for Python python."""
    releases = json.loads(get(f"https://pypi.org/pypi/{R._norm(req.name)}/json"))["releases"]
    for v in sorted((Version(v) for v in releases if releases[v]), reverse=True):
        if not v.is_prerelease and req.specifier.contains(v) and find(req.name, str(v), python, [PYPI]):
            return str(v)
    return None


def metadata(url):
    """A file's metadata: a wheel's METADATA, or a source archive's PKG-INFO."""
    if not url.endswith(".tar.gz"):
        return R._remote_metadata(url)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        member = next(m for m in t.getmembers() if m.name.endswith("/PKG-INFO") and m.name.count("/") == 1)
        return t.extractfile(member).read().decode()


def requirements(meta, python, extra=""):
    """[Requirement] a file's metadata requires on Linux x86_64 with Python python (with an extra: only
    those of that extra)."""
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
    """The version a requirement pins exactly, or None."""
    specs = list(req.specifier)
    return specs[0].version if len(specs) == 1 and specs[0].operator == "==" else None


def own(package):
    """The package of the component that installs a package (a torch device wheel's: torch)."""
    return R.STEPS[FW][R.step_of(FW, package)][0]


def stack(vllm_url, vllm_version, python, index_url):
    """[{package, version, ties, url}] of the release's wheels, in the order of the Dockerfile's steps."""
    indexes = [index_url, *THEROCK, PYPI]
    found, metas, todo, missing = {"vllm": (vllm_version, vllm_url)}, {}, ["vllm"], []

    def add(name, version, why):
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

    order = list(R.STEPS[FW])
    comps = {own(p) for p in found}
    out = []
    for p, (version, url) in sorted(found.items(), key=lambda kv: (order.index(R.step_of(FW, kv[0])), kv[0] != own(kv[0]))):
        ties = {own(t) for t in R.metadata_pins(metas[p]) if R.step_of(FW, t)} if p in metas else set()
        out.append({"package": p, "version": version, "ties": sorted(ties & comps - {own(p)}), "url": url})
    return out


def merge_inspected(wheels, path, python, indexes):
    """The wheels with each package's version and ties as the release image holds them (the output of
    `rocm.py inspect` run in it): the discovered url when the version is the same, else that version's file."""
    data = R._yaml(path)
    if str(data.get("python")) != python:
        sys.exit(f"vllm_release.py: the image's Python is {data.get('python')}, its vLLM wheel's {python}")
    held = {w["package"]: w for w in data.get("wheels") or []}
    out, missing = [], []
    for w in wheels:
        i = held.get(w["package"])
        if i is None:
            missing.append(f"{w['package']} (not in the inspected image)")
            continue
        version = str(i["version"])
        url = w["url"] if version == str(w["version"]) else find(w["package"], version, python, indexes)
        if not url:
            missing.append(f"{w['package']}=={version} (the image's version; no file on {', '.join(indexes)})")
            continue
        out.append({"package": w["package"], "version": version, "ties": list(i.get("ties") or []), "url": url})
    if missing:
        sys.exit("vllm_release.py: " + "; ".join(missing))
    return out


def main():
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
