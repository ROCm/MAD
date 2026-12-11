#!/usr/bin/env python3
"""What a vLLM ROCm release is made of, read from upstream, for the Update vLLM Base Image workflow.

  vllm_release.py --matrix compat/rocm.yaml --out <dir> [--tag v0.35.0]

Prints KEY=VALUE lines (for $GITHUB_OUTPUT): the tag, whether compat/rocm.yaml already records it,
and, when it does not, everything `rocm.py add-image` needs: the image digest, the ROCm release it is
built on (the folder of vLLM's wheel index: rocm101 is 10.1), its Python (the wheel's tag: cp314 is
3.14), the ROCm SDK version (torch's: 2.13.0+rocm10.1.0 is 10.1.0), and the METADATA of its vLLM wheel
and of the AITER wheel vLLM pins (which pins FlyDSL), written to <dir>. It also checks that every
wheel those pin is on its index, and that the ROCm SDK is on TheRock's. Reads only: the wheels'
METADATA comes from the zip's directory and that one file (HTTP ranges), not the wheel.
"""
import argparse
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import zipfile

HUB = "https://hub.docker.com/v2/repositories/vllm/vllm-openai-rocm/tags"
WHEELS = "https://wheels.vllm.ai/rocm"
THEROCK = "https://stable.repo.amd.com/rocm/whl-next/"
PYPI = "https://pypi.org/simple/"
# The wheels vLLM pins that come from its index (what compat/rocm.yaml records for an image).
PINNED = ("torch", "torchvision", "torchaudio", "triton", "flash-attn", "amd-aiter")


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
    url = index_url.rstrip("/") + "/" + re.sub(r"[-_.]+", "-", package).lower() + "/"
    try:
        html = get(url)
    except OSError:
        return []
    out = []
    for href in re.findall(r'href="([^"]+)"', html):
        full = urllib.parse.urljoin(url, href).split("#")[0]
        out.append((urllib.parse.unquote(full.rsplit("/", 1)[-1]), full))
    return out


def wheel(index_url, package, version, python=None):
    """The url of package==version's wheel (for python cpXY, Linux x86_64), or None."""
    stem = re.sub(r"[-_.]+", "[-_.]", package)
    for name, url in links(index_url, package):
        if re.match(rf"{stem}-{re.escape(version)}-", name, re.I) and name.endswith(".whl") \
                and ("x86_64" in name or name.endswith("-any.whl")) \
                and (python is None or f"cp{python.replace('.', '')}" in name or "py3-none" in name):
            return url
    return None


class Remote(io.RawIOBase):
    """A file over HTTP, read by ranges (enough for zipfile to read one member)."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req, timeout=60).read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def metadata(url):
    z = zipfile.ZipFile(io.BufferedReader(Remote(url), buffer_size=1 << 16))
    return z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))).decode()


def pins(meta):
    """{package: version} of each requirement pinned to one version (as rocm.py add-image reads them)."""
    out = {}
    for line in meta.splitlines():
        m = re.match(r"Requires-Dist:\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s;,]+)\s*$", line)
        if m:
            out[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", default="compat/rocm.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="", help="a vLLM tag (default: the latest stable one on Docker Hub)")
    a = p.parse_args()
    tag = a.tag or latest_tag()
    version = tag.lstrip("v")
    print(f"tag={tag}")

    # Already recorded (in any release)?
    import yaml
    with open(a.matrix) as f:
        matrix = yaml.safe_load(f)
    for rel in (matrix.get("releases") or {}).values():
        for layer in ((((rel or {}).get("frameworks") or {}).get("vllm") or {}).get("images") or {}).values():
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
    # Its vLLM wheel: its Python, and its METADATA.
    vllm_url, python = None, None
    for name, url in links(index_url, "vllm"):
        m = re.match(rf"vllm-{re.escape(version)}\+{variant}-cp(\d)(\d+)-", name)
        if m and "x86_64" in name:
            vllm_url, python = url, f"{m.group(1)}.{m.group(2)}"
            break
    if not vllm_url:
        sys.exit(f"vllm_release.py: no vllm=={version}+{variant} wheel on {index_url}")
    meta = metadata(vllm_url)
    pinned = pins(meta)
    # The AITER it pins, and the FlyDSL that AITER pins.
    aiter_version = pinned.get("amd-aiter")
    aiter_url = aiter_version and wheel(index_url, "amd-aiter", aiter_version, python)
    if not aiter_url:
        sys.exit(f"vllm_release.py: no amd-aiter=={aiter_version} wheel on {index_url}")
    aiter_meta = metadata(aiter_url)
    # The ROCm SDK: torch's (2.13.0+rocm10.1.0).
    m = re.search(r"\+rocm(\d+\.\d+\.\d+)", pinned.get("torch", ""))
    if not m:
        sys.exit(f"vllm_release.py: no ROCm version in torch's pin ({pinned.get('torch')})")
    rocm_sdk = m.group(1)

    # Every wheel that will be recorded is where the build will look for it.
    missing = [f"{pkg}=={pinned[pkg]} on {index_url}" for pkg in PINNED
               if pkg in pinned and not wheel(index_url, pkg, pinned[pkg], python)]
    flydsl = pins(aiter_meta).get("flydsl")
    if flydsl and not wheel(PYPI, "flydsl", flydsl, python):
        missing.append(f"flydsl=={flydsl} on {PYPI}")
    if not any(n.startswith(f"rocm-{rocm_sdk}.") for n, _ in links(THEROCK, "rocm")):
        missing.append(f"rocm=={rocm_sdk} on {THEROCK}")
    if missing:
        sys.exit("vllm_release.py: not on its index: " + "; ".join(missing))

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "METADATA"), "w") as f:
        f.write(meta)
    with open(os.path.join(a.out, "AITER_METADATA"), "w") as f:
        f.write(aiter_meta)
    minor = version.rsplit(".", 1)[0] if version.endswith(".0") else version
    for k, v in (("name", f"vllm-{minor}"), ("base", f"vllm/vllm-openai-rocm:{tag}@{digest}"), ("rocm", rocm),
                 ("rocm_sdk", rocm_sdk), ("python", python), ("index_name", f"vllm-{version}-{variant}"),
                 ("index_url", index_url), ("metadata", os.path.join(a.out, "METADATA")),
                 ("aiter_metadata", os.path.join(a.out, "AITER_METADATA"))):
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
