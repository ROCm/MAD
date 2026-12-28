#!/usr/bin/env python3
"""The values a framework Dockerfile builds with, read from compat/rocm.yaml.

The Dockerfile (docker/vllm.ubuntu.amd.Dockerfile) spells out every command; this only decides what
those commands install. It runs once, early in the build, and writes plain shell variables
(/opt/mad/rocm.env) that the steps read: <PREFIX>_FILES for a step's wheels (their exact urls, with
<PREFIX>_PACKAGE / <PREFIX>_VERSION, the step's own package and its version, so a step can skip a
version the base already has), <PREFIX>_REPO and <PREFIX>_COMMIT for a source build, <PREFIX>_URL for a
wheel or archive, <PREFIX>_REQUIREMENT for a pip requirement; and /opt/mad/wheels.html, every exact
file of the stack, which pip reads for every install. A component left out has none of them, and its
step keeps what the base ships. Nobody runs this to build or launch anything (docs/images.md).

compat/rocm.yaml lists each ROCm release as its own file (compat/rocm-<rocm>.yaml; load_matrix reads them as
one). An image (frameworks.<fw>.images.<name> of its release's file) is its base, by digest, its
Python, and its wheels: each foundational package as {package, version, ties, url}, the exact url of
its file. Which step installs a package is read from its name (STEPS). What the image supports is read
from its entries: its Python, the GPUs the ROCm SDK ships device libraries for (its rocm-sdk-device-*
packages), and the ROCm release (the ROCm SDK's version). The stack is the image IMAGE names, else the one whose own base BASE_DOCKER is (a
vLLM release image names its stack). Another stack's image as the base is refused (it would mix two
stacks); any other base (a plain OS) gets the stack from its wheels. A framework whose image is built
from commits (SGLang: rocm_sglang.py) records its stack the same way, but nothing installs from it: its
image says its `gpus`, and it builds only on its own base (BUILDS_ONLY_ON_OWN_BASE). The url of a
package built from a commit is git+<repo>@<commit>.

Which build of each component, highest first:
  1. a build argument (TORCH=, AITER=, VLLM=, ...): a build key from compat/rocm.yaml components,
     a pip requirement, a URL (a wheel), git+<repo>@<commit>, or `none`;
  2. the named image, after the images it extends: its `wheels` and `components` (build keys);
  3. the release's block for this GPU, then its defaults (compat/rocm-<rocm>.yaml frameworks).

Whether the build is verified: built on its image's own base or one its release lists (`bases`), for a
GPU it supports, with no build argument replacing a component, and `verified` has an entry for the
image; the end of the build (rocm.py verify) checks the image holds its wheels' versions.

  rocm.py resolve --framework F [--rocm R] [--gfx G] [--image NAME] [--base IMAGE] [--set PREFIX=VALUE ...] --out DIR
                                  (in the build) write DIR/rocm.env, DIR/wheels.html, DIR/pip-constraints.txt,
                                  DIR/checks.sh
  rocm.py check                   (offline) the Dockerfile, cards, releases and verified list agree; each
                                  entry's url is a file of its version, for the image's Python, and its
                                  ties are packages of the image, built for its release's ROCm
  rocm.py links [--image NAME] [--all]
                                  (network) every wheel's url is there, and each wheel's exact pins agree
                                  with the image's versions and are among its ties
  rocm.py add-image --rocm R --name vllm-X.Y --base IMAGE@sha256:... --python X.Y --wheels FILE
                                  a new vLLM release as a named image under release R (added when new):
                                  its base, its Python and its wheels (FILE: a yaml list of
                                  {package, version, ties, url}); not verified
  rocm.py inspect --image NAME    (a developer tool, in an image) each wheel's entry as the image installs
                                  it, with its ties, and the packages tied to the stack it does not record
  rocm.py verify --out DIR        (at the end of the build) whether the image holds its stack
  rocm.py stack --image NAME [--base IMAGE] [--evidence TEXT]
                                  (in an image: a vLLM release image, or one MAD built) whether it holds
                                  its image's stack; prints its verified entry, or the differences
"""

# Only the standard library is imported here, because this runs early in an image build. PyYAML is
# imported by the functions that read compat/.

import argparse
import collections
import os
import re
import shlex
import sys

# Every path is derived from the location of this file, so the commands work from any directory.

HERE = os.path.dirname(os.path.abspath(__file__))
MAD = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MATRIX = os.path.join(MAD, "compat", "rocm.yaml")
# A framework's Dockerfile; a card builds it with "dockerfile": "../../docker/<framework>".
DOCKERFILES = {"vllm": "docker/vllm.ubuntu.amd.Dockerfile"}
GPUS = ("gfx942", "gfx950")

# What each Dockerfile has a step for: the component, its build argument (the prefix of its
# variables), and the kinds of build its step installs. A build of another kind, or a component
# with no step, is refused: no step would install it.
COMPONENTS = {
    "vllm": {
        # the stack vLLM runs on: the ROCm SDK and torch as wheels, then the kernels
        "rocm-sdk": ("ROCM_SDK", ("files", "requirement")),
        "torch": ("TORCH", ("files", "requirement", "url")),
        "torchvision": ("TORCHVISION", ("files", "requirement", "url")),
        "torchaudio": ("TORCHAUDIO", ("files", "requirement", "url")),
        "torch-c-dlpack-ext": ("TORCH_C_DLPACK_EXT", ("files", "requirement", "url")),
        "triton": ("TRITON", ("files", "requirement", "url")),
        "flash-attn": ("FLASH_ATTN", ("files", "requirement", "url")),
        "amd-aiter": ("AITER", ("files", "source", "url", "requirement")),
        "flydsl": ("FLYDSL", ("files", "requirement", "url")),
        "amdsmi": ("AMDSMI", ("files", "requirement", "url")),
        "tilelang": ("TILELANG", ("files", "requirement", "url")),
        "mooncake": ("MOONCAKE", ("files", "requirement", "url")),
        "vllm": ("VLLM", ("files", "source", "url", "requirement")),
    },
}


# Which Dockerfile step installs each package of an image's wheels: the step's own package (whose version
# is the component's), and the packages that belong to it by name prefix (its device wheels, the ROCm
# SDK's parts).
STEPS = {
    "vllm": {
        "rocm-sdk": ("rocm", "rocm-sdk-"),
        "torch": ("torch", "amd-torch-device-"),
        "torchvision": ("torchvision", "amd-torchvision-device-"),
        "torchaudio": ("torchaudio",),
        "torch-c-dlpack-ext": ("torch-c-dlpack-ext",),
        "triton": ("triton",),
        "flash-attn": ("flash-attn",),
        "amd-aiter": ("amd-aiter",),
        "flydsl": ("flydsl",),
        "amdsmi": ("amdsmi",),
        "tilelang": ("tilelang",),
        "mooncake": ("mooncake-transfer-engine-rocm",),
        "vllm": ("vllm",),
    },
}

# Whether the wheels of a framework's images are only a record of what its release image holds: no
# Dockerfile step installs them, so an image builds on its own base and on no other.

BUILDS_ONLY_ON_OWN_BASE = {"vllm": False}


def step_of(framework, package):
    """The component whose Dockerfile step installs a package, or None.

    Input parameters:
        framework - framework whose Dockerfile steps are searched
        package - distribution name of a wheel

    Output parameters:
        component - component whose step installs the package, None when no step does
    """

    # A package belongs to a step by its exact name, or by a prefix for the wheels that ship next to
    # it, so new device wheels need no new table entry.

    for comp, names in STEPS[framework].items():
        if package == names[0] or any(n.endswith("-") and package.startswith(n) for n in names[1:]):
            return comp
    return None


def supports(layers):
    """What an image supports, from its entries: (python, [gfx], rocm). python is the image's; the GPUs
    are the image's `gpus` when it says them (an image without wheels), else those the ROCm SDK ships
    device libraries for (its rocm-sdk-device-* packages); rocm is the ROCm SDK's X.Y.

    Input parameters:
        layers - entries of one image, parent first

    Output parameters:
        py - Python of the image (X.Y), None when no entry gives one
        gpus - GPU names the image says, else the sorted ones that have ROCm SDK device wheels
        rocm - ROCm release as X.Y, None without a ROCm SDK wheel
    """

    # What an image supports is derived from its own wheels, so it cannot drift from a separately
    # maintained list.

    wheels = [w for l in layers for w in l.get("wheels") or []]
    py = next((str(l["python"]) for l in reversed(layers) if l.get("python")), None)
    gpus = next((l["gpus"] for l in reversed(layers) if l.get("gpus")), None) or \
        sorted({w["package"][len("rocm-sdk-device-"):] for w in wheels if w["package"].startswith("rocm-sdk-device-")},
               key=lambda g: (len(g), g))
    sdk = next((str(w["version"]) for w in wheels if w["package"] == "rocm"), None)
    return py, gpus, (".".join(sdk.split(".")[:2]) if sdk else None)


class RocmError(ValueError):
    pass


def _name(ref):
    """An image reference without its digest (repo:tag).

    Input parameters:
        ref - image reference, with or without a digest

    Output parameters:
        name - the reference as repo:tag
    """
    return str(ref).split("@", 1)[0]


def _names(base):
    """Overview: the names a base goes by, so one base and a base per GPU are compared the same way.

    Input parameters:
        base - one image reference, or a dict of one per GPU

    Output parameters:
        names - set of repo:tag names, empty when there is no base
    """
    return {_name(b) for b in (base.values() if isinstance(base, dict) else [base]) if b}


def wheel_builds(layer, framework="vllm"):
    """{component: (label, entry)} of an image's `wheels` ({package, version, ties, url} each): each
    Dockerfile step's urls, and the version of its own package (what the step compares with the base's).

    Input parameters:
        layer - one image or release entry, with its wheels
        framework - framework whose Dockerfile installs the wheels

    Output parameters:
        builds - each component as (version, entry with files, package and version)
    """

    # Group the wheels by the Dockerfile step that installs them, and refuse any wheel that no step
    # would pick up.

    out = {}
    for w in layer.get("wheels") or []:
        if not isinstance(w, dict) or not all(w.get(k) for k in ("package", "version", "url")):
            raise RocmError(f"wheel {w}: an entry is {{package, version, ties, url}}")
        comp = step_of(framework, w["package"])
        if comp is None:
            raise RocmError(f"{w['package']}: no step of the {framework} Dockerfile installs it")
        e = out.setdefault(comp, {"files": [], "package": None, "version": None})
        e["files"].append(w["url"])
        if w["package"] == STEPS[framework][comp][0]:
            if e["package"]:
                raise RocmError(f"{w['package']} twice")
            e["package"], e["version"] = w["package"], str(w["version"])

    # A step compares its own package with the base to decide whether to install, so a group without
    # that package is unusable.

    for comp, e in out.items():
        if not e["package"]:
            raise RocmError(f"wheels: {comp}'s own package ({STEPS[framework][comp][0]}) is missing")
    return {comp: (e["version"], e) for comp, e in out.items()}


def _yaml(path):
    """Overview: reads one yaml file of compat/, or the wheel list given to add-image.

    Input parameters:
        path - yaml file to read

    Output parameters:
        data - parsed content, an empty dict for an empty file
    """
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def release_file(rocm):
    """The file of a ROCm release, next to compat/rocm.yaml.

    Input parameters:
        rocm - ROCm release (10.0)

    Output parameters:
        file_name - file name of the release, without its directory
    """
    return f"rocm-{rocm}.yaml"


def load_matrix(path=None):
    """compat/rocm.yaml with each release read from its own file (`"10.0": rocm-10.0.yaml`).

    Input parameters:
        path - path of compat/rocm.yaml, None for the one in this checkout

    Output parameters:
        matrix - compat/rocm.yaml with the content of each release in place of its file name
    """

    # Callers see one matrix, so none of them needs to know that each release lives in its own file.

    path = path or MATRIX
    matrix = _yaml(path)
    for rocm, ref in list((matrix.get("releases") or {}).items()):
        if isinstance(ref, str):
            matrix["releases"][rocm] = _yaml(os.path.join(os.path.dirname(path), ref))
    return matrix


def base_for(base, gfx):
    """A base given once for every GPU, or one per GPU.

    Input parameters:
        base - one base for every GPU, or a dict of one per GPU
        gfx - GPU the image is built for

    Output parameters:
        base - the base image for that GPU
    """

    # A GPU missing from a per-GPU base is an error, because falling back to the base of another GPU
    # would build an image that fails at run time.

    if isinstance(base, dict):
        if gfx not in base:
            raise RocmError(f"no base image for {gfx} (has: {', '.join(base)})")
        return base[gfx]
    return base


def kind(entry):
    """Overview: tells which kind of build an entry is, which decides whether a Dockerfile step can
    install it.

    Input parameters:
        entry - build entry of a component, or None

    Output parameters:
        kind - source, url, requirement, files or run, None when it is none of them
    """

    # The order sets which kind wins when an entry has more than one.

    for k in ("source", "url", "requirement", "files", "run"):
        if (entry or {}).get(k):
            return k
    return None


# ------------------------------------------------------------------------------------- selection
def defaults(matrix, framework, rocm):
    """Overview: looks up what a ROCm release records for a framework, with an error that lists the
    valid choices.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework to look up
        rocm - ROCm release to look up

    Output parameters:
        fw - the framework block of the release
    """

    # An unknown release and a release without this framework are reported separately, since the user
    # fixes them differently.

    rel = (matrix.get("releases") or {}).get(str(rocm))
    if rel is None:
        raise RocmError(f"ROCm release {rocm!r} is not in compat/rocm.yaml "
                        f"(have: {', '.join(str(r) for r in matrix.get('releases') or {})})")
    fw = (rel.get("frameworks") or {}).get(framework)
    if fw is None:
        have = [r for r, v in (matrix.get("releases") or {}).items() if framework in (v.get("frameworks") or {})]
        raise RocmError(f"release {rocm} has no {framework} defaults (releases with {framework}: "
                        f"{', '.join(str(h) for h in have) or 'none'})")
    return fw


def release_for(matrix, framework, base=None, image=None):
    """The release whose `framework` has the image IMAGE names, else the image whose base this is, else
    None. Each vLLM release image is recorded under the ROCm release it is built on.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework whose images are searched
        base - base image to look for, by name
        image - named image to look for, tried before base

    Output parameters:
        rocm - release that records the image, None when none does
    """

    # An explicit image name takes precedence over the base, so IMAGE still selects the stack when the
    # base is a plain OS.

    for want, key in ((image, "name"), (base, "base")):
        if not want:
            continue
        for rocm, rel in (matrix.get("releases") or {}).items():
            for n, layer in (((rel.get("frameworks") or {}).get(framework) or {}).get("images") or {}).items():
                if (n == want) if key == "name" else (_name(want) in _names((layer or {}).get("base"))):
                    return str(rocm)
    return None


def latest_release(matrix, framework):
    """Overview: picks the release to fall back on when neither the image nor the base names one.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework the release must have

    Output parameters:
        rocm - highest release number that has the framework
    """

    # Releases are compared by their numeric parts, so 10.0 ranks above 9.2.

    have = [str(r) for r, v in (matrix.get("releases") or {}).items() if framework in (v.get("frameworks") or {})]
    if not have:
        raise RocmError(f"compat/rocm.yaml has no release with {framework}")
    return max(have, key=lambda r: tuple(int(x) for x in re.findall(r"\d+", r)))


def named_image(fw, name, rocm, framework):
    """The layers of a named image, parent first: [(name, layer)] following `extends`.

    Input parameters:
        fw - framework block of a release
        name - image to resolve
        rocm - release, for error messages
        framework - framework, for error messages

    Output parameters:
        chain - (name, layer) pairs, parent first
    """

    # Parents come first so that later layers override them. Loops and unknown names are refused here,
    # before anything is built.

    images = fw.get("images") or {}
    chain, seen = [], []
    while name:
        if name in seen:
            raise RocmError(f"image {name}: `extends` loops ({' -> '.join(seen + [name])})")
        if name not in images:
            raise RocmError(f"image {name!r} is not one of release {rocm}'s {framework} images "
                            f"({', '.join(images) or 'none'})")
        seen.append(name)
        chain.insert(0, (name, images[name] or {}))
        name = (images[name] or {}).get("extends")
    return chain


def _override(builds, value):
    """A build argument's value as (build entry, label).

    Input parameters:
        builds - named builds of the component in compat/rocm.yaml
        value - value of the build argument

    Output parameters:
        entry - build entry, None when the component is left out
        label - text that identifies the build in rocm.env
    """

    # One build argument accepts several forms. Known build keys are tried before URLs, and anything
    # unrecognized is left to pip as a requirement.

    value = value.strip()
    if value.lower() == "none":
        return None, "none"
    if value in builds:
        return builds[value], value
    if value.startswith("git+") and "@" in value[4:]:
        repo, commit = value[4:].rsplit("@", 1)
        return {"source": {"repo": repo, "commit": commit}}, value
    if value.startswith(("http://", "https://")):
        return {"url": value}, value
    return {"requirement": value}, value


def select(matrix, framework, rocm, gfx, base=None, overrides=None, image=None, base_has_framework=False,
           python=None):
    """{component: (label, entry or None)}, the extras, and whether a run verified this selection.
    base_has_framework: the base already holds the framework (resolve looks inside the base); python:
    the build's Python (X.Y), checked against the image's.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework to build
        rocm - ROCm release that supplies the defaults
        gfx - GPU to build for, empty when none is named
        base - BASE_DOCKER of the build, None for the base of the image
        overrides - build arguments by prefix, empty values are ignored
        image - named image, None to let the base decide
        base_has_framework - whether the base already holds the framework
        python - Python of the build (X.Y), None to skip that check

    Output parameters:
        selection - dict of the image, base, components, extras, overrides and verified entry
    """

    # Gather what the release offers and which base each image owns; the stack is identified from
    # these.

    table = COMPONENTS[framework]
    fw = defaults(matrix, framework, rocm)
    images = fw.get("images") or {}
    own = {n: (l or {})["base"] for n, l in images.items() if (l or {}).get("base")}
    # The stack is the image IMAGE names, else the image whose own base this is (a vLLM release image
    # names its stack), else the release's defaults when it has a base of its own.
    if not image and base:
        mine = [n for n, b in own.items() if _name(base) in _names(b)]
        if len(mine) == 1:
            image = mine[0]
    # A base no image names, that holds the framework (a nightly, an older release, an image of one's
    # own), builds as it ships: nothing installs but the build arguments, and it is not verified.
    shipped = bool(not image and not fw.get("base") and base and base_has_framework)
    if not image and not fw.get("base") and not shipped:
        names = ", ".join(images) or "none"
        raise RocmError((f"BASE_DOCKER {base} is no image of release {rocm}'s {framework} and holds no {framework}; "
                         if base else "")
                        + f"name the stack with IMAGE=<{'|'.join(images) or 'an image'}> (images: {names})")
    # The layers, lowest first: the release, its GPU block, the named image (after the images it
    # extends, each with its GPU block). A base as it ships has none, except the release's components
    # when the framework builds only on its own base: they are what its build adds to every base.
    shipped_layers = [{"components": fw.get("components") or {}}] if BUILDS_ONLY_ON_OWN_BASE[framework] else []
    layers = shipped_layers if shipped else [fw, fw.get(gfx) or {}]
    for _, layer in (named_image(fw, image, rocm, framework) if image else []):
        layers += [layer, layer.get(gfx) or {}]
    # An image's wheels are built for its Python: a build on another cannot install them.
    want_py = supports(layers)[0]
    if python and want_py and str(python) != want_py:
        raise RocmError(f"IMAGE={image} is built for Python {want_py}, but this build has Python {python}: "
                        f"pass --build-arg PYTHON_VERSION={want_py} (on a plain OS)")

    # Combine the layers into one build per component. Later layers win, and within a layer a recorded
    # wheel wins over a named build.

    comps = matrix.get("components") or {}
    chosen, notes = {}, []
    merged = {}
    _, gpus, _ = supports(layers)
    for layer in layers:
        merged.update(layer.get("components") or {})
        if not BUILDS_ONLY_ON_OWN_BASE[framework]:
            merged.update(wheel_builds(layer, framework))

    # Refuse anything the Dockerfile has no step for, since it would otherwise be silently missing
    # from the image.

    for comp, key in merged.items():
        if isinstance(key, tuple):                 # a wheel of the image (`wheels:`)
            if comp not in table:
                raise RocmError(f"{comp}: the {framework} Dockerfile has no step for it")
            chosen[comp] = key
            continue
        if comp not in table:
            raise RocmError(f"{comp}: the {framework} Dockerfile has no step for it")
        if key is None:
            chosen[comp] = ("none", None)
        elif key not in (comps.get(comp) or {}):
            raise RocmError(f"{comp} {key} is not a build in compat/rocm.yaml components")
        else:
            chosen[comp] = (key, comps[comp][key])

    # Build arguments are applied last, so a user can replace any single component. Each one is noted,
    # because it makes the build unverified.

    by_prefix = {prefix: comp for comp, (prefix, _) in table.items()}
    for prefix, value in (overrides or {}).items():
        if not (value and value.strip()):
            continue
        if prefix not in by_prefix:
            raise RocmError(f"{prefix}: not a build argument of the {framework} Dockerfile "
                            f"({', '.join(sorted(by_prefix))})")
        comp = by_prefix[prefix]
        entry, label = _override(comps.get(comp) or {}, value)
        chosen[comp] = (label, entry)
        notes.append(f"{prefix}={label} (build argument)")

    # Check the final choice, whichever layer or argument it came from, against what its step can
    # install and the GPU being built for.

    for comp, (label, entry) in list(chosen.items()):
        if entry is None:
            continue
        forms = table[comp][1]
        if kind(entry) not in forms:
            raise RocmError(f"{comp} {label}: a {kind(entry)} build; the Dockerfile's step installs "
                            f"{' or '.join(forms)}")
        if (entry.get("source") or {}).get("patches"):
            raise RocmError(f"{comp} {label}: MAD holds no patch files; build from the commit that carries the change")
        if entry.get("gpu_arch") and gfx not in entry["gpu_arch"]:
            chosen[comp] = (f"{label} (not on {gfx})", None)
    # The GPU is needed when the image is built for one: a source build compiles for it, and a base
    # given per GPU is chosen by it. Otherwise (a release image, and wheels) it may be left out.
    base_spec = next((l["base"] for l in reversed(layers) if l.get("base")), None)
    needs = sorted(c for c, (_, e) in chosen.items() if e is not None and e.get("source"))
    if not gfx and (needs or isinstance(base_spec, dict)):
        raise RocmError("set MAD_SYSTEM_GPU_ARCHITECTURE (--build-arg): "
                        + (f"{', '.join(needs)} build{'s' if len(needs) > 1 else ''} from source for one GPU"
                           if needs else "the base image differs per GPU")
                        + ", and an image built for the wrong one fails at run time")

    # Settle which base the build uses and whether it is compatible with the selected stack.

    want = base if shipped else base_for(base_spec, gfx)
    if shipped:
        notes.append(f"base {base} as it ships (no image of release {rocm} names it)")
    elif base and _name(base) != _name(want):
        if BUILDS_ONLY_ON_OWN_BASE[framework]:
            raise RocmError(f"IMAGE={image} is {want}, but BASE_DOCKER is {base}: no step installs the wheels of {framework} images, "
                            f"so it builds only on its own base: pass BASE_DOCKER={want}")
        # Another stack's image as the base would mix two stacks: refused. Any other base (a plain OS,
        # where the stack installs from its wheels; an image of one's own) builds, not verified until
        # an entry names it.
        known = _names(fw.get("base")) if fw.get("base") else set()
        for b in own.values():
            known |= _names(b)
        if _name(base) in known:
            raise RocmError(f"IMAGE={image} is {want}, but BASE_DOCKER is {base} (another stack's image): pass "
                            f"BASE_DOCKER={want}, or a plain OS (e.g. ubuntu:22.04) to build it from its wheels")
        notes.append(f"base {base} (the image's base: {want})")
    # A build argument for a component makes another stack: not verified. Otherwise the entry with this
    # build's key: its release, framework, image, base (by name: a tag is enough) and Python, whose GPUs
    # (gfx, a list) include the one it is built for. What a verified build holds is the image's stack,
    # confirmed at the end of the build against what the image holds.
    verified, expect = None, None
    if not shipped and not any(n.endswith("(build argument)") for n in notes):
        used = base or want
        own = _name(used) == _name(want)                  # the image's own base (its, its release's, per GPU)
        bases = {_name(b) for b in ((matrix.get("releases") or {}).get(str(rocm)) or {}).get("bases") or []}
        supported = (own or _name(used) in bases) and (not gfx or not gpus or gfx in gpus)
        for v in matrix.get("verified") or []:
            if supported and (str(v.get("rocm")), v.get("framework"), v.get("image")) == (str(rocm), framework, image):
                verified, expect = v, stack(matrix, framework, rocm, image)
                break
    # pip constraints, build env and checks add up, in the layers' order.
    extras = {"pip_constraints": [], "build_env": {}, "checks": []}
    for layer in layers:
        extras["pip_constraints"] += [c for c in layer.get("pip_constraints") or [] if c not in extras["pip_constraints"]]
        extras["build_env"].update(layer.get("build_env") or {})
        extras["checks"] += list(layer.get("checks") or [])
    return {"framework": framework, "rocm": str(rocm), "gfx": gfx, "image": image or None,
            "base": base or want, "components": chosen, "extras": extras, "overridden": notes,
            "verified": verified, "expect": expect}





def own_base(matrix, framework, rocm, image, gfx=""):
    """The base a named image builds on when none is given: its own, after the images it extends, else
    its release's; the one for gfx when it differs per GPU (None when it does and gfx is not given).

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework of the image
        rocm - release that records the image
        image - named image
        gfx - GPU, needed only when the base differs per GPU

    Output parameters:
        base - base image reference, None when it cannot be determined
    """

    # This follows the same layer order as select, so both agree on the base. Here an undetermined
    # base is an answer, not an error.

    fw = defaults(matrix, framework, rocm)
    layers = [fw, fw.get(gfx) or {}]
    for _, layer in named_image(fw, image, rocm, framework):
        layers += [layer, layer.get(gfx) or {}]
    spec = next((l["base"] for l in reversed(layers) if l.get("base")), None)
    try:
        return base_for(spec, gfx) if spec else None
    except RocmError:
        return None


def stack(matrix, framework, rocm, image):
    """{component: version} a build of the image holds: the version of each step's own package, and
    its Python.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework of the image
        rocm - release that records the image
        image - named image

    Output parameters:
        versions - expected version of each component that contents() can read, and of Python
    """

    # The result is compared with contents(), so it is limited to the components that can be read back
    # from an installed environment. A package whose version is its commit has no installed version.

    fw = defaults(matrix, framework, rocm)
    layers = [l for _, l in named_image(fw, image, rocm, framework)]
    out = {comp: str(v) for l in layers for comp, (v, e) in wheel_builds(l, framework).items() if not e["files"][0].endswith(f"@{v}")}
    py = supports(layers)[0]
    if py:
        out["python"] = py
    return {k: v for k, v in out.items() if k in CONTENTS or k == "python"}


# ------------------------------------------------------------------------------------- the values
def variables(sel):
    """[(name, value)]: what each component's step reads, in the Dockerfile's order.

    Input parameters:
        sel - selection returned by select

    Output parameters:
        pairs - (name, value) pairs for rocm.env
    """

    # These names are the interface between this script and the Dockerfile steps. A component that is
    # left out gets only its _BUILD label, so its step keeps what the base ships.

    out = []
    for comp, (prefix, _) in COMPONENTS[sel["framework"]].items():
        if comp not in sel["components"]:
            continue
        label, entry = sel["components"][comp]
        out.append((f"{prefix}_BUILD", label))
        if entry is None:
            continue
        if entry.get("files"):
            out += [(f"{prefix}_FILES", " ".join(entry["files"])), (f"{prefix}_PACKAGE", entry["package"]),
                    (f"{prefix}_VERSION", entry["version"])]
        elif entry.get("source"):
            out += [(f"{prefix}_REPO", entry["source"]["repo"]), (f"{prefix}_COMMIT", str(entry["source"]["commit"]))]
        elif entry.get("url"):
            out.append((f"{prefix}_URL", entry["url"]))
        else:
            req = entry["requirement"]
            out.append((f"{prefix}_REQUIREMENT", req))
            name, sep, version = req.partition("==")
            if sep and not any(c in version for c in "<>=!~,;"):
                out += [(f"{prefix}_PACKAGE", name.split("[")[0].strip()), (f"{prefix}_VERSION", version.strip())]
        out += [(f"{prefix}_{k}", str(v)) for k, v in (entry.get("env") or {}).items()]
    return out + [(k, str(v)) for k, v in sel["extras"]["build_env"].items()]


def _pins(sel):
    """(package, version) of each selected wheel pinned to one version.

    Input parameters:
        sel - selection returned by select

    Output parameters:
        pins - (package, version) pairs
    """
    v = dict(variables(sel))
    return [(v[f"{prefix}_PACKAGE"], v[f"{prefix}_VERSION"]) for comp, (prefix, _) in COMPONENTS[sel["framework"]].items()
            if f"{prefix}_PACKAGE" in v]


def status(sel):
    """Overview: says whether the selection is covered by a verified entry, and if not, what changed it.

    Input parameters:
        sel - selection returned by select

    Output parameters:
        text - the status line; verify replaces it at the end of the build
    """

    # VERIFIED is provisional here: only verify, at the end of the build, sees what the image holds.

    if sel["verified"]:
        return f"VERIFIED if the image holds its stack (checked at the end): {sel['verified'].get('evidence')}"
    return ("NOT VERIFIED: no run in compat/rocm.yaml `verified` covers this selection"
            + (" (" + "; ".join(sel["overridden"]) + ")" if sel["overridden"] else ""))


def env_text(sel):
    """Overview: renders rocm.env, which the Dockerfile steps source and the image keeps as a record of
    its build.

    Input parameters:
        sel - selection returned by select

    Output parameters:
        text - content of rocm.env
    """

    # The header records the release, image, base and status, so a finished image can be traced to its
    # stack.

    head = [f"# {sel['framework']} on ROCm {sel['rocm']} for {sel['gfx'] or 'any GPU'}"
            + (f", IMAGE={sel['image']}" if sel["image"] else ""),
            f"# base {sel['base']}", f"# {status(sel)}"]
    return "\n".join(head + [f"export {k}={shlex.quote(v)}" for k, v in variables(sel)]) + "\n"


def write(sel, out):
    """Overview: writes the files that the rest of the image build reads.

    Input parameters:
        sel - selection returned by select
        out - output directory, created when missing

    Output parameters:
        none - the files are written to out
    """
    os.makedirs(out, exist_ok=True)
    x = sel["extras"]
    # The pinned wheels constrain every later install too, so no dependency swaps them for other builds.
    pins = [f"{p}=={v}" for p, v in _pins(sel)]
    constraints = x["pip_constraints"] + [c for c in pins if c not in x["pip_constraints"]]

    # Each file serves a later stage: rocm.env the install steps, verified.json the final verify, and
    # checks.sh the checks of the selected layers.

    import json
    files = {"rocm.env": env_text(sel),
             "verified.json": json.dumps({"entry": sel["verified"], "expect": sel.get("expect"),
                                          "status": status(sel)}, indent=1) + "\n",
             "pip-constraints.txt": "".join(f"{c}\n" for c in constraints),
             "checks.sh": "set -eo pipefail\n" + "".join(f"{c}\n" for c in x["checks"])}
    # Every exact file of the stack on one page, which pip reads (PIP_FIND_LINKS) for every install: a
    # wheel that requires another of the stack (torch Triton, vLLM a device wheel) gets its recorded file.
    links = [u for _, (_, e) in sel["components"].items() if e and e.get("files") for u in e["files"]]
    files["wheels.html"] = "<html><body>\n" + "".join(f'<a href="{u}">{u.rsplit("/", 1)[-1]}</a><br>\n' for u in links) \
        + "</body></html>\n"

    # Everything is written at the end, once all the contents have been built.

    for name, text in files.items():
        with open(os.path.join(out, name), "w") as f:
            f.write(text)


# ------------------------------------------------------------------------------------- offline check
def cards(root=MAD):
    """Overview: yields every static model card, so check can validate the ones that build these
    Dockerfiles.

    Input parameters:
        root - MAD checkout to search

    Output parameters:
        card - yields (registry path relative to root, card) pairs
    """
    import json

    # Registries are visited in sorted order, so problems are reported in the same order on every
    # machine.

    for dirpath, _, files in sorted(os.walk(os.path.join(root, "scripts"))):
        if "models.json" in files:
            path = os.path.join(dirpath, "models.json")
            with open(path) as f:
                for card in json.load(f):
                    yield os.path.relpath(path, root), card


def dockerfile_args(path):
    """{ARG name: default} of a Dockerfile (several on one line, as `ARG A= B=` declares them).

    Input parameters:
        path - Dockerfile to read

    Output parameters:
        args - default of each ARG, empty when it has none
    """

    # The first declaration wins, because an ARG repeated in a later build stage usually carries no
    # default.

    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith("ARG "):
                for part in line.split()[1:]:
                    name, _, value = part.partition("=")
                    out.setdefault(name, value)
    return out


def dockerfile_base(args, gfx):
    """The base a Dockerfile builds on for gfx when nobody passes one: BASE_DOCKER_<GFX>, whose default
    may be ${BASE_DOCKER}, else BASE_DOCKER.

    Input parameters:
        args - ARG defaults from dockerfile_args
        gfx - GPU to build for

    Output parameters:
        base - default base image for that GPU
    """
    v = args.get(f"BASE_DOCKER_{gfx.upper()}")
    return args.get("BASE_DOCKER") if v in (None, "", "${BASE_DOCKER}", "$BASE_DOCKER") else v


def image_ties(rocm, layer, framework="vllm"):
    """What ties an image's wheels together, offline: each entry is one package, at most once, installed
    by a step, its url a wheel or source archive of its version (for the image's Python); its ties are
    packages of the image; and it is built on its release's ROCm (the ROCm SDK's version, torch's
    +rocmX.Y.Z, vLLM's +rocmXY0). An image of a framework without wheels says its GPUs instead.

    Input parameters:
        rocm - release that records the image
        layer - image entry, with its wheels and Python
        framework - framework whose Dockerfile installs the wheels

    Output parameters:
        problems - one sentence per problem, empty when the image is consistent
    """
    from urllib.parse import unquote

    # The remaining checks assume well-formed entries that all belong to a step, so stop at the first
    # structural error.

    try:
        wheel_builds(layer, framework)
    except RocmError as e:
        return [str(e)]
    gpus = layer.get("gpus")
    if BUILDS_ONLY_ON_OWN_BASE[framework] and not (isinstance(gpus, list) and gpus and all(re.fullmatch(r"gfx[0-9a-z]+", str(gpu)) for gpu in gpus)):
        return [f"gpus {gpus!r} is not a list of GPUs ([gfx942], [gfx950], ...): {framework} images say the GPUs they are built for"]

    # Compare each entry with its own file name, which catches a version or url updated without the
    # other.

    out, seen = [], set()
    wheels = layer.get("wheels") or []
    py = str(layer.get("python") or "")
    own = {STEPS[framework][step_of(framework, w["package"])][0] for w in wheels}
    for w in wheels:
        name, version = unquote(str(w["url"]).rsplit("/", 1)[-1]), str(w["version"])
        if w["package"] in seen:
            out.append(f"{w['package']} twice")
        seen.add(w["package"])
        if str(w["url"]).startswith("git+"):
            if not re.fullmatch(r"git\+https://\S+@[0-9a-f]{40}", str(w["url"])):
                out.append(f"{w['package']}: {w['url']} is not git+https://<repo>@<full commit>")
        elif not name.endswith((".whl", ".tar.gz")):
            out.append(f"{w['package']}: {name} is neither a wheel nor a source archive")
        elif version not in name:
            out.append(f"{w['package']}: {name} is not version {version}")
        elif name.endswith(".whl") and py and not any(t in name for t in (f"-cp{py.replace('.', '')}-", "-py3-none-", "-abi3-")):
            out.append(f"{w['package']}: {name} is not for Python {py}")
        for t in w.get("ties") or []:
            if t not in own:
                out.append(f"{w['package']}: ties to {t}, which is not a package of the image")

    # The local version suffixes show which ROCm a wheel was built for; a mismatch means the image
    # mixes two releases.

    ver = {w["package"]: str(w["version"]) for w in wheels}
    sdk = ver.get("rocm") or ver.get("rocm-sdk-core")
    if sdk and not sdk.startswith(rocm + "."):
        out.append(f"the ROCm SDK is {sdk}, not release {rocm}")
    if ver.get("torch") and f"+rocm{rocm}." not in ver["torch"]:
        out.append(f"torch {ver['torch']} is not built for ROCm {rocm}")
    if ver.get("vllm") and "+rocm" in ver["vllm"] and not ver["vllm"].split("+rocm")[1].startswith(rocm.replace(".", "")):
        out.append(f"vllm {ver['vllm']} is not built for ROCm {rocm}")
    return out


def layout(path):
    """compat/rocm.yaml lists each release as its own file, rocm-<rocm>.yaml, and every release file is listed.

    Input parameters:
        path - path of compat/rocm.yaml

    Output parameters:
        problems - one sentence per problem, empty when the files agree
    """
    if not os.path.exists(path):
        return []

    # Check from the index to the files: each release must point to the conventional file name, and
    # that file must exist.

    out, refs = [], set()
    for rocm, ref in ((_yaml(path).get("releases") or {})).items():
        if ref != release_file(rocm):
            out.append(f"compat/rocm.yaml: release {rocm} is its own file: \"{rocm}\": {release_file(rocm)}")
            continue
        if not os.path.exists(os.path.join(os.path.dirname(path), ref)):
            out.append(f"compat/rocm.yaml: release {rocm}: {ref} does not exist")
        refs.add(ref)

    # Check from the files to the index, so that a release file nobody lists is not silently ignored.

    for f in sorted(os.listdir(os.path.dirname(path))):
        if re.fullmatch(r"rocm-.+\.yaml", f) and f not in refs:
            out.append(f"compat/{f}: no release in compat/rocm.yaml lists it")
    return out


def check(matrix, root=MAD, framework=None):
    """Overview: finds where the matrix, the Dockerfiles and the model cards disagree, without network
    or GPU access.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        root - MAD checkout to check
        framework - the one framework to check, None for every one in DOCKERFILES

    Output parameters:
        problems - one sentence per disagreement, empty when everything agrees
    """

    # All problems are collected instead of stopping at the first, so one run shows everything to fix.

    problems = layout(os.path.join(root, "compat", "rocm.yaml"))
    comps = matrix.get("components") or {}
    dockerfiles = {fw: path for fw, path in DOCKERFILES.items() if framework in (None, fw)}
    df_args = {fw: dockerfile_args(os.path.join(root, path)) for fw, path in dockerfiles.items()}
    per_gpu_base = {fw: all(f"BASE_DOCKER_{g.upper()}" in a for g in GPUS) for fw, a in df_args.items()}

    # The check of one framework leaves the images and verified entries of the others to theirs.

    if framework:
        releases = {rocm: dict(rel or {}, frameworks={fw: d for fw, d in ((rel or {}).get("frameworks") or {}).items() if fw == framework})
                    for rocm, rel in (matrix.get("releases") or {}).items()}
        matrix = dict(matrix, releases=releases, verified=[v for v in matrix.get("verified") or [] if v.get("framework") == framework])

    def builds_ok(where, fw, mapping):
        """Overview: checks that each named build exists and is of a kind the Dockerfile step can
        install.

        Input parameters:
            where - location to show in the problem text
            fw - framework
            mapping - build key of each component, None for one left out

        Output parameters:
            none - problems are added to the list of check
        """

        # A missing step, an unknown key and an unsupported kind have different fixes, so each has its
        # own message.

        for comp, key in (mapping or {}).items():
            if comp not in COMPONENTS[fw]:
                problems.append(f"{where}: {comp}: the {fw} Dockerfile has no step for it")
            elif key is not None and key not in (comps.get(comp) or {}):
                problems.append(f"{where}: {comp} {key} is not a build in compat/rocm.yaml components")
            elif key is not None and kind(comps[comp][key]) not in COMPONENTS[fw][comp][1]:
                problems.append(f"{where}: {comp} {key} is a {kind(comps[comp][key])} build; the {fw} "
                                f"Dockerfile's step installs {' or '.join(COMPONENTS[fw][comp][1])}")

    def pinned(where, fw, base):
        """Overview: checks that a base is pinned by digest and fits the build arguments of the
        Dockerfile.

        Input parameters:
            where - location to show in the problem text
            fw - framework
            base - one base, a dict of one per GPU, or None

        Output parameters:
            none - problems are added to the list of check
        """

        # A tag can move to another image, so only a digest keeps a recorded stack reproducible.

        if isinstance(base, dict) and not per_gpu_base[fw]:
            problems.append(f"{where}: a base per GPU, but the {fw} Dockerfile takes one BASE_DOCKER")
        for b in (base.values() if isinstance(base, dict) else [base]):
            if b and "@sha256:" not in str(b):
                problems.append(f"{where}: base {b} is not pinned by digest (@sha256:...)")

    def wheels_ok(where, fw, layer):
        """Overview: checks that the recorded wheels of a layer map to steps that install wheels.

        Input parameters:
            where - location to show in the problem text
            fw - framework
            layer - release or image entry

        Output parameters:
            none - problems are added to the list of check
        """

        # A malformed entry is reported like any other problem, so it does not hide the rest of the
        # report. Wheels that are only a record need no step (image_ties checks their entries).

        if BUILDS_ONLY_ON_OWN_BASE[fw]:
            return
        try:
            for comp, (label, entry) in wheel_builds(layer or {}, fw).items():
                if comp not in COMPONENTS[fw]:
                    problems.append(f"{where}: wheel {comp}: the {fw} Dockerfile has no step for it")
                elif "files" not in COMPONENTS[fw][comp][1]:
                    problems.append(f"{where}: wheel {comp}: the {fw} Dockerfile's step installs no wheels")
        except RocmError as e:
            problems.append(f"{where}: {e}")

    def layer_ok(where, fw, layer):
        """Overview: runs every check that applies to one layer, including its per-GPU blocks.

        Input parameters:
            where - location to show in the problem text
            fw - framework
            layer - release or image entry

        Output parameters:
            none - problems are added to the list of check
        """

        # A per-GPU block can replace builds and the base, so it is held to the same rules as the
        # layer that contains it.

        builds_ok(where, fw, (layer or {}).get("components"))
        wheels_ok(where, fw, layer)
        pinned(where, fw, (layer or {}).get("base"))
        for gfx, per in (layer or {}).items():
            if gfx.startswith("gfx"):
                builds_ok(f"{where} {gfx}", fw, (per or {}).get("components"))
                pinned(f"{where} {gfx}", fw, (per or {}).get("base"))

    # MAD carries no patch files, so a build that needs patches could never be reproduced from this
    # repository.

    for comp, builds in comps.items():
        for key, entry in builds.items():
            if (entry.get("source") or {}).get("patches"):
                problems.append(f"{comp} {key}: has patches; MAD holds no patch files (build from the commit)")

    # An image name or base must identify a single release, because release_for returns the first
    # match.

    images = {fw: set() for fw in DOCKERFILES}
    where_name, where_base = {}, {}
    for rocm, rel in (matrix.get("releases") or {}).items():
        for fw, d in (rel.get("frameworks") or {}).items():
            for n, layer in (d.get("images") or {}).items():
                for key, seen, label in ((n, where_name, "image"), *(((b, where_base, "base") for b in _names((layer or {}).get("base"))))):
                    if (fw, key) in seen and seen[(fw, key)] != rocm:
                        problems.append(f"{fw} {label} {key} is in releases {seen[(fw, key)]} and {rocm}: one release each")
                    seen[(fw, key)] = rocm

    # Validate each release on its own: it needs a usable base, and every image in it must be
    # installable and consistent.

    for rocm, rel in (matrix.get("releases") or {}).items():
        for fw, d in (rel.get("frameworks") or {}).items():
            if fw not in DOCKERFILES:
                problems.append(f"release {rocm}: unknown framework {fw}")
                continue
            own = {n: (l or {}).get("base") for n, l in (d.get("images") or {}).items() if (l or {}).get("base")}
            if not d.get("base") and not own:
                problems.append(f"release {rocm} {fw}: no base (its own, or its images')")

            # Within a release, a base shared by two images could not select either of them when only
            # BASE_DOCKER is given.

            seen = {}
            for n, b in own.items():
                for name in _names(b):
                    if name in seen:
                        problems.append(f"release {rocm} {fw}: images {seen[name]} and {n} share the base {name}")
                    seen[name] = n

            # The release defaults and each image go through the same checks, since both become layers
            # of a build.

            layer_ok(f"release {rocm} {fw}", fw, d)
            for name, layer in (d.get("images") or {}).items():
                images[fw].add(name)
                layer_ok(f"release {rocm} {fw} image {name}", fw, layer)
                problems.extend(f"release {rocm} {fw} image {name}: {p}" for p in image_ties(str(rocm), layer or {}, fw))
                try:
                    named_image(d, name, rocm, fw)
                except RocmError as e:
                    problems.append(str(e))
    # The Dockerfiles' default bases are their release's (the build uses them when no card or user
    # passes one), and each declares a build argument per component.
    for fw, path in dockerfiles.items():
        args = df_args[fw]
        rocm = args.get("ROCM") or release_for(matrix, fw, base=dockerfile_base(args, GPUS[0]))
        if not rocm:
            problems.append(f"{path}: no release in compat/rocm.yaml has its default base {dockerfile_base(args, GPUS[0])}")
            continue
        try:
            rel = defaults(matrix, fw, rocm)
        except RocmError as e:
            problems.append(f"{path}: {e}")
            continue
        # The default base: the release's own, else one of its images' (the default stack).
        bases = [rel["base"]] if rel.get("base") else [(l or {}).get("base") for l in (rel.get("images") or {}).values()]
        for gfx in GPUS:
            got = dockerfile_base(args, gfx)
            wants = set()
            for b in bases:
                try:
                    wants.add(base_for(b, gfx))
                except RocmError:
                    continue
            if wants and got not in wants:
                problems.append(f"{path}: default base for {gfx} is {got}; compat/rocm.yaml release {rocm} has "
                                + ("its base " if rel.get("base") else "no image with that base: ") + ", ".join(sorted(wants)))
        for comp, (prefix, _) in COMPONENTS[fw].items():
            if prefix not in args:
                problems.append(f"{path}: no build argument {prefix} (for {comp})")

    # A verified entry is a claim about a recorded image, so it must point to one that exists and be
    # the only claim about it.

    seen_entries = set()
    for v in matrix.get("verified") or []:
        fw = v.get("framework")
        if fw not in DOCKERFILES:
            problems.append(f"verified {v}: unknown framework")
            continue
        if v.get("image"):
            try:
                rel = defaults(matrix, fw, v.get("rocm"))
                named_image(rel, v["image"], v.get("rocm"), fw)
            except RocmError as e:
                problems.append(f"verified {v}: {e}")
                continue
            # One entry per image: which image, and the evidence. What it supports (its Python, GPUs, the
            # bases of its release) and what it holds (its stack) are the image's, stated once there.
            if set(v) != VERIFIED_KEYS:
                problems.append(f"verified {v['image']}: an entry has exactly {', '.join(sorted(VERIFIED_KEYS))} "
                                f"(not {', '.join(sorted(set(v) ^ VERIFIED_KEYS))}): what an image supports and holds "
                                "is stated in the image")
            key = (str(v.get("rocm")), fw, v["image"])
            if key in seen_entries:
                problems.append(f"verified {v['image']}: two entries; one, with every run in its evidence")
            seen_entries.add(key)

    # Resolve every card the way its build would, for each GPU it does not skip, so that a card with
    # no valid stack fails here and not in a long build.

    for path, card in cards(root):
        fw = os.path.basename(card.get("dockerfile") or "")
        if fw not in dockerfiles:
            continue
        where = f"{path}: {card.get('name')}"
        args = card.get("docker_build_arg") or {}
        if card.get("dockercontext") != ".":
            problems.append(f"{where}: needs \"dockercontext\": \".\" (the build reads compat/rocm.yaml)")
        rocm = (args.get("ROCM") or df_args[fw].get("ROCM")
                or release_for(matrix, fw, base=args.get("BASE_DOCKER") or dockerfile_base(df_args[fw], GPUS[0]),
                               image=args.get("IMAGE"))
                or latest_release(matrix, fw))
        skips = card.get("skip_gpu_arch") or []
        skips = {s.strip() for s in (skips.split(",") if isinstance(skips, str) else skips)}
        for gfx in GPUS:
            if gfx in skips:
                continue
            given = (args.get(f"BASE_DOCKER_{gfx.upper()}") or args.get("BASE_DOCKER")
                     or dockerfile_base(df_args[fw], gfx))
            try:
                sel = select(matrix, fw, rocm, gfx, base=given, image=args.get("IMAGE"), base_has_framework=True)
            except RocmError as e:
                problems.append(f"{where} ({gfx}): {e}")
                continue
            if sel["overridden"] and not any(" as it ships " in n for n in sel["overridden"]):
                problems.append(f"{where} ({gfx}): builds another stack than its image: " + "; ".join(sel["overridden"]))
    return problems


# ------------------------------------------------------------------------- a new release, its contents
# What a verified entry records, by the distribution that holds it.
VERIFIED_KEYS = {"rocm", "framework", "image", "evidence"}
CONTENTS = {"rocm-sdk": ("rocm",), "torch": ("torch",), "torchvision": ("torchvision",), "torchaudio": ("torchaudio",),
            "triton": ("triton",), "flash-attn": ("flash-attn", "flash_attn"),
            "amd-aiter": ("amd-aiter", "amd_aiter"), "flydsl": ("flydsl",),
            "amdsmi": ("amdsmi",), "tilelang": ("tilelang",), "torch-c-dlpack-ext": ("torch-c-dlpack-ext", "torch_c_dlpack_ext"),
            "mooncake": ("mooncake-transfer-engine-rocm",), "vllm": ("vllm",)}


def _norm(name):
    """Overview: normalizes a distribution name, so that spellings with dashes, dots or underscores
    compare equal.

    Input parameters:
        name - distribution name

    Output parameters:
        name - normalized name
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def _block_end(lines, i):
    """The index after the block that starts at line i (its deeper-indented lines).

    Input parameters:
        lines - lines of a yaml file
        i - index of the line that opens the block

    Output parameters:
        end - index just after the last line of the block
    """

    # The files are edited as text to keep their comments and layout. Trailing blank and comment lines
    # are left out, as they belong to what follows.

    ind = len(lines[i]) - len(lines[i].lstrip())
    j = i + 1
    while j < len(lines) and (not lines[j].strip() or lines[j].lstrip().startswith("#")
                              or len(lines[j]) - len(lines[j].lstrip()) > ind):
        j += 1
    while j - 1 > i and (not lines[j - 1].strip() or lines[j - 1].lstrip().startswith("#")):
        j -= 1
    return j


def _find(lines, path):
    """The line of a key path (["releases", '"10.0"', ...]), each key under the one before.

    Input parameters:
        lines - lines of a yaml file
        path - keys from the outermost to the one wanted

    Output parameters:
        index - index of the line of the last key; StopIteration when a key is missing
    """

    # Each key is searched only inside the block of its parent, so a repeated name such as images
    # resolves to the right section.

    i, ind = -1, -1
    for n, key in enumerate(path):
        end = _block_end(lines, i) if n else len(lines)
        i = next(k for k in range(i + 1, end) if lines[k].strip() == f"{key}:"
                 and (len(lines[k]) - len(lines[k].lstrip()) > ind if n else not lines[k][0].isspace()))
        ind = len(lines[i]) - len(lines[i].lstrip())
    return i


def _ensure_release(path, rocm, framework):
    """The file of release `rocm` (compat/rocm-<rocm>.yaml), with an (empty) `images:` for `framework`:
    a new release gets its file and its line in compat/rocm.yaml, and a release without the framework
    gets the framework's block.

    Input parameters:
        path - path of compat/rocm.yaml
        rocm - ROCm release
        framework - framework that needs an images section

    Output parameters:
        rel - path of the release file
    """

    # An existing release that has the framework is used as it is. A block without `images` is left to a
    # person, because its other defaults cannot be guessed.

    rel = os.path.join(os.path.dirname(path), release_file(rocm))
    release_exists = os.path.exists(rel)
    if release_exists and framework in (_yaml(rel).get("frameworks") or {}):
        with open(rel) as f:
            lines = f.read().splitlines()
        try:
            _find(lines, ["frameworks", framework, "images"])
            return rel
        except StopIteration:
            raise RocmError(f"release {rocm} exists without {framework} images: add them by hand") from None

    # The components of the framework's latest release, when it has any, are carried over.

    matrix = load_matrix(path)
    recorded = any(framework in ((release or {}).get("frameworks") or {}) for release in (matrix.get("releases") or {}).values())
    components = defaults(matrix, framework, latest_release(matrix, framework)).get("components") if recorded else None
    components_text = ", ".join(f"{component}: {build_key or 'null'}" for component, build_key in (components or {}).items())
    framework_text = f"  {framework}:\n" + (f"    components: {{{components_text}}}\n" if components else "") + "    images:\n"
    if release_exists:
        with open(rel) as f:
            lines = f.read().splitlines()
        at = _block_end(lines, _find(lines, ["frameworks"]))
        lines[at:at] = framework_text.splitlines()
        with open(rel, "w") as f:
            f.write("\n".join(lines) + "\n")
        return rel

    # A new release needs both its own file and a line in the index; layout reports either one without
    # the other.

    with open(rel, "w") as f:
        f.write(f"# ROCm {rocm}: the plain OS bases its stacks are supported on, and the images of each framework\n"
                "# built on it. Referenced from compat/rocm.yaml, which describes the format.\n\n"
                "bases: []                          # the plain OS bases its stacks are supported on\n"
                "frameworks:\n" + framework_text)
    with open(path) as f:
        lines = f.read().splitlines()
    i = _find(lines, ["releases"])
    at = _block_end(lines, i)
    lines[at:at] = [f'  "{rocm}": {release_file(rocm)}']
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return rel


def add_image(path, rocm, name, base, python, wheels, framework="vllm", gpus=None):
    """A new named image of `framework` under release `rocm` (its file, added when new): its base (by
    digest), its Python, its GPUs when it builds only on its own base, and its wheels ({package, version,
    ties, url} each). path: compat/rocm.yaml.

    Input parameters:
        path - path of compat/rocm.yaml
        rocm - release the image is built on
        name - name of the new image
        base - base image, pinned by digest
        python - Python of the image (X.Y)
        wheels - list of {package, version, ties, url}, may be empty when it builds only on its own base
        framework - framework of the image
        gpus - list of GPU names the image is built for, None when its wheels say them

    Output parameters:
        rel - path of the release file that now records the image
    """

    # Everything is validated before a file is touched, so a refused image leaves compat/ unchanged.

    import yaml
    matrix = load_matrix(path)
    for r, rel in (matrix.get("releases") or {}).items():
        if name in ((((rel or {}).get("frameworks") or {}).get(framework) or {}).get("images") or {}):
            raise RocmError(f"release {r} already has {framework} image {name}")
    problems = image_ties(str(rocm), {"python": python, "wheels": list(wheels), "gpus": gpus}, framework)
    if problems:
        raise RocmError(f"{name}: " + "; ".join(problems))

    # Insert the image after the existing ones, and parse the result before saving so that a bad edit
    # never reaches the file.

    rel = _ensure_release(path, rocm, framework)
    with open(rel) as f:
        out = f.read().splitlines()
    i = _find(out, ["frameworks", framework, "images"])
    at = _block_end(out, i)
    pad = " " * (len(out[i]) - len(out[i].lstrip()) + 2)
    built_for = ([f"{pad}  gpus: [{', '.join(gpus)}]"] if gpus else []) + ([f"{pad}  wheels:"] if wheels or not gpus else [])
    out[at:at] = [f"{pad}{name}:", f"{pad}  base: {base}", f'{pad}  python: "{python}"'] + built_for + \
        [f"{pad}    - {wheel_line(w)}" for w in wheels]
    text = "\n".join(out) + "\n"
    yaml.safe_load(text)
    with open(rel, "w") as f:
        f.write(text)
    return rel


def wheel_line(w):
    """One wheel's entry, on one line: {package, version, ties, url}.

    Input parameters:
        w - wheel entry

    Output parameters:
        text - the entry in yaml flow style
    """
    return (f"{{package: {w['package']}, version: {json_str(str(w['version']))}, "
            f"ties: [{', '.join(w.get('ties') or [])}], url: {w['url']}}}")


# ------------------------------------------------------------------------------ the links (network)
# What a wheel's METADATA pins, checked against what compat/rocm.yaml records: the wheel that pins, and
# for each component, the package it pins it as.
# The wheels whose pins tie the stack together: vLLM's (torch, torchvision, torchaudio, Triton,
# FlashAttention, AITER, amdsmi), torch's (the ROCm SDK, Triton), AITER's (FlyDSL).
PINNERS = ("vllm", "torch", "amd-aiter")


def _head(url):
    """(HTTP status, the url it ends at) of a file, following redirects.

    Input parameters:
        url - url to test

    Output parameters:
        status - HTTP status, or a text that says why it is unreachable
        url - final url after redirects
    """

    # Failures are returned and not raised, so one bad link does not end the check of the others. A
    # commit is looked up on the page its repository has for it.

    import urllib.error
    import urllib.request
    if url.startswith("git+"):
        repository, commit = url[len("git+"):].rsplit("@", 1)
        return _head(f"{repository.removesuffix('.git')}/commit/{commit}")[0], url
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            return r.status, r.geturl()
    except urllib.error.HTTPError as e:
        return e.code, url
    except OSError as e:
        return f"unreachable ({e.__class__.__name__})", url


def _remote_metadata(url):
    """A wheel's METADATA, read from the zip's directory and that one file (HTTP ranges).

    Input parameters:
        url - url of a wheel

    Output parameters:
        metadata - text of its METADATA file
    """
    import io
    import urllib.request
    import zipfile

    class Remote(io.RawIOBase):
        def __init__(self, u):
            """Overview: opens a remote file and learns its size, which zipfile needs to find the
            directory at the end.

            Input parameters:
                u - url of the file

            Output parameters:
                none - the state is kept on the object
            """
            self.u, self.pos = u, 0
            self.size = int(urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=60)
                            .headers["Content-Length"])

        def readable(self):
            """Overview: tells io.BufferedReader that the stream can be read.

            Input parameters:
                none

            Output parameters:
                readable - always True
            """
            return True

        def seekable(self):
            """Overview: tells zipfile that it can jump to the directory at the end of the file.

            Input parameters:
                none

            Output parameters:
                seekable - always True
            """
            return True

        def tell(self):
            """Overview: reports the current position, which zipfile uses to compute offsets.

            Input parameters:
                none

            Output parameters:
                pos - offset from the start of the file
            """
            return self.pos

        def seek(self, off, whence=0):
            """Overview: moves the position without any network access; only a read fetches data.

            Input parameters:
                off - offset to move by
                whence - 0 from the start, 1 from the position, 2 from the end

            Output parameters:
                pos - new offset from the start of the file
            """
            self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
            return self.pos

        def readinto(self, b):
            """Overview: fetches only the requested bytes, so a wheel of several gigabytes is not
            downloaded for its metadata.

            Input parameters:
                b - buffer to fill

            Output parameters:
                count - number of bytes read, 0 at the end of the file
            """

            # The range is cut at the end of the file, because a server rejects a range that starts
            # beyond it.

            if self.pos >= self.size:
                return 0
            end = min(self.pos + len(b), self.size) - 1
            d = urllib.request.urlopen(urllib.request.Request(self.u, headers={"Range": f"bytes={self.pos}-{end}"}),
                                       timeout=60).read()
            b[:len(d)] = d
            self.pos += len(d)
            return len(d)

    # The buffer groups the many small reads of zipfile into fewer HTTP requests.

    z = zipfile.ZipFile(io.BufferedReader(Remote(url), buffer_size=1 << 16))
    return z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))).decode()


def metadata_pins(metadata):
    """{package: version} a wheel requires exactly (extras of the requirement allowed; extras of the
    wheel, `; extra == ...`, left out).

    Input parameters:
        metadata - text of a METADATA file

    Output parameters:
        pins - exact version of each required package, by normalized name
    """

    # Only exact pins tie one wheel to the build of another. Ranges and optional extras do not
    # constrain the stack.

    out = {}
    for line in metadata.splitlines():
        m = re.match(r"Requires-Dist:\s*([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?\s*==\s*([^\s;,]+)\s*(;.*)?$", line)
        if m and "extra ==" not in (m.group(3) or ""):
            out[_norm(m.group(1))] = m.group(2)
    return out


def links(matrix, framework="vllm", image=None):
    """[(image, package, what, status, url)] for every wheel of every image: whether its url is there, and
    for the wheels that pin others (PINNERS), each package of the image they pin exactly, against its
    recorded version, and among the recorded ties. A row whose status is not ok says exactly which
    image, package and url.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework whose images are checked
        image - one image to check, None for all

    Output parameters:
        rows - sorted (image, package, what, status, url) rows
    """

    # Collect every url to test, and compare the pins inside the wheels with the recorded versions
    # along the way.

    from concurrent.futures import ThreadPoolExecutor
    rows, heads = [], []
    for rocm, rel in (matrix.get("releases") or {}).items():
        for name, layer in ((((rel or {}).get("frameworks") or {}).get(framework) or {}).get("images") or {}).items():
            if image and name != image:
                continue
            wheels = (layer or {}).get("wheels") or []
            version = {w["package"]: str(w["version"]) for w in wheels}
            heads += [(name, w["package"], str(w["version"]), w["url"]) for w in wheels]

            # A pin shows what a wheel was really built against, so it can expose a wrong version or a
            # missing tie that the offline check cannot see.

            for w in wheels:
                if w["package"] not in PINNERS or w["url"].startswith("git+"):
                    continue
                try:
                    pins = metadata_pins(_remote_metadata(w["url"]))
                except Exception as e:  # noqa: BLE001  (a file that cannot be read is reported, not raised)
                    rows.append((name, w["package"], "its pins", f"unreadable ({e.__class__.__name__})", w["url"]))
                    continue
                ties = set(w.get("ties") or [])
                for package, got in sorted(pins.items()):
                    if package not in version:
                        continue
                    own = STEPS[framework][step_of(framework, package)][0]
                    status = ("ok" if got == version[package] else f"MISMATCH: the image has {version[package]}")
                    if status == "ok" and own not in ties:
                        status = f"NOT A TIE: {w['package']} pins {package}, but its ties leave out {own}"
                    rows.append((name, package, f"{w['package']} pins {package}=={got}", status, w["url"]))

    # The url tests are independent and spend their time waiting on the network, so they run in
    # parallel. A moved file still counts as ok.

    with ThreadPoolExecutor(16) as pool:
        for (name, package, version, url), (code, final) in zip(heads, pool.map(lambda h: _head(h[3]), heads)):
            status = "ok" if code == 200 else f"BROKEN ({code})"
            if code == 200 and final != url:
                status = f"ok (moved: {final})"
            rows.append((name, package, version, status, url))
    return sorted(rows, key=lambda r: (r[0], r[1], r[2], r[4]))


# ------------------------------------------------------------------- inspect (a developer tool)
def elf_needed(path):
    """The libraries an ELF shared object loads (its DT_NEEDED entries), read from its dynamic section;
    [] for a file that is not a 64-bit little-endian ELF.

    Input parameters:
        path - file to read

    Output parameters:
        libraries - library names, empty when the file is not a supported ELF
    """

    # The ELF is parsed directly, so the image needs no extra tools such as readelf.

    import struct
    with open(path, "rb") as f:
        head = f.read(64)
        if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
            return []
        shoff, = struct.unpack_from("<Q", head, 0x28)
        shentsize, shnum = struct.unpack_from("<HH", head, 0x3A)
        f.seek(shoff)
        table = f.read(shentsize * shnum)
        sections = [struct.unpack_from("<IIQQQQIIQQ", table, i * shentsize) for i in range(shnum)]
        dynamic = next((s for s in sections if s[1] == 6), None)            # SHT_DYNAMIC
        if dynamic is None:
            return []
        strtab = sections[dynamic[6]]                                       # its sh_link: the string table
        f.seek(dynamic[4])
        dyn = f.read(dynamic[5])
        f.seek(strtab[4])
        strs = f.read(strtab[5])

    # Turn the needed-library entries into names, which inspect matches against the libraries that
    # packages ship.

    out = []
    for i in range(0, len(dyn) - 15, 16):
        tag, val = struct.unpack_from("<qQ", dyn, i)
        if tag == 0:                                                        # DT_NULL
            break
        if tag == 1:                                                        # DT_NEEDED
            out.append(strs[val:strs.index(b"\0", val)].decode())
    return out


LIBRARY_NAME = re.compile(rb"lib[A-Za-z0-9_+-]+\.so(?:\.[0-9]+)*")


def inspect(matrix, framework, image):
    """(In an image.) What ties the image's packages together, read from what is installed, and the
    packages tied to them that the image does not record. A package is tied to another when it loads one
    of its libraries (its compiled libraries' DT_NEEDED), names one to load while running (a library file
    name in its code: how one is loaded on demand), or pins it exactly (its metadata). Ties are by
    component (the ROCm SDK's parts are `rocm`, a torch device wheel `torch`). Returns ({package: entry},
    [(package, version, ties)]): each recorded wheel's entry with its installed version and its ties, and
    the installed packages tied to the image's own (the ROCm SDK's, torch's) that it does not record.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework of the image
        image - recorded image this environment is compared with

    Output parameters:
        entries - recorded wheels with their installed versions and ties
        extra - (package, version, ties) of tied packages that are not recorded
    """

    # Pair what compat/ records for the image with what is installed here; the rest of the function
    # compares the two.

    import json
    from importlib import metadata
    rocm = release_for(matrix, framework, image=image)
    if not rocm:
        raise RocmError(f"no release in compat/rocm.yaml has {framework} image {image}")
    layers = [l for _, l in named_image(defaults(matrix, framework, rocm), image, rocm, framework)]
    recorded = {w["package"]: w for l in layers for w in l.get("wheels") or []}
    dists = {_norm(d.metadata["Name"]): d for d in metadata.distributions()}
    files = {n: [os.path.realpath(d.locate_file(f)) for f in d.files or []] for n, d in dists.items()}

    # A package built in place lists only its metadata: its libraries are in the source tree that its
    # direct_url.json names (pip install -e), or that holds its metadata (setup.py develop, or the .egg of
    # setup.py install).

    for n, d in dists.items():
        origin = json.loads(d.read_text("direct_url.json") or "{}")
        location = os.path.realpath(d.locate_file(""))
        editable = (origin.get("dir_info") or {}).get("editable")
        built_in_place = "-packages" not in location or location.endswith(".egg")
        source_tree = origin["url"][len("file://"):] if editable else location if built_in_place else None
        for directory, _, names in os.walk(source_tree) if source_tree else ():
            files[n] += [os.path.join(directory, name) for name in names if ".so" in name or name.endswith(".py")]

    def component(package):
        """Overview: maps a package to the main package of its step, so that ties are expressed per
        component.

        Input parameters:
            package - distribution name

        Output parameters:
            name - main package of the step, or the package itself when no step installs it
        """
        step = step_of(framework, package)
        return STEPS[framework][step][0] if step else package

    # The libraries the packages ship, by file name, and the component each belongs to; not those the
    # system has too, nor those packages of more than one component ship: a private copy (the ROCm SDK's
    # of zlib or OpenSSL, FlyDSL's of MLIR's runtime) is no tie to whoever else ships it.
    system = set()
    for d in ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu"):
        if os.path.isdir(d):
            system |= {f for f in os.listdir(d) if ".so" in f}
    shipped = collections.defaultdict(set)                                  # library file name -> components
    first = {}                                                              # ... and a package shipping it
    for n, fs in files.items():
        for p in fs:
            b = os.path.basename(p)
            if ".so" in b and b not in system:
                shipped[b].add(component(n))
                first.setdefault(b, n)
    ships = {b: first[b] for b, cs in shipped.items() if len(cs) == 1}

    def tied(n):
        """Overview: finds the components a package depends on at the binary level or by an exact pin.

        Input parameters:
            n - normalized name of an installed package

        Output parameters:
            components - set of component names, without its own
        """

        # Libraries can be linked, or loaded by name while running, so both the ELF entries and the
        # file contents are searched.

        found = set()
        for p in files[n]:
            b = os.path.basename(p)
            if not os.path.isfile(p) or not (".so" in b or b.endswith(".py")):
                continue
            if ".so" in b:
                found |= {ships[x] for x in elf_needed(p) if x in ships}
            with open(p, "rb") as f:
                found |= {ships[x] for x in {m.decode() for m in LIBRARY_NAME.findall(f.read())} if x in ships}

        # An exact pin is a tie even when no library is shared.

        for line in dists[n].metadata.get_all("Requires-Dist") or []:
            m = re.match(r"([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?\s*==\s*([^\s;,]+)\s*(;.*)?$", line)
            if m and "extra ==" not in (m.group(3) or ""):
                found.add(_norm(m.group(1)))
        return {component(x) for x in found} - {component(n)}

    # Refresh the recorded entries from the installed packages. Ties are limited to components of the
    # image, the only ones an entry may name.

    own = {component(p) for p in recorded}
    entries = {}
    for p, w in recorded.items():
        from_commit = w["url"].startswith("git+")
        spellings = [p] + ([_norm(d) for d in CONTENTS.get(step_of(framework, p), ())] if from_commit else [])
        installed = next((d for d in spellings if d in dists), None)
        if not installed and not from_commit:
            raise RocmError(f"{p}: recorded for {image}, but not installed here")

        # A source build that installs no distribution (Mooncake's make install) keeps its commit.

        entries[p] = dict(w, version=dists[installed].version, ties=sorted(tied(installed) & own - {component(p)})) if installed else w

    # A package tied to ROCm or torch can break when they change, so any that is not recorded is
    # reported.

    extra = []
    for n in sorted(set(dists) - set(recorded)):
        t = tied(n)
        if t & {STEPS[framework]["rocm-sdk"][0], "torch"}:
            extra.append((n, dists[n].version, sorted(t & own)))
    return entries, extra


def verify(out):
    """At the end of the build: whether the image holds what its verified entry records. The verdict
    replaces the status line of out/rocm.env (the image keeps it) and is printed.

    Input parameters:
        out - directory that resolve wrote to

    Output parameters:
        line - the final status line
    """

    # Compare the finished image with its stack, because a later install step may have replaced a
    # component after resolve ran.

    import json
    with open(os.path.join(out, "verified.json")) as f:
        v = json.load(f)
    entry = v.get("entry")
    if not entry:
        line = v["status"]
    else:
        held = contents()
        diff = [f"{k} {held.get(k, 'missing')} (its stack: {want})" for k, want in (v.get("expect") or {}).items()
                if str(held.get(k)) != str(want)]
        line = (f"VERIFIED: {entry.get('evidence')}" if not diff else
                "NOT VERIFIED: the image differs from the verified one: " + "; ".join(diff))

    # The image keeps rocm.env, so the final verdict must replace the provisional one written by
    # resolve.

    env = os.path.join(out, "rocm.env")
    with open(env) as f:
        lines = f.read().splitlines()
    lines = [f"# {line}" if l.startswith(("# VERIFIED", "# NOT VERIFIED")) else l for l in lines]
    with open(env, "w") as f:
        f.write("\n".join(lines) + "\n")
    return line


def contents():
    """{component: version} of what this Python environment holds.

    Input parameters:
        none

    Output parameters:
        versions - version of each installed component, and of Python
    """

    # Some distributions are published under two spellings, so the first one found is used. A
    # component that is not installed is left out.

    from importlib import metadata
    out = {}
    for comp, dists in CONTENTS.items():
        for d in dists:
            try:
                out[comp] = metadata.version(d)
                break
            except metadata.PackageNotFoundError:
                continue
    out["python"] = "%d.%d" % sys.version_info[:2]
    return out


def verified_entry(rocm, framework, image, evidence):
    """A `verified` entry: the image and the evidence (what it supports and holds is the image's).

    Input parameters:
        rocm - ROCm release
        framework - framework of the image
        image - named image
        evidence - text that says which run verified it

    Output parameters:
        text - yaml text to paste under verified in compat/rocm.yaml
    """
    return f'  - {{rocm: "{rocm}", framework: {framework}, image: {image},\n     evidence: "{evidence}"}}\n'


def stack_check(matrix, framework, image, base=None, held=None, gfx=""):
    """(rocm, [difference]) between what this Python environment holds and the image's stack, built on
    base (none: its own release image), which must be its own or one its release lists.

    Input parameters:
        matrix - compat/rocm.yaml as load_matrix returns it
        framework - framework of the image
        image - named image
        base - base the environment was built on, None for the one of the image
        held - installed versions, None to read them from this environment
        gfx - GPU, needed only when the base differs per GPU

    Output parameters:
        rocm - release that records the image
        diff - one sentence per difference, empty when the stack matches
    """

    # Matching versions are not enough: the system libraries come from the base, so the base must also
    # be one the release supports: only its own, for an image that has no wheels to install on another.

    rocm = release_for(matrix, framework, image=image)
    if not rocm:
        raise RocmError(f"no release in compat/rocm.yaml has {framework} image {image}")
    held = contents() if held is None else held
    diff = [f"{k} {held.get(k, 'missing')} (its stack: {want})"
            for k, want in stack(matrix, framework, rocm, image).items() if str(held.get(k)) != str(want)]
    bases = (((matrix.get("releases") or {}).get(rocm) or {}).get("bases") or []) if not BUILDS_ONLY_ON_OWN_BASE[framework] else []
    if base and _name(base) not in _names(own_base(matrix, framework, rocm, image, gfx)) | {_name(b) for b in bases}:
        diff.append(f"built on {base}, which release {rocm} does not list (bases: {', '.join(bases) or 'none'})")
    return rocm, diff


def json_str(v):
    """Overview: quotes a version that yaml would otherwise read as a number, such as 2.10.

    Input parameters:
        v - version text

    Output parameters:
        text - the version, quoted when it looks like a number
    """
    return f'"{v}"' if re.fullmatch(r"[0-9]+(\.[0-9]+)?", v) else v


# -------------------------------------------------------------------------------------------- main
def main(argv=None, framework=None):
    """Overview: runs one command of rocm.py and prints its result.

    Input parameters:
        argv - command-line arguments, None for those of the process
        framework - framework of a command that names none (rocm_sglang.py passes sglang), None for vllm

    Output parameters:
        status - 0 on success, 1 when a problem was found
    """

    # Each command has its own parser. --matrix is available wherever compat/ is read, so a command
    # can run against another copy.

    default_framework = framework or "vllm"
    installs_wheels = not BUILDS_ONLY_ON_OWN_BASE[default_framework]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("resolve")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--framework", required=not framework, default=framework, choices=sorted(COMPONENTS))
    s.add_argument("--rocm", default="", help="the ROCm release (default: the one recording IMAGE or the base)")
    s.add_argument("--gfx", default="")
    s.add_argument("--image", default="", help="a named image of the release (compat/rocm.yaml)")
    s.add_argument("--base", default="")
    s.add_argument("--set", action="append", default=[], metavar="PREFIX=VALUE")
    s.add_argument("--out", required=True)
    s = sub.add_parser("check")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--framework", default=default_framework, choices=sorted(COMPONENTS))
    s = sub.add_parser("add-image")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--framework", default=default_framework, choices=sorted(COMPONENTS))
    for k in ("rocm", "name", "base", "python"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--wheels", required=installs_wheels, help="a yaml list of its wheels: {package, version, ties, url} each")
    s.add_argument("--gpus", required=not installs_wheels, help="the GPUs of an image that builds only on its own base (gfx950, or gfx942,gfx950)")
    s = sub.add_parser("inspect", help="(a developer tool, in an image) each wheel's version and ties, and tied packages not recorded")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--framework", default=default_framework, choices=sorted(COMPONENTS))
    s.add_argument("--image", required=True, help="the image in compat/rocm.yaml whose wheels these are")
    s = sub.add_parser("verify", help="(at the end of a build) whether the image holds what was verified")
    s.add_argument("--out", required=True)
    s = sub.add_parser("links", help="(network) every recorded wheel file is there, and each wheel's pins agree")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--framework", default=default_framework, choices=sorted(COMPONENTS))
    s.add_argument("--image", default="", help="one image (default: every one)")
    s.add_argument("--all", action="store_true", help="print every row, not only the ones that are not ok")
    s = sub.add_parser("stack", help="(in an image) whether it holds its image's stack; prints the verified entry")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--framework", default=default_framework, choices=sorted(COMPONENTS))
    s.add_argument("--image", required=True, help="the image in compat/rocm.yaml (vllm-0.35)")
    s.add_argument("--base", default="", help="what it was built on, when not its own release image (ubuntu:22.04)")
    s.add_argument("--evidence", default="")
    a = p.parse_args(argv)

    # Every command reports an expected failure as a RocmError, so it is turned into a message and an
    # exit status in one place.

    try:
        if a.cmd == "resolve":

            # The selection depends on this environment: whether the base already holds the framework,
            # and which Python the wheels must match.

            overrides = dict(x.split("=", 1) for x in a.set)
            matrix = load_matrix(a.matrix)
            rocm = a.rocm or release_for(matrix, a.framework, base=a.base, image=a.image) \
                or latest_release(matrix, a.framework)
            sel = select(matrix, a.framework, rocm, a.gfx, a.base or None, overrides, a.image or None,
                         base_has_framework=a.framework in contents(), python="%d.%d" % sys.version_info[:2])
            write(sel, a.out)
            print(env_text(sel), end="")
        elif a.cmd == "check":

            # Problems go to stderr and set the exit status, so CI fails and shows all of them.

            problems = check(load_matrix(a.matrix), framework=a.framework)
            for line in problems:
                print(f"rocm.py check: {line}", file=sys.stderr)
            if problems:
                return 1
            print("rocm.py check: the Dockerfile, releases, cards and the verified list agree")
        elif a.cmd == "add-image":

            # The digest is required up front, since check would reject the recorded image without it.

            if "@sha256:" not in a.base:
                raise RocmError(f"base {a.base} is not pinned by digest (@sha256:...)")
            wheels = _yaml(a.wheels) if a.wheels else []
            gpus = [gpu for gpu in re.split(r"[,\s]+", a.gpus or "") if gpu]
            rel = add_image(a.matrix, a.rocm, a.name, a.base, a.python, wheels, a.framework, gpus)
            print(f"rocm.py add-image: {a.name} on release {a.rocm}, in {os.path.basename(rel)} ({len(wheels)} wheels; "
                  "not verified until a run is recorded)")
        elif a.cmd == "inspect":

            # The entries go to stdout as yaml that can be reused, and the warnings go to stderr so
            # that they do not mix with it.

            entries, extra = inspect(load_matrix(a.matrix), a.framework, a.image)
            print(f'python: "{"%d.%d" % sys.version_info[:2]}"')
            print("wheels:")
            for w in entries.values():
                print(f"  - {wheel_line(w)}")
            for n, v, t in extra:
                print(f"rocm.py inspect: {n} {v} is tied to the stack ({', '.join(t)}) but {a.image} does not record it",
                      file=sys.stderr)
        elif a.cmd == "verify":
            print(verify(a.out))
        elif a.cmd == "links":

            # Only the failures are shown by default, because the full list has a row for every wheel
            # and pin.

            rows = links(load_matrix(a.matrix), a.framework, a.image or None)
            bad = [r for r in rows if not r[3].startswith("ok")]
            for r in (rows if a.all else bad):
                print("\t".join(r))
            print(f"rocm.py links: {len(rows) - len(bad)} of {len(rows)} ok"
                  + (f"; {len(bad)} not (image, wheel, what, status, url above)" if bad else ""), file=sys.stderr)
            if bad:
                return 1
        elif a.cmd == "stack":

            # Only the entry itself goes to stdout, so it can be added to the verified list as it is.

            matrix = load_matrix(a.matrix)
            rocm, diff = stack_check(matrix, a.framework, a.image, a.base or None)
            if diff:
                print(f"rocm.py stack: {a.image}: not its stack: " + "; ".join(diff), file=sys.stderr)
                return 1
            print(f"rocm.py stack: {a.image} holds its stack (compat/rocm.yaml release {rocm})", file=sys.stderr)
            print(verified_entry(rocm, a.framework, a.image, a.evidence or "its stack, read from the image"), end="")
    except RocmError as e:
        print(f"rocm.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
