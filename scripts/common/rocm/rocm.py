#!/usr/bin/env python3
"""The values a framework Dockerfile builds with, read from compat/rocm.yaml.

Each Dockerfile (docker/vllm.ubuntu.amd.Dockerfile for single node, docker/vllm_disagg and
docker/sglang_disagg for disaggregated serving) spells out every command; this only decides what those commands install. It runs once, early in the build, and
writes plain shell variables (/opt/mad/rocm.env) that the steps read: <PREFIX>_REPO and
<PREFIX>_COMMIT for a source build, <PREFIX>_URL for a wheel or archive, <PREFIX>_REQUIREMENT for a
pip requirement (with <PREFIX>_INDEX, its index's URL, and <PREFIX>_PACKAGE / <PREFIX>_VERSION when it
pins one version, so a step can skip a version the base already has), and <PREFIX>_<KEY> for each
`env` value of the build. A component left out has
none of them, and its step keeps what the base ships. Nobody runs this to build or launch anything
(docs/images.md).

The stack is a named image (compat/rocm.yaml releases.<rocm>.frameworks.<fw>.images.<name>): the one
IMAGE names, else the one whose own base BASE_DOCKER is (a vLLM release image names its stack). Another
stack's image as the base is refused (it would mix two stacks); any other base (a plain OS) gets the
stack from its wheels.

Which build of each component, highest first:
  1. a build argument (TORCH=, AITER=, VLLM=, ...): a build key from compat/rocm.yaml components,
     a pip requirement, a URL (a wheel), git+<repo>@<commit>, or `none`;
  2. the named image, after the images it extends: its `wheels` (versions from its `index`) and
     `components` (build keys);
  3. the release's block for this GPU, then its defaults (compat/rocm.yaml releases.<rocm>.frameworks).

Whether the build is verified: an entry of compat/rocm.yaml `verified` for its image, GPU and base;
one that records `contents` is confirmed at the end of the build (rocm.py verify) against what the
image holds, so a base given by tag is verified when it holds the same.

  rocm.py resolve --framework F --rocm R [--gfx G] [--image NAME] [--base IMAGE] [--set PREFIX=VALUE ...] --out DIR
                                  (in the build) write DIR/rocm.env, DIR/pip-constraints.txt, DIR/checks.sh
  rocm.py check                   (offline) the Dockerfiles, cards, recipes, releases and verified list agree
  rocm.py add-image --rocm R --name vllm-X.Y --base IMAGE@sha256:... --index-name N --index-url URL
                    --metadata METADATA       a new vLLM release as a named image: its components are the
                                              versions its wheel pins (METADATA), from its index; not verified
  rocm.py verify --out DIR         (at the end of the build) whether the image holds what was verified
  rocm.py contents --rocm R --image NAME --base IMAGE@sha256:... [--evidence TEXT]
                                  (in a built image) its verified entry, with the versions it holds
"""
import argparse
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAD = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MATRIX = os.path.join(MAD, "compat", "rocm.yaml")
# A framework's Dockerfile; a card builds it with "dockerfile": "../../docker/<framework>".
DOCKERFILES = {"vllm": "docker/vllm.ubuntu.amd.Dockerfile",
               "vllm_disagg": "docker/vllm_disagg.ubuntu.amd.Dockerfile",
               "sglang_disagg": "docker/sglang_disagg.ubuntu.amd.Dockerfile"}
# The recipes of a framework's models: each names the image it runs on (`image: <name>`), and its cards
# build that image.
RECIPES = {"vllm_disagg": ["scripts/vllm_dissag/models.yaml"],
           "sglang_disagg": ["scripts/sglang_disagg/models.yaml"]}
GPUS = ("gfx942", "gfx950")

# What each Dockerfile has a step for: the component, its build argument (the prefix of its
# variables), and the kinds of build its step installs. A build of another kind, or a component
# with no step, is refused: no step would install it.
COMPONENTS = {
    "vllm": {
        # the stack vLLM runs on: the ROCm SDK and torch as wheels, then the kernels
        "rocm-sdk": ("ROCM_SDK", ("requirement",)),
        "torch": ("TORCH", ("requirement", "url")),
        "torchvision": ("TORCHVISION", ("requirement", "url")),
        "torchaudio": ("TORCHAUDIO", ("requirement", "url")),
        "triton": ("TRITON", ("requirement", "url")),
        "flash-attn": ("FLASH_ATTN", ("requirement", "url")),
        "amd-aiter": ("AITER", ("source", "url", "requirement")),
        "flydsl": ("FLYDSL", ("requirement", "url")),
        "vllm": ("VLLM", ("source", "url", "requirement")),
    },
    "vllm_disagg": {
        "mori": ("MORI", ("source",)),
        "amd-aiter": ("AITER", ("source", "url")),
        "flydsl": ("FLYDSL", ("requirement", "url")),
        "vllm": ("VLLM", ("source", "url")),
        "vllm-fixes": ("VLLM_FIXES", ("source",)),
        "vllm-router": ("ROUTER", ("source",)),
        "ucx": ("UCX", ("source",)),
        "googletest": ("GOOGLETEST", ("url",)),
        "rixl": ("RIXL", ("source",)),
        "rocshmem": ("ROCSHMEM", ("source",)),
        "deepep": ("DEEPEP", ("source",)),
    },
    "sglang_disagg": {
        "sglang-router": ("SGLANG_ROUTER", ("requirement", "url")),
        "py-spy": ("PY_SPY", ("requirement", "url")),
        "flask": ("FLASK", ("requirement", "url")),
        "pyyaml": ("PYYAML", ("requirement", "url")),
        "mori": ("MORI", ("source",)),
    },
}


# The pip package of a component whose name is not its package's.
PACKAGES = {"rocm-sdk": "rocm"}


class RocmError(ValueError):
    pass


def _name(ref):
    """An image reference without its digest (repo:tag)."""
    return str(ref).split("@", 1)[0]


def _names(base):
    return {_name(b) for b in (base.values() if isinstance(base, dict) else [base]) if b}


def wheel_builds(layer):
    """{component: (label, entry)} of an image's `wheels:` (component: version, or {version, index}),
    each a pinned requirement from the image's `index` unless it names its own."""
    out = {}
    for comp, w in (layer.get("wheels") or {}).items():
        version, index = (w.get("version"), w.get("index")) if isinstance(w, dict) else (w, None)
        index = index or layer.get("index")
        if version is None or not index:
            raise RocmError(f"wheel {comp}: needs a version and an index (the image's `index`, or its own)")
        out[comp] = (f"{version}@{index}", {"requirement": f"{PACKAGES.get(comp, comp)}=={version}", "index": index})
    return out


def _yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def base_for(base, gfx):
    """A base given once for every GPU, or one per GPU."""
    if isinstance(base, dict):
        if gfx not in base:
            raise RocmError(f"no base image for {gfx} (has: {', '.join(base)})")
        return base[gfx]
    return base


def kind(entry):
    for k in ("source", "url", "requirement", "run"):
        if (entry or {}).get(k):
            return k
    return None


# ------------------------------------------------------------------------------------- selection
def defaults(matrix, framework, rocm):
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
    None. Each vLLM release image is recorded under the ROCm release it is built on."""
    for want, key in ((image, "name"), (base, "base")):
        if not want:
            continue
        for rocm, rel in (matrix.get("releases") or {}).items():
            for n, layer in (((rel.get("frameworks") or {}).get(framework) or {}).get("images") or {}).items():
                if (n == want) if key == "name" else (_name(want) in _names((layer or {}).get("base"))):
                    return str(rocm)
    return None


def latest_release(matrix, framework):
    have = [str(r) for r, v in (matrix.get("releases") or {}).items() if framework in (v.get("frameworks") or {})]
    if not have:
        raise RocmError(f"compat/rocm.yaml has no release with {framework}")
    return max(have, key=lambda r: tuple(int(x) for x in re.findall(r"\d+", r)))


def named_image(fw, name, rocm, framework):
    """The layers of a named image, parent first: [(name, layer)] following `extends`."""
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
    """A build argument's value as (build entry, label)."""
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
    the build's Python (X.Y), checked against the image's."""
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
    # extends, each with its GPU block). A base as it ships has none.
    layers = [] if shipped else [fw, fw.get(gfx) or {}]
    for _, layer in (named_image(fw, image, rocm, framework) if image else []):
        layers += [layer, layer.get(gfx) or {}]
    # An image's wheels are built for one Python: a build on another cannot install them.
    want_py = next((str(l["python"]) for l in reversed(layers) if l.get("python")), None)
    if python and want_py and str(python) != want_py:
        raise RocmError(f"IMAGE={image} is built for Python {want_py}, but this build has Python {python}: "
                        f"pass --build-arg PYTHON_VERSION={want_py} (on a plain OS)")
    comps = matrix.get("components") or {}
    chosen, notes = {}, []
    merged = {}
    for layer in layers:
        merged.update(layer.get("components") or {})
        for comp, built in wheel_builds(layer).items():
            merged[comp] = built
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
    want = base if shipped else base_for(base_spec, gfx)
    if shipped:
        notes.append(f"base {base} as it ships (no image of release {rocm} names it)")
    elif base and _name(base) != _name(want):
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
    # A build argument for a component makes another stack: not verified. Otherwise the entry for this
    # image, GPU and base (by name; one that records `contents` is confirmed at the end of the build
    # against what the image holds, one without needs the base's digest too).
    verified = None
    if not shipped and not any(n.endswith("(build argument)") for n in notes):
        for v in matrix.get("verified") or []:
            if (str(v.get("rocm")), v.get("framework"), v.get("image")) != (str(rocm), framework, image or None) \
                    or v.get("gfx") not in (None, gfx):
                continue
            used = base or want
            if v.get("base") is None or (_name(v["base"]) == _name(used) if v.get("contents") else v["base"] == used):
                verified = v
                break
    # pip constraints, build env and checks add up, in the layers' order.
    extras = {"pip_constraints": [], "build_env": {}, "checks": []}
    for layer in layers:
        extras["pip_constraints"] += [c for c in layer.get("pip_constraints") or [] if c not in extras["pip_constraints"]]
        extras["build_env"].update(layer.get("build_env") or {})
        extras["checks"] += list(layer.get("checks") or [])
    return {"framework": framework, "rocm": str(rocm), "gfx": gfx, "image": image or None,
            "base": base or want, "components": chosen, "extras": extras, "overridden": notes,
            "verified": verified, "indexes": matrix.get("indexes") or {}}


# ------------------------------------------------------------------------------------- the values
def variables(sel):
    """[(name, value)]: what each component's step reads, in the Dockerfile's order."""
    out = []
    for comp, (prefix, _) in COMPONENTS[sel["framework"]].items():
        if comp not in sel["components"]:
            continue
        label, entry = sel["components"][comp]
        out.append((f"{prefix}_BUILD", label))
        if entry is None:
            continue
        if entry.get("source"):
            out += [(f"{prefix}_REPO", entry["source"]["repo"]), (f"{prefix}_COMMIT", str(entry["source"]["commit"]))]
        elif entry.get("url"):
            out.append((f"{prefix}_URL", entry["url"]))
        else:
            req = entry["requirement"]
            out.append((f"{prefix}_REQUIREMENT", req))
            if entry.get("index"):
                out.append((f"{prefix}_INDEX", (sel.get("indexes") or {}).get(entry["index"], entry["index"])))
            name, sep, version = req.partition("==")
            if sep and not any(c in version for c in "<>=!~,;"):
                out += [(f"{prefix}_PACKAGE", name.split("[")[0].strip()), (f"{prefix}_VERSION", version.strip())]
        out += [(f"{prefix}_{k}", str(v)) for k, v in (entry.get("env") or {}).items()]
    return out + [(k, str(v)) for k, v in sel["extras"]["build_env"].items()]


def _pins(sel):
    """(package, version) of each selected wheel pinned to one version."""
    v = dict(variables(sel))
    return [(v[f"{prefix}_PACKAGE"], v[f"{prefix}_VERSION"]) for comp, (prefix, _) in COMPONENTS[sel["framework"]].items()
            if f"{prefix}_PACKAGE" in v]


def status(sel):
    if sel["verified"] and sel["verified"].get("contents"):
        return f"VERIFIED if the image holds what was verified (checked at the end): {sel['verified'].get('evidence')}"
    if sel["verified"]:
        return f"VERIFIED: {sel['verified'].get('evidence')}"
    return ("NOT VERIFIED: no run in compat/rocm.yaml `verified` covers this selection"
            + (" (" + "; ".join(sel["overridden"]) + ")" if sel["overridden"] else ""))


def env_text(sel):
    head = [f"# {sel['framework']} on ROCm {sel['rocm']} for {sel['gfx'] or 'any GPU'}"
            + (f", IMAGE={sel['image']}" if sel["image"] else ""),
            f"# base {sel['base']}", f"# {status(sel)}"]
    return "\n".join(head + [f"export {k}={shlex.quote(v)}" for k, v in variables(sel)]) + "\n"


def write(sel, out):
    os.makedirs(out, exist_ok=True)
    x = sel["extras"]
    # The pinned wheels constrain every later install too, so no dependency swaps them for other builds.
    pins = [f"{p}=={v}" for p, v in _pins(sel)]
    constraints = x["pip_constraints"] + [c for c in pins if c not in x["pip_constraints"]]
    import json
    files = {"rocm.env": env_text(sel),
             "verified.json": json.dumps({"entry": sel["verified"], "status": status(sel)}, indent=1) + "\n",
             "pip-constraints.txt": "".join(f"{c}\n" for c in constraints),
             "checks.sh": "set -eo pipefail\n" + "".join(f"{c}\n" for c in x["checks"])}
    for name, text in files.items():
        with open(os.path.join(out, name), "w") as f:
            f.write(text)


# ------------------------------------------------------------------------------------- offline check
def cards(root=MAD):
    import json
    for dirpath, _, files in sorted(os.walk(os.path.join(root, "scripts"))):
        if "models.json" in files:
            path = os.path.join(dirpath, "models.json")
            with open(path) as f:
                for card in json.load(f):
                    yield os.path.relpath(path, root), card


def dockerfile_args(path):
    """{ARG name: default} of a Dockerfile (several on one line, as `ARG A= B=` declares them)."""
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
    may be ${BASE_DOCKER}, else BASE_DOCKER."""
    v = args.get(f"BASE_DOCKER_{gfx.upper()}")
    return args.get("BASE_DOCKER") if v in (None, "", "${BASE_DOCKER}", "$BASE_DOCKER") else v


def check(matrix, root=MAD):
    problems = []
    comps = matrix.get("components") or {}
    df_args = {fw: dockerfile_args(os.path.join(root, path)) for fw, path in DOCKERFILES.items()}
    per_gpu_base = {fw: all(f"BASE_DOCKER_{g.upper()}" in a for g in GPUS) for fw, a in df_args.items()}

    def builds_ok(where, fw, mapping):
        for comp, key in (mapping or {}).items():
            if comp not in COMPONENTS[fw]:
                problems.append(f"{where}: {comp}: the {fw} Dockerfile has no step for it")
            elif key is not None and key not in (comps.get(comp) or {}):
                problems.append(f"{where}: {comp} {key} is not a build in compat/rocm.yaml components")
            elif key is not None and kind(comps[comp][key]) not in COMPONENTS[fw][comp][1]:
                problems.append(f"{where}: {comp} {key} is a {kind(comps[comp][key])} build; the {fw} "
                                f"Dockerfile's step installs {' or '.join(COMPONENTS[fw][comp][1])}")

    def pinned(where, fw, base):
        if isinstance(base, dict) and not per_gpu_base[fw]:
            problems.append(f"{where}: a base per GPU, but the {fw} Dockerfile takes one BASE_DOCKER")
        for b in (base.values() if isinstance(base, dict) else [base]):
            if b and "@sha256:" not in str(b):
                problems.append(f"{where}: base {b} is not pinned by digest (@sha256:...)")

    def wheels_ok(where, fw, layer):
        try:
            for comp, (label, entry) in wheel_builds(layer or {}).items():
                if comp not in COMPONENTS[fw]:
                    problems.append(f"{where}: wheel {comp}: the {fw} Dockerfile has no step for it")
                elif "requirement" not in COMPONENTS[fw][comp][1]:
                    problems.append(f"{where}: wheel {comp}: the {fw} Dockerfile's step installs no wheels")
                if entry["index"] not in (matrix.get("indexes") or {}):
                    problems.append(f"{where}: wheel {comp}: index {entry['index']} is not in compat/rocm.yaml indexes")
        except RocmError as e:
            problems.append(f"{where}: {e}")

    def layer_ok(where, fw, layer):
        builds_ok(where, fw, (layer or {}).get("components"))
        wheels_ok(where, fw, layer)
        pinned(where, fw, (layer or {}).get("base"))
        for gfx, per in (layer or {}).items():
            if gfx.startswith("gfx"):
                builds_ok(f"{where} {gfx}", fw, (per or {}).get("components"))
                pinned(f"{where} {gfx}", fw, (per or {}).get("base"))

    indexes = matrix.get("indexes") or {}
    for comp, builds in comps.items():
        for key, entry in builds.items():
            if (entry.get("source") or {}).get("patches"):
                problems.append(f"{comp} {key}: has patches; MAD holds no patch files (build from the commit)")
            if entry.get("index") and entry["index"] not in indexes:
                problems.append(f"{comp} {key}: index {entry['index']} is not in compat/rocm.yaml indexes")
    images = {fw: set() for fw in DOCKERFILES}
    where_name, where_base = {}, {}
    for rocm, rel in (matrix.get("releases") or {}).items():
        for fw, d in (rel.get("frameworks") or {}).items():
            for n, layer in (d.get("images") or {}).items():
                for key, seen, label in ((n, where_name, "image"), *(((b, where_base, "base") for b in _names((layer or {}).get("base"))))):
                    if (fw, key) in seen and seen[(fw, key)] != rocm:
                        problems.append(f"{fw} {label} {key} is in releases {seen[(fw, key)]} and {rocm}: one release each")
                    seen[(fw, key)] = rocm
    for rocm, rel in (matrix.get("releases") or {}).items():
        for fw, d in (rel.get("frameworks") or {}).items():
            if fw not in DOCKERFILES:
                problems.append(f"release {rocm}: unknown framework {fw}")
                continue
            own = {n: (l or {}).get("base") for n, l in (d.get("images") or {}).items() if (l or {}).get("base")}
            if not d.get("base") and not own:
                problems.append(f"release {rocm} {fw}: no base (its own, or its images')")
            seen = {}
            for n, b in own.items():
                for name in _names(b):
                    if name in seen:
                        problems.append(f"release {rocm} {fw}: images {seen[name]} and {n} share the base {name}")
                    seen[name] = n
            layer_ok(f"release {rocm} {fw}", fw, d)
            for name, layer in (d.get("images") or {}).items():
                images[fw].add(name)
                layer_ok(f"release {rocm} {fw} image {name}", fw, layer)
                try:
                    named_image(d, name, rocm, fw)
                except RocmError as e:
                    problems.append(str(e))
    # The Dockerfiles' default bases are their release's (the build uses them when no card or user
    # passes one), and each declares a build argument per component.
    for fw, path in DOCKERFILES.items():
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
    # A recipe names an image of its framework.
    recipes = {}
    for fw, paths in RECIPES.items():
        recipes[fw] = {}
        for rel in paths:
            path = os.path.join(root, rel)
            for model, r in (_yaml(path) if os.path.isfile(path) else {}).items():
                if model.startswith("_") or not isinstance(r, dict) or "image" not in r:
                    continue
                if not isinstance(r["image"], str) or r["image"] not in images[fw]:
                    problems.append(f"{rel}: {model}: image {r['image']!r} is not a {fw} image in compat/rocm.yaml")
                recipes[fw][model] = r["image"]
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
            # What it holds agrees with what the image lists, for every package both name.
            listed = {}
            for _, layer in named_image(rel, v["image"], v.get("rocm"), fw):
                for comp, w in (layer.get("wheels") or {}).items():
                    listed[comp] = str(w.get("version") if isinstance(w, dict) else w)
            for comp, version in (v.get("contents") or {}).items():
                if comp in listed and str(version) != listed[comp]:
                    problems.append(f"verified {v['image']} on {v.get('base')}: contents {comp} {version}, but the "
                                    f"image lists {listed[comp]}")
    for path, card in cards(root):
        fw = os.path.basename(card.get("dockerfile") or "")
        if fw not in DOCKERFILES:
            continue
        where = f"{path}: {card.get('name')}"
        args = card.get("docker_build_arg") or {}
        if card.get("dockercontext") != ".":
            problems.append(f"{where}: needs \"dockercontext\": \".\" (the build reads compat/rocm.yaml)")
        name = (card.get("env_vars") or {}).get("MODEL_NAME")
        own = (recipes.get(fw) or {}).get(name)
        if own and args.get("IMAGE") != own:
            problems.append(f"{where}: {name} runs on image {own}; set docker_build_arg IMAGE={own}")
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
# The packages a vLLM wheel pins, by component (the ROCm SDK is torch's, kept from the image before).
PINNED = {"torch": "torch", "torchvision": "torchvision", "torchaudio": "torchaudio", "triton": "triton",
          "flash-attn": "flash-attn", "amd-aiter": "amd-aiter"}
# The packages AITER's wheel pins (FlyDSL: AITER is built against one version and checks it), and the
# index each comes from.
AITER_PINNED = {"flydsl": ("flydsl", "pypi")}
# What a verified entry records, by the distribution that holds it.
CONTENTS = {"rocm-sdk": ("rocm",), "torch": ("torch",), "triton": ("triton",), "flash-attn": ("flash-attn", "flash_attn"),
            "amd-aiter": ("amd-aiter", "amd_aiter"), "amd-mori": ("amd-mori", "amd_mori", "mori"), "flydsl": ("flydsl",),
            "vllm": ("vllm",)}


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def wheel_pins(metadata):
    """{package: version} of a wheel's METADATA: its own, and each requirement pinned to one version."""
    pins = {}
    for line in metadata.splitlines():
        if line.startswith(("Name:", "Version:")):
            pins.setdefault("_" + line.split(":")[0].lower(), line.split(":", 1)[1].strip())
        m = re.match(r"Requires-Dist:\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s;,]+)\s*$", line)
        if m:
            pins[_norm(m.group(1))] = m.group(2)
    pins[_norm(pins.pop("_name"))] = pins.pop("_version")
    return pins


def _block_end(lines, i):
    """The index after the block that starts at line i (its deeper-indented lines)."""
    ind = len(lines[i]) - len(lines[i].lstrip())
    j = i + 1
    while j < len(lines) and (not lines[j].strip() or lines[j].lstrip().startswith("#")
                              or len(lines[j]) - len(lines[j].lstrip()) > ind):
        j += 1
    while j - 1 > i and (not lines[j - 1].strip() or lines[j - 1].lstrip().startswith("#")):
        j -= 1
    return j


def _find(lines, path):
    """The line of a key path (["releases", '"10.0"', ...]), each key under the one before."""
    i, ind = -1, -1
    for n, key in enumerate(path):
        end = _block_end(lines, i) if n else len(lines)
        i = next(k for k in range(i + 1, end) if lines[k].strip() == f"{key}:"
                 and (len(lines[k]) - len(lines[k].lstrip()) > ind if n else not lines[k][0].isspace()))
        ind = len(lines[i]) - len(lines[i].lstrip())
    return i


def _ensure_release(text, rocm, framework):
    """compat/rocm.yaml's text with an (empty) `images:` for `framework` under release `rocm`, added
    after the last release when the release is new."""
    lines = text.splitlines()
    try:
        _find(lines, ["releases", f'"{rocm}"', "frameworks", framework, "images"])
        return text
    except StopIteration:
        pass
    i = _find(lines, ["releases"])
    try:
        r = _find(lines, ["releases", f'"{rocm}"'])
    except StopIteration:
        at = _block_end(lines, i)
        lines[at:at] = [f'  "{rocm}":', "    frameworks:", f"      {framework}:", "        images:"]
        return "\n".join(lines) + "\n"
    raise RocmError(f"release {rocm} exists without {framework} images: add them by hand")


def add_image(text, rocm, name, base, index_name, index_url, metadata, framework="vllm", aiter_metadata=None,
              rocm_sdk=None, python=None):
    """compat/rocm.yaml's text with a new named image of `framework` under release `rocm` (added when
    new): its base, its index, its Python, and the versions its wheel pins, those its AITER wheel pins,
    and the ROCm SDK (given, else as the image before it in the release has it)."""
    import yaml
    matrix = yaml.safe_load(text)
    for r, rel in (matrix.get("releases") or {}).items():
        if name in ((((rel or {}).get("frameworks") or {}).get(framework) or {}).get("images") or {}):
            raise RocmError(f"release {r} already has {framework} image {name}")
    text = _ensure_release(text, rocm, framework)
    matrix = yaml.safe_load(text)
    fw = defaults(matrix, framework, rocm)
    images = fw.get("images") or {}
    if not rocm_sdk and not images:
        raise RocmError(f"release {rocm} is new: give its ROCm SDK version (--rocm-sdk)")
    before = {"rocm-sdk": {"version": rocm_sdk, "index": "therock_stable"}} if rocm_sdk else \
        (images[list(images)[-1]] or {}).get("wheels") or {}
    pins = wheel_pins(metadata)
    aiter = wheel_pins(aiter_metadata) if aiter_metadata else {}
    if aiter and aiter.get("amd-aiter") != pins.get("amd-aiter"):
        raise RocmError(f"the AITER wheel is {aiter.get('amd-aiter')}, but vLLM pins amd-aiter {pins.get('amd-aiter')}")
    lines = text.splitlines()
    out = list(lines)
    i = _find(out, ["releases", f'"{rocm}"', "frameworks", framework, "images"])
    at = _block_end(out, i)
    pad = " " * (len(out[i]) - len(out[i].lstrip()) + 2)
    block = [f"{pad}{name}:", f"{pad}  base: {base}", f"{pad}  index: {index_name}"]
    block += [f'{pad}  python: "{python}"'] if python else []
    block += [f"{pad}  wheels:"]
    if "rocm-sdk" in before:
        w = before["rocm-sdk"]
        block.append(f"{pad}    rocm-sdk: " + (f"{{version: {w['version']}, index: {w['index']}}}" if isinstance(w, dict) else str(w)))
    for comp in COMPONENTS[framework]:
        version = pins.get(_norm(PINNED.get(comp, comp)))
        if version and (comp in PINNED or comp == framework):
            block.append(f"{pad}    {comp}: {version}")
        elif comp in AITER_PINNED and aiter.get(_norm(AITER_PINNED[comp][0])):
            block.append(f"{pad}    {comp}: {{version: {aiter[_norm(AITER_PINNED[comp][0])]}, index: {AITER_PINNED[comp][1]}}}")
    out[at:at] = block
    if index_name not in (matrix.get("indexes") or {}):
        i = _find(out, ["indexes"])
        at = _block_end(out, i)
        out[at:at] = [f"  {index_name}: {index_url}"]
    text = "\n".join(out) + "\n"
    yaml.safe_load(text)
    return text


def verify(out):
    """At the end of the build: whether the image holds what its verified entry records. The verdict
    replaces the status line of out/rocm.env (the image keeps it) and is printed."""
    import json
    with open(os.path.join(out, "verified.json")) as f:
        v = json.load(f)
    entry = v.get("entry")
    if not entry:
        line = v["status"]
    elif not entry.get("contents"):
        line = f"VERIFIED: {entry.get('evidence')}"
    else:
        held = contents()
        diff = [f"{k} {held.get(k, 'missing')} (verified: {want})" for k, want in entry["contents"].items()
                if str(held.get(k)) != str(want)]
        line = (f"VERIFIED: {entry.get('evidence')}" if not diff else
                "NOT VERIFIED: the image differs from the verified one: " + "; ".join(diff))
    env = os.path.join(out, "rocm.env")
    with open(env) as f:
        lines = f.read().splitlines()
    lines = [f"# {line}" if l.startswith(("# VERIFIED", "# NOT VERIFIED")) else l for l in lines]
    with open(env, "w") as f:
        f.write("\n".join(lines) + "\n")
    return line


def contents():
    """{component: version} of what this Python environment holds."""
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


def verified_entry(rocm, framework, image, base, evidence, held):
    order = ["rocm-sdk", "python", "torch", "triton", "flash-attn", "amd-aiter", "amd-mori", "flydsl", framework]
    held = ", ".join(f"{k}: {json_str(held[k])}" for k in order if k in held)
    return (f'  - {{rocm: "{rocm}", framework: {framework}, image: {image},\n'
            f'     base: "{base}",\n'
            f'     evidence: "{evidence}",\n'
            f'     contents: {{{held}}}}}\n')


def json_str(v):
    return f'"{v}"' if re.fullmatch(r"[0-9]+(\.[0-9]+)?", v) else v


# -------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("resolve")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--framework", required=True, choices=sorted(COMPONENTS))
    s.add_argument("--rocm", default="", help="the ROCm release (default: the one recording IMAGE or the base)")
    s.add_argument("--gfx", default="")
    s.add_argument("--image", default="", help="a named image of the release (compat/rocm.yaml)")
    s.add_argument("--base", default="")
    s.add_argument("--set", action="append", default=[], metavar="PREFIX=VALUE")
    s.add_argument("--out", required=True)
    s = sub.add_parser("check")
    s.add_argument("--matrix", default=MATRIX)
    s = sub.add_parser("add-image")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--framework", default="vllm", choices=sorted(COMPONENTS))
    for k in ("rocm", "name", "base", "index-name", "index-url", "metadata"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--aiter-metadata", default="", help="METADATA of the AITER wheel vLLM pins (its FlyDSL)")
    s.add_argument("--rocm-sdk", default="", help="the ROCm SDK version (needed for a new release)")
    s.add_argument("--python", default="", help="the Python its wheels are built for (X.Y)")
    s = sub.add_parser("verify", help="(at the end of a build) whether the image holds what was verified")
    s.add_argument("--out", required=True)
    s = sub.add_parser("contents")
    s.add_argument("--framework", default="vllm", choices=sorted(COMPONENTS))
    for k in ("rocm", "image", "base"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--evidence", default="")
    a = p.parse_args(argv)
    try:
        if a.cmd == "resolve":
            overrides = dict(x.split("=", 1) for x in a.set)
            matrix = _yaml(a.matrix)
            rocm = a.rocm or release_for(matrix, a.framework, base=a.base, image=a.image) \
                or latest_release(matrix, a.framework)
            sel = select(matrix, a.framework, rocm, a.gfx, a.base or None, overrides, a.image or None,
                         base_has_framework=a.framework in contents(), python="%d.%d" % sys.version_info[:2])
            write(sel, a.out)
            print(env_text(sel), end="")
        elif a.cmd == "check":
            problems = check(_yaml(a.matrix))
            for line in problems:
                print(f"rocm.py check: {line}", file=sys.stderr)
            if problems:
                return 1
            print("rocm.py check: the Dockerfiles, releases, recipes, cards and the verified list agree")
        elif a.cmd == "add-image":
            if "@sha256:" not in a.base:
                raise RocmError(f"base {a.base} is not pinned by digest (@sha256:...)")
            with open(a.matrix) as f:
                text = f.read()
            with open(a.metadata) as f:
                meta = f.read()
            aiter_meta = None
            if a.aiter_metadata:
                with open(a.aiter_metadata) as f:
                    aiter_meta = f.read()
            text = add_image(text, a.rocm, a.name, a.base, a.index_name, a.index_url, meta, a.framework, aiter_meta,
                             rocm_sdk=a.rocm_sdk or None, python=a.python or None)
            with open(a.matrix, "w") as f:
                f.write(text)
            print(f"rocm.py add-image: {a.name} on release {a.rocm} (not verified until its contents are recorded)")
        elif a.cmd == "verify":
            print(verify(a.out))
        elif a.cmd == "contents":
            print(verified_entry(a.rocm, a.framework, a.image, a.base,
                                 a.evidence or f"the {a.image} image ({a.base.split('@')[0]})", contents()), end="")
    except RocmError as e:
        print(f"rocm.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
