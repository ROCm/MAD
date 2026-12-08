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

Which build of each component, highest first:
  1. a build argument (TORCH=, AITER=, VLLM=, ...): a build key from compat/rocm.yaml components,
     a pip requirement, a URL (a wheel), git+<repo>@<commit>, or `none`;
  2. the named image (compat/rocm.yaml releases.<rocm>.frameworks.<fw>.images.<name>), when IMAGE
     names one, after the images it extends;
  3. the release's block for this GPU, then its defaults (compat/rocm.yaml releases.<rocm>.frameworks).

  rocm.py resolve --framework F --rocm R [--gfx G] [--image NAME] [--base IMAGE] [--set PREFIX=VALUE ...] --out DIR
                                  (in the build) write DIR/rocm.env, DIR/pip-constraints.txt, DIR/checks.sh
  rocm.py check                   (offline) the Dockerfiles, cards, recipes, releases and verified list agree
  rocm.py add-image --rocm R --name vllm-X.Y --base IMAGE@sha256:... --index-name N --index-url URL
                    --metadata METADATA       a new vLLM release as a named image: its components are the
                                              versions its wheel pins (METADATA), from its index; not verified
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


class RocmError(ValueError):
    pass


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


def select(matrix, framework, rocm, gfx, base=None, overrides=None, image=None):
    """{component: (label, entry or None)}, the extras, and whether a run verified this selection."""
    table = COMPONENTS[framework]
    fw = defaults(matrix, framework, rocm)
    # The layers, lowest first: the release, its GPU block, the named image (after the images it
    # extends, each with its GPU block).
    layers = [fw, fw.get(gfx) or {}]
    for _, layer in (named_image(fw, image, rocm, framework) if image else []):
        layers += [layer, layer.get(gfx) or {}]
    comps = matrix.get("components") or {}
    chosen, notes = {}, []
    merged = {}
    for layer in layers:
        merged.update(layer.get("components") or {})
    for comp, key in merged.items():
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
    want = base_for(base_spec, gfx)
    if base and base != want:
        notes.append(f"base {base} (the image's base: {want})")
    # A build argument for a component makes another stack: not verified. Another base is verified
    # when an entry names that base (a wheels build on a plain OS, once its contents are recorded).
    verified = None
    if not any(n.endswith("(build argument)") for n in notes):
        for v in matrix.get("verified") or []:
            # An entry without `gfx` covers the combination on any GPU; one with `base` covers it on
            # that base only.
            if (str(v.get("rocm")), v.get("framework"), v.get("image")) == (str(rocm), framework, image or None) \
                    and v.get("gfx") in (None, gfx) and v.get("base") in (None, base or want):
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
    files = {"rocm.env": env_text(sel),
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

    def layer_ok(where, fw, layer):
        builds_ok(where, fw, (layer or {}).get("components"))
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
    for rocm, rel in (matrix.get("releases") or {}).items():
        for fw, d in (rel.get("frameworks") or {}).items():
            if fw not in DOCKERFILES:
                problems.append(f"release {rocm}: unknown framework {fw}")
                continue
            if not d.get("base"):
                problems.append(f"release {rocm} {fw}: no base")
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
        rocm = args.get("ROCM") or "10.0"
        try:
            rel = defaults(matrix, fw, rocm)
        except RocmError as e:
            problems.append(f"{path}: {e}")
            continue
        for gfx in GPUS:
            try:
                want = base_for(rel["base"], gfx)
            except RocmError:
                continue
            if dockerfile_base(args, gfx) != want:
                problems.append(f"{path}: default base for {gfx} is {dockerfile_base(args, gfx)}; "
                                f"compat/rocm.yaml release {rocm} says {want}")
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
                named_image(defaults(matrix, fw, v.get("rocm")), v["image"], v.get("rocm"), fw)
            except RocmError as e:
                problems.append(f"verified {v}: {e}")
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
        rocm = args.get("ROCM") or df_args[fw].get("ROCM") or "10.0"
        skips = card.get("skip_gpu_arch") or []
        skips = {s.strip() for s in (skips.split(",") if isinstance(skips, str) else skips)}
        for gfx in GPUS:
            if gfx in skips:
                continue
            try:
                want = select(matrix, fw, rocm, gfx, image=args.get("IMAGE"))["base"]
            except RocmError as e:
                problems.append(f"{where} ({gfx}): {e}")
                continue
            given = args.get(f"BASE_DOCKER_{gfx.upper()}") or args.get("BASE_DOCKER")
            if given and given != want:
                problems.append(f"{where}: base for {gfx} is {given}; its image's base is {want}")
            if not given and want != dockerfile_base(df_args[fw], gfx):
                problems.append(f"{where}: its image's base for {gfx} is not the Dockerfile's default; set "
                                f"docker_build_arg {'BASE_DOCKER_' + gfx.upper() if per_gpu_base[fw] else 'BASE_DOCKER'}={want}")
    return problems


# ------------------------------------------------------------------------- a new release, its contents
# The packages a vLLM wheel pins, by component (the ROCm SDK is torch's, kept from the image before).
PINNED = {"torch": "torch", "torchvision": "torchvision", "torchaudio": "torchaudio", "triton": "triton",
          "flash-attn": "flash-attn", "amd-aiter": "amd-aiter"}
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


def add_image(text, rocm, name, base, index_name, index_url, metadata, framework="vllm"):
    """compat/rocm.yaml's text with a new named image of `framework`: the versions its wheel pins."""
    import yaml
    matrix = yaml.safe_load(text)
    fw = defaults(matrix, framework, rocm)
    images = fw.get("images") or {}
    if name in images:
        raise RocmError(f"release {rocm} already has {framework} image {name}")
    if not images:
        raise RocmError(f"release {rocm} has no {framework} image to take the ROCm SDK from")
    before = images[list(images)[-1]].get("components") or {}
    pins = wheel_pins(metadata)
    comps = {"rocm-sdk": before["rocm-sdk"]} if "rocm-sdk" in before else {}
    new = {}
    for comp in COMPONENTS[framework]:
        version = pins.get(_norm(PINNED.get(comp, comp)))
        if version and comp in PINNED or comp == framework:
            key = f"{version}@{index_name}"
            comps[comp] = key
            new[comp] = {"requirement": f"{PINNED.get(comp, comp)}=={version}", "index": index_name}
    lines = text.splitlines()
    out = list(lines)
    # the image, after the release's last
    i = _find(out, ["releases", f'"{rocm}"', "frameworks", framework, "images"])
    at = _block_end(out, i)
    pad = " " * (len(out[i]) - len(out[i].lstrip()) + 2)
    out[at:at] = ([f"{pad}{name}:", f"{pad}  base: {base}", f"{pad}  components:"]
                  + [f"{pad}    {c}: {k}" for c, k in comps.items()])
    # its index
    i = _find(out, ["indexes"])
    at = _block_end(out, i)
    if index_name not in (matrix.get("indexes") or {}):
        out[at:at] = [f"  {index_name}: {index_url}"]
    # its builds
    for comp, entry in new.items():
        key = comps[comp]
        if key in ((matrix.get("components") or {}).get(comp) or {}):
            continue
        body = [f"    {key}:", f"      requirement: {entry['requirement']}", f"      index: {entry['index']}"]
        try:
            i = _find(out, ["components", comp])
            at = _block_end(out, i)
            out[at:at] = body
        except StopIteration:
            i = _find(out, ["components"])
            at = _block_end(out, i)
            out[at:at] = [f"  {comp}:"] + body
    text = "\n".join(out) + "\n"
    yaml.safe_load(text)
    return text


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
    s.add_argument("--rocm", required=True)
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
    s = sub.add_parser("contents")
    s.add_argument("--framework", default="vllm", choices=sorted(COMPONENTS))
    for k in ("rocm", "image", "base"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--evidence", default="")
    a = p.parse_args(argv)
    try:
        if a.cmd == "resolve":
            overrides = dict(x.split("=", 1) for x in a.set)
            sel = select(_yaml(a.matrix), a.framework, a.rocm, a.gfx, a.base or None, overrides, a.image or None)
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
            text = add_image(text, a.rocm, a.name, a.base, a.index_name, a.index_url, meta, a.framework)
            with open(a.matrix, "w") as f:
                f.write(text)
            print(f"rocm.py add-image: {a.name} on release {a.rocm} (not verified until its contents are recorded)")
        elif a.cmd == "contents":
            print(verified_entry(a.rocm, a.framework, a.image, a.base,
                                 a.evidence or f"the {a.image} image ({a.base.split('@')[0]})", contents()), end="")
    except RocmError as e:
        print(f"rocm.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
