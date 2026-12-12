#!/usr/bin/env python3
"""The capability catalog, as every MAD tool reads it: one dict from the files in compat/.

    compat/rocm.yaml       software: ROCm releases, indexes and authorized component builds (the
                           image-spec matrix madengine reads), each build's capabilities; engines
                           (how a format is asked for), kernels (engines an image's base provides)
    compat/hardware.yaml   formats, accelerators, fabrics, scale-up fabrics, platforms
    compat/sites/*.yaml    example site profiles (one per file: `clusters.<file name>`)
    MAD's images           (docs/images.md) under IMAGES_KEY: each release's default image per framework
                           and each model's own, as the builds the framework Dockerfile installs per GPU
                           (`components`, and `variants.<arch>` for its other GPUs)
    compat/images/*.yaml   named madengine image specs, if any, the same way

MAD_CATALOG naming a file reads that one file as the whole catalog (tests point it at a fixture).
Standard library and PyYAML only.

    catalog.py dump        the merged catalog as YAML
"""
import os
import re
import sys

import yaml

COMPAT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "compat"))
IMAGES_KEY = "__images__"
REF = re.compile(r"\$\{images\.([A-Za-z0-9_.-]+)\}")
HARDWARE_KEYS = ("formats", "format_families", "accelerators", "fabric_detection", "fabrics",
                 "scale_up_fabrics", "default_platform", "platforms")


def _read(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _dir(path):
    return {f[:-5]: _read(os.path.join(path, f)) for f in sorted(os.listdir(path))
            if f.endswith(".yaml")} if os.path.isdir(path) else {}


def _merge(base, over):
    """madengine's merge of a spec over the one it extends: mappings merged, anything else replaced."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _flatten(images, name, seen=()):
    """Named spec *name* with the spec it extends (`extends: ${images.<other>}`) merged under it."""
    if name in seen:
        raise ValueError(f"compat/images: extends loop: {' -> '.join(seen + (name,))}")
    spec = images.get(name) or {}
    m = REF.fullmatch(str(spec.get("extends") or ""))
    if not m:
        return spec
    if m.group(1) not in images:
        raise ValueError(f"compat/images/{name}.yaml extends {m.group(1)!r}, which does not exist")
    return _merge(_flatten(images, m.group(1), seen + (name,)), {k: v for k, v in spec.items() if k != "extends"})


def load(compat=None):
    """The merged catalog. `compat`: a compat/ directory, or a file read as the whole catalog
    (default: MAD_CATALOG, else this checkout's compat/)."""
    compat = compat or os.environ.get("MAD_CATALOG") or COMPAT
    if not os.path.exists(compat) or (os.path.isdir(compat) and not any(
            os.path.isfile(os.path.join(compat, f)) for f in ("rocm.yaml", "hardware.yaml"))):
        raise FileNotFoundError(f"no capability catalog at {compat}")
    if os.path.isfile(compat):
        out = _read(compat)
        base = os.path.dirname(compat)
    else:
        out = {}
        for name in ("rocm.yaml", "hardware.yaml"):
            p = os.path.join(compat, name)
            if os.path.isfile(p):
                for k, v in _read(p).items():
                    if k in out:
                        raise ValueError(f"{p}: {k} is also in another compat file")
                    out[k] = v
        sites = _dir(os.path.join(compat, "sites"))
        if sites:
            out.setdefault("clusters", {}).update(sites)
        base = compat
    images = _dir(os.path.join(base, "images"))
    if images:
        out[IMAGES_KEY] = {n: _flatten(images, n) for n in images}
    stacks = _stacks(base, out)
    if stacks:
        out.setdefault(IMAGES_KEY, {}).update(stacks)
    return out


def _image_module():
    """scripts/common/rocm/rocm.py, by its path (scripts/common/rocm is also a directory name)."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rocm", "rocm.py")
    spec = importlib.util.spec_from_file_location("mad_rocm", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GPUS = ("gfx942", "gfx950")


# The Dockerfile a multi-node run of an engine builds (docker/<name>.ubuntu.amd.Dockerfile), and the
# image a recipe without an image of its own runs on (its cards build it).
DI_DOCKERFILE = {"vllm": "vllm_disagg", "sglang": "sglang_disagg"}
DEFAULT_IMAGE = {"vllm_disagg": "wide-ep", "sglang_disagg": "sglang-di"}


def _recipes(I, framework, root):
    """{model: recipe} of a framework's recipe files (rocm.py RECIPES)."""
    import yaml
    out = {}
    for rel in I.RECIPES.get(framework, []):
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            with open(path) as f:
                out.update(yaml.safe_load(f) or {})
    return out


def _stacks(base, catalog):
    """MAD's framework images, in the named-image shape: each release's named images (e.g. wide-ep,
    kimi-k3, vllm-0.34) and each release's image as it ships (<framework>-<rocm>, e.g. vllm-10.0), as
    {base, components on its first GPU, variants: {gpu: {components}}}. The builds are what the
    framework Dockerfile installs (scripts/common/rocm/rocm.py selects them)."""
    I = _image_module()
    out = {}
    for rocm, rel in (catalog.get("releases") or {}).items():
        for fw, fwd in (rel.get("frameworks") or {}).items():
            names = [(f"{fw}-{rocm}", None)] + [(n, n) for n in (fwd.get("images") or {})]
            for name, image in names:
                sel, bases = {}, {}
                for gfx in GPUS:
                    try:
                        s = I.select(catalog, fw, rocm, gfx, image=image)
                    except I.RocmError:
                        continue
                    sel[gfx] = {c: lab for c, (lab, e) in s["components"].items() if e is not None}
                    bases[gfx] = s["base"]
                if sel:
                    first = next(iter(sel))
                    out[name] = {"framework_image": True, "framework": fw, "rocm": str(rocm), "base": bases,
                                 "components": sel[first],
                                 "variants": {g: {"components": c} for g, c in sel.items() if g != first}}
    return out


def image_of_model(framework, model, rocm="7.2", root=None):
    """The image a run of `model` uses on a framework Dockerfile (an engine, vllm or sglang, means its
    disaggregated-serving Dockerfile), from its recipe alone (a plain sbatch run knows only MODEL_NAME):
    the image its recipe names (following `alias`), else the image its framework's DI cards build
    (wide-ep, sglang-di)."""
    framework = DI_DOCKERFILE.get(framework, framework)
    I = _image_module()
    recipes = _recipes(I, framework, root or os.path.dirname(COMPAT))
    seen = set()
    while model in recipes and isinstance(recipes[model], dict) and recipes[model].get("alias") and model not in seen:
        seen.add(model)
        model = recipes[model]["alias"]
    img = (recipes.get(model) or {}).get("image") if isinstance(recipes.get(model), dict) else None
    if isinstance(img, str):
        return img
    return DEFAULT_IMAGE.get(framework, f"{framework}-{rocm}")


def spec_components(spec, arch=None):
    """{component: build key} an image selects (its variants.<arch> laid over it when given)."""
    comps = dict((spec or {}).get("components") or {})
    if arch:
        var = ((spec or {}).get("variants") or {}).get(arch, {}).get("components")
        if var is not None and (spec or {}).get("framework_image"):
            comps = {}                     # a framework image's other GPU: exactly its own builds, not an overlay
        comps.update(var or {})
    return {str(k): str(v) for k, v in comps.items()}


def spec_archs(spec):
    """The GPUs a named spec has its own selection for (its variants), besides its default one."""
    return sorted(((spec or {}).get("variants") or {}))


def selections(spec):
    """Every {component: build key} the spec selects: the default one, then each variant's."""
    return [spec_components(spec)] + [spec_components(spec, a) for a in spec_archs(spec)]


def image_of_card(card, catalog=None):
    """The image a card builds: on a framework Dockerfile, its IMAGE (a named image), else the release's
    image as it ships (<framework>-<rocm>); else the named spec it names ("image_spec":
    "${images.<name>}"), or None."""
    args = card.get("docker_build_arg") or {}
    fw = os.path.basename(card.get("dockerfile") or "")
    I = _image_module()
    if fw in I.DOCKERFILES:
        rocm = args.get("ROCM") or ("10.0" if fw == "vllm" else "7.2")
        if args.get("IMAGE"):
            return args["IMAGE"]
        # The image whose own base the card builds on (its BASE_DOCKER, else the Dockerfile's default).
        base = args.get("BASE_DOCKER") or I.dockerfile_base(I.dockerfile_args(os.path.join(I.MAD, I.DOCKERFILES[fw])), "gfx942")
        try:
            return I.select(I._yaml(I.MATRIX), fw, rocm, "", base=base)["image"] or f"{fw}-{rocm}"
        except I.RocmError:
            return f"{fw}-{rocm}"
    value = card.get("image_spec")
    if isinstance(value, dict):
        value = value.get("extends")
    m = REF.fullmatch(str(value or ""))
    return m.group(1) if m else None


def components_of_card(card, arch=None, catalog=None):
    """MAD_IMAGE_COMPONENTS for a card built from a framework Dockerfile or named spec (name=key,...): the builds its
    image holds on that GPU; None for a card with a hand-written Dockerfile."""
    catalog = catalog if catalog is not None else load(COMPAT)
    name = image_of_card(card)
    spec = (catalog.get(IMAGES_KEY) or {}).get(name) if name else None
    if not spec:
        return None
    return ",".join(f"{k}={v}" for k, v in sorted(spec_components(spec, arch).items())) or None   # by name


def image_of_components(catalog, components, arch=None):
    """The image whose builds an image holds (MAD_IMAGE_COMPONENTS), or None: on `arch`, compared with
    each image's builds on that GPU (an image can hold different builds per GPU). Images that hold the
    same builds name the same image: the first is given."""
    have = dict(p.split("=", 1) for p in (components or "").split(",") if "=" in p)
    for name, spec in (catalog.get(IMAGES_KEY) or {}).items():
        for sel in ([spec_components(spec, arch)] if arch else selections(spec)):
            if sel and all(have.get(k) == v for k, v in sel.items()):
                return name
    return None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["dump"]:
        print(__doc__, file=sys.stderr)
        return 2
    sys.stdout.write(yaml.safe_dump({k: v for k, v in load().items() if k != IMAGES_KEY}, sort_keys=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
