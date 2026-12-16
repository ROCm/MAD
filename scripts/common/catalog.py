#!/usr/bin/env python3
"""The capability catalog, as every MAD tool reads it: one dict from the files in compat/.

    compat/rocm.yaml       software: ROCm releases (each its own file, compat/rocm-<rocm>.yaml) and their images, component builds and each build's
                           capabilities; engines (how a format is asked for), kernels (engines an
                           image's base provides)
    compat/hardware.yaml   formats, accelerators, fabrics, scale-up fabrics, platforms
    compat/sites/*.yaml    example site profiles (one per file: `clusters.<file name>`)
    MAD's images           (docs/images.md) under IMAGES_KEY, as <framework>/<image> (vllm_disagg/kimi-k3,
                           the notation `extends` uses): what scripts/common/rocm/rocm.py resolves each
                           one to on each GPU (`components`, and `variants.<arch>` for its other GPUs)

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
HARDWARE_KEYS = ("formats", "format_families", "accelerators", "fabric_detection", "fabrics",
                 "scale_up_fabrics", "default_platform", "platforms")


def _read(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _dir(path):
    return {f[:-5]: _read(os.path.join(path, f)) for f in sorted(os.listdir(path))
            if f.endswith(".yaml")} if os.path.isdir(path) else {}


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
                # rocm.yaml lists each ROCm release as its own file: read as rocm.py reads it.
                data = _image_module().load_matrix(p) if name == "rocm.yaml" else _read(p)
                for k, v in data.items():
                    if k in out:
                        raise ValueError(f"{p}: {k} is also in another compat file")
                    out[k] = v
        sites = _dir(os.path.join(compat, "sites"))
        if sites:
            out.setdefault("clusters", {}).update(sites)
        base = compat
    images = _images(out)
    if images:
        out[IMAGES_KEY] = images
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
DEFAULT_IMAGE = {"vllm_disagg": "vllm_disagg/wide-ep", "sglang_disagg": "sglang_disagg/sglang-di"}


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


def _images(catalog):
    """MAD's images, as <framework>/<image>: each image compat/rocm.yaml records, as rocm.py resolves it
    on each GPU ({framework, rocm, base: {gpu: base}, components on its first GPU, variants: {gpu:
    {components}}}). One source: what the framework Dockerfile installs is what is listed."""
    I = _image_module()
    out = {}
    for rocm, rel in (catalog.get("releases") or {}).items():
        for fw, fwd in (rel.get("frameworks") or {}).items():
            for image in (fwd.get("images") or {}):
                sel, bases = {}, {}
                for gfx in GPUS:
                    try:
                        s = I.select(catalog, fw, str(rocm), gfx, image=image)
                    except I.RocmError:
                        continue
                    sel[gfx] = {c: lab for c, (lab, e) in s["components"].items() if e is not None}
                    bases[gfx] = s["base"]
                if sel:
                    first = next(iter(sel))
                    out[f"{fw}/{image}"] = {"framework": fw, "rocm": str(rocm), "base": bases, "components": sel[first],
                                            "variants": {g: {"components": c} for g, c in sel.items() if g != first}}
    return out


def image_of_model(framework, model, root=None):
    """The image (<framework>/<image>) a run of `model` uses on a framework Dockerfile (an engine, vllm
    or sglang, means its disaggregated-serving Dockerfile), from its recipe alone (a plain sbatch run
    knows only MODEL_NAME): the image its recipe names (following `alias`), else the image its
    framework's DI cards build (wide-ep, sglang-di)."""
    framework = DI_DOCKERFILE.get(framework, framework)
    I = _image_module()
    recipes = _recipes(I, framework, root or os.path.dirname(COMPAT))
    seen = set()
    while model in recipes and isinstance(recipes[model], dict) and recipes[model].get("alias") and model not in seen:
        seen.add(model)
        model = recipes[model]["alias"]
    img = (recipes.get(model) or {}).get("image") if isinstance(recipes.get(model), dict) else None
    if isinstance(img, str):
        return f"{framework}/{img}"
    return DEFAULT_IMAGE.get(framework)


def spec_components(spec, arch=None):
    """{component: build key} an image selects (its variants.<arch> laid over it when given)."""
    comps = dict((spec or {}).get("components") or {})
    var = ((spec or {}).get("variants") or {}).get(arch, {}).get("components") if arch else None
    if var is not None:
        comps = dict(var)                  # another GPU: exactly its own builds, not an overlay
    return {str(k): str(v) for k, v in comps.items()}


def spec_archs(spec):
    """The GPUs a named spec has its own selection for (its variants), besides its default one."""
    return sorted(((spec or {}).get("variants") or {}))


def selections(spec):
    """Every {component: build key} the spec selects: the default one, then each variant's."""
    return [spec_components(spec)] + [spec_components(spec, a) for a in spec_archs(spec)]


def image_of_card(card, catalog=None):
    """The image (<framework>/<image>) a card builds on a framework Dockerfile, as the build resolves it:
    its IMAGE, else the image whose own base it builds on (its BASE_DOCKER, else the Dockerfile's
    default); None for a card with a Dockerfile of its own."""
    args = card.get("docker_build_arg") or {}
    fw = os.path.basename(card.get("dockerfile") or "")
    I = _image_module()
    if fw not in I.DOCKERFILES:
        return None
    if args.get("IMAGE"):
        return f"{fw}/{args['IMAGE']}"
    base = args.get("BASE_DOCKER") or I.dockerfile_base(I.dockerfile_args(os.path.join(I.MAD, I.DOCKERFILES[fw])), "gfx942")
    matrix = I.load_matrix(I.MATRIX)
    rocm = args.get("ROCM") or I.release_for(matrix, fw, base=base)
    try:
        image = rocm and I.select(matrix, fw, rocm, "", base=base)["image"]
    except I.RocmError:
        image = None
    return f"{fw}/{image}" if image else None


def components_of_card(card, arch=None, catalog=None):
    """MAD_IMAGE_COMPONENTS for a card built from a framework Dockerfile (name=key,...): the builds its
    image holds on that GPU; None for a card with a Dockerfile of its own."""
    return components_of_image(image_of_card(card), arch, catalog)


def components_of_image(name, arch=None, catalog=None):
    """MAD_IMAGE_COMPONENTS of an image (<framework>/<image>): its builds on that GPU (name=key,...), or None."""
    catalog = catalog if catalog is not None else load(COMPAT)
    spec = (catalog.get(IMAGES_KEY) or {}).get(name) if name else None
    if not spec:
        return None
    return ",".join(f"{k}={v}" for k, v in sorted(spec_components(spec, arch).items())) or None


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
