#!/usr/bin/env python3
"""The values a framework Dockerfile builds with, read from compat/rocm.yaml and the models' recipes.

The Dockerfiles (docker/vllm.ubuntu.amd.Dockerfile, docker/sglang.ubuntu.amd.Dockerfile) spell out
every command; this only decides what those commands install. It runs once, early in the build, and
writes plain shell variables (/opt/mad/rocm.env) that the steps read: <PREFIX>_REPO and
<PREFIX>_COMMIT for a source build, <PREFIX>_URL for a wheel or archive, <PREFIX>_REQUIREMENT for a
pip requirement, and <PREFIX>_<KEY> for each `env` value of the build. A component left out has
none of them, and its step keeps what the base ships. Nobody runs this to build or launch anything
(docs/images.md).

Which build of each component, highest first:
  1. a build argument (MORI=, AITER=, VLLM=, ...): a build key from compat/rocm.yaml components,
     git+<repo>@<commit>, a URL (a wheel), a pip requirement, or `none`;
  2. the model's recipe (models.yaml `image:`), when MODEL names one;
  3. the release's block for this GPU, then its defaults (compat/rocm.yaml releases.<rocm>.frameworks).

  rocm.py resolve --framework F --rocm R [--gfx G] [--model M] [--target T] [--base IMAGE]
                  [--set PREFIX=VALUE ...] [--recipes MODELS_YAML ...] --out DIR
                                  (in the build) write DIR/rocm.env, DIR/pip-constraints.txt, DIR/checks.sh
  rocm.py check                   (offline) the Dockerfiles, cards, recipes, releases and verified list agree
"""
import argparse
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAD = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MATRIX = os.path.join(MAD, "compat", "rocm.yaml")
# The recipes a framework's models are in (their `image:` blocks): one file or several.
RECIPES = {"vllm": ["scripts/vllm_dissag/models.yaml"],
           "sglang": ["scripts/sglang/models.yaml", "scripts/sglang_disagg/models.yaml"]}
DOCKERFILES = {"vllm": "docker/vllm.ubuntu.amd.Dockerfile", "sglang": "docker/sglang.ubuntu.amd.Dockerfile"}
TARGETS = {"vllm": ("vllm",), "sglang": ("sglang",)}
GPUS = ("gfx942", "gfx950")

# What each Dockerfile has a step for: the component, its build argument (the prefix of its
# variables), and the kinds of build its step installs. A build of another kind, or a component
# with no step, is refused: no step would install it.
COMPONENTS = {
    "vllm": {
        "mori": ("MORI", ("source",)),
        "amd-aiter": ("AITER", ("source", "url")),
        "flydsl": ("FLYDSL", ("requirement", "url")),
        "vllm": ("VLLM", ("source", "url")),
    },
    "sglang": {
        "typer": ("TYPER", ("requirement", "url")),
        "pytorch-fid": ("PYTORCH_FID", ("requirement", "url")),
        "pillow": ("PILLOW", ("requirement", "url")),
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


def load_recipes(paths):
    """The recipes of several files as one dict; a model in two files is an error."""
    out = {}
    for path in paths:
        for name, r in (_yaml(path) if os.path.isfile(path) else {}).items():
            if name in out and not name.startswith("_"):
                raise RocmError(f"model {name!r} is in two recipe files ({path})")
            out[name] = r
    return out


def model_image(recipes, model):
    if not model:
        return {}
    if model not in recipes:
        raise RocmError(f"model {model!r} is not in the recipes (models.yaml)")
    return (recipes[model] or {}).get("image") or {}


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


def select(matrix, recipes, framework, rocm, gfx, model=None, target=None, base=None, overrides=None):
    """{component: (label, entry or None)}, the extras, and whether a run verified this selection."""
    table = COMPONENTS[framework]
    fw = defaults(matrix, framework, rocm)
    per_gpu = fw.get(gfx) or {}      # what the release builds differently on this GPU (optional)
    img = model_image(recipes, model)
    comps = matrix.get("components") or {}
    chosen, notes = {}, []
    for comp, key in {**(fw.get("components") or {}), **(per_gpu.get("components") or {}),
                      **(img.get("components") or {})}.items():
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
    base_spec = img.get("base") or per_gpu.get("base") or fw["base"]
    needs = sorted(c for c, (_, e) in chosen.items() if e is not None and e.get("source"))
    if not gfx and (needs or isinstance(base_spec, dict)):
        raise RocmError("set MAD_SYSTEM_GPU_ARCHITECTURE (--build-arg): "
                        + (f"{', '.join(needs)} build{'s' if len(needs) > 1 else ''} from source for one GPU"
                           if needs else "the base image differs per GPU")
                        + ", and an image built for the wrong one fails at run time")
    want = base_for(base_spec, gfx)
    if base and base != want:
        notes.append(f"base {base} (release/model base: {want})")
    verified = None
    if not notes:
        for v in matrix.get("verified") or []:
            # An entry without `gfx` covers the combination on any GPU; one with `base` covers it on
            # that base only (a new base is not verified until a run on it passes).
            if (str(v.get("rocm")), v.get("framework"), v.get("target"), v.get("model")) == \
                    (str(rocm), framework, target, model or None) and v.get("gfx") in (None, gfx) \
                    and v.get("base") in (None, base or want):
                verified = v
                break
    # pip constraints, build env and checks add up: the release's, its GPU's, then the model's.
    extras = {"pip_constraints": [], "build_env": {}, "checks": []}
    for layer in (fw, per_gpu, img):
        extras["pip_constraints"] += [c for c in layer.get("pip_constraints") or [] if c not in extras["pip_constraints"]]
        extras["build_env"].update(layer.get("build_env") or {})
        extras["checks"] += list(layer.get("checks") or [])
    return {"framework": framework, "rocm": str(rocm), "gfx": gfx, "model": model or None, "target": target,
            "base": base or want, "components": chosen, "extras": extras, "overridden": notes,
            "verified": verified}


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
            out.append((f"{prefix}_REQUIREMENT", entry["requirement"]))
        out += [(f"{prefix}_{k}", str(v)) for k, v in (entry.get("env") or {}).items()]
    return out + [(k, str(v)) for k, v in sel["extras"]["build_env"].items()]


def status(sel):
    if sel["verified"]:
        return f"VERIFIED: {sel['verified'].get('evidence')}"
    return ("NOT VERIFIED: no run in compat/rocm.yaml `verified` covers this selection"
            + (" (" + "; ".join(sel["overridden"]) + ")" if sel["overridden"] else ""))


def env_text(sel):
    head = [f"# {sel['framework']} {sel['target'] or ''} on ROCm {sel['rocm']} for {sel['gfx'] or 'any GPU'}"
            + (f", MODEL={sel['model']}" if sel["model"] else ""),
            f"# base {sel['base']}", f"# {status(sel)}"]
    return "\n".join(head + [f"export {k}={shlex.quote(v)}" for k, v in variables(sel)]) + "\n"


def write(sel, out):
    os.makedirs(out, exist_ok=True)
    x = sel["extras"]
    files = {"rocm.env": env_text(sel),
             "pip-constraints.txt": "".join(f"{c}\n" for c in x["pip_constraints"]),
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


def check(matrix, root=MAD):
    problems = []
    comps = matrix.get("components") or {}
    recipes = {fw: load_recipes([os.path.join(root, p) for p in ps]) for fw, ps in RECIPES.items()}

    def builds_ok(where, fw, mapping):
        for comp, key in (mapping or {}).items():
            if comp not in COMPONENTS[fw]:
                problems.append(f"{where}: {comp}: the {fw} Dockerfile has no step for it")
            elif key is not None and key not in (comps.get(comp) or {}):
                problems.append(f"{where}: {comp} {key} is not a build in compat/rocm.yaml components")
            elif key is not None and kind(comps[comp][key]) not in COMPONENTS[fw][comp][1]:
                problems.append(f"{where}: {comp} {key} is a {kind(comps[comp][key])} build; the {fw} "
                                f"Dockerfile's step installs {' or '.join(COMPONENTS[fw][comp][1])}")

    def pinned(where, base):
        if isinstance(base, dict):
            problems.append(f"{where}: one base, not one per GPU: a framework Dockerfile takes one "
                            f"BASE_DOCKER (a different base is a different image)")
        elif base and "@sha256:" not in str(base):
            problems.append(f"{where}: base {base} is not pinned by digest (@sha256:...)")

    for comp, builds in comps.items():
        for key, entry in builds.items():
            if (entry.get("source") or {}).get("patches"):
                problems.append(f"{comp} {key}: has patches; MAD holds no patch files (build from the commit)")
    for rocm, rel in (matrix.get("releases") or {}).items():
        for fw, d in (rel.get("frameworks") or {}).items():
            if fw not in RECIPES:
                problems.append(f"release {rocm}: unknown framework {fw}")
                continue
            if not d.get("base"):
                problems.append(f"release {rocm} {fw}: no base")
            pinned(f"release {rocm} {fw}", d.get("base"))
            builds_ok(f"release {rocm} {fw}", fw, d.get("components"))
            for gfx, per in d.items():
                if gfx.startswith("gfx"):
                    builds_ok(f"release {rocm} {fw} {gfx}", fw, (per or {}).get("components"))
                    pinned(f"release {rocm} {fw} {gfx}", (per or {}).get("base"))
    for fw, rec in recipes.items():
        for model, r in rec.items():
            if isinstance(r, dict) and r.get("image") and not model.startswith("_"):
                builds_ok(f"{fw} recipe {model}", fw, r["image"].get("components"))
                pinned(f"{fw} recipe {model}", r["image"].get("base"))
    # The Dockerfiles' default bases are their release's (the build uses them when no card or user
    # passes one), and each declares a build argument per component.
    for fw, path in DOCKERFILES.items():
        args = dockerfile_args(os.path.join(root, path))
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
            given = args.get("BASE_DOCKER")
            if given != want:
                problems.append(f"{path}: default base for {gfx} is {given}; compat/rocm.yaml release "
                                f"{rocm} says {want}")
        for comp, (prefix, _) in COMPONENTS[fw].items():
            if prefix not in args:
                problems.append(f"{path}: no build argument {prefix} (for {comp})")
    for v in matrix.get("verified") or []:
        fw = v.get("framework")
        if fw not in TARGETS or v.get("target") not in TARGETS[fw]:
            problems.append(f"verified {v}: unknown framework or target")
        elif v.get("model") and v["model"] not in recipes[fw]:
            problems.append(f"verified {v}: model {v['model']} is not in {', '.join(RECIPES[fw])}")
    for path, card in cards(root):
        fw = os.path.basename(card.get("dockerfile") or "")
        if fw not in TARGETS:
            continue
        where = f"{path}: {card.get('name')}"
        args = card.get("docker_build_arg") or {}
        if card.get("dockercontext") != ".":
            problems.append(f"{where}: needs \"dockercontext\": \".\" (the build reads compat/ and the recipes)")
        if args.get("TARGET") not in TARGETS[fw]:
            problems.append(f"{where}: docker_build_arg TARGET must be one of {', '.join(TARGETS[fw])}")
        # MODEL names the recipe whose `image:` block the card's image uses: its own, or one with the
        # same block (the Kimi-K3 recipes share one image, so their cards share one MODEL and one image).
        name = (card.get("env_vars") or {}).get("MODEL_NAME")
        own = model_image(recipes[fw], name) if name in recipes[fw] else {}
        model = args.get("MODEL")
        if own and (model not in recipes[fw] or model_image(recipes[fw], model) != own):
            same = sorted(m for m, r in recipes[fw].items() if not m.startswith("_") and isinstance(r, dict)
                          and r.get("image") == own)
            problems.append(f"{where}: {name}'s recipe overrides the image; set docker_build_arg MODEL to "
                            f"{same[0]} (the recipe with that image block)")
        try:
            img = model_image(recipes[fw], model)
            fwd = defaults(matrix, fw, args.get("ROCM", dockerfile_args(os.path.join(root, DOCKERFILES[fw])).get("ROCM") or "10.0"))
        except RocmError as e:
            problems.append(f"{where}: {e}")
            continue
        base = img.get("base") or fwd["base"]
        skips = card.get("skip_gpu_arch") or []
        skips = {s.strip() for s in (skips.split(",") if isinstance(skips, str) else skips)}
        for gfx in GPUS:
            if gfx in skips:
                continue
            try:
                want = base_for(base, gfx)
            except RocmError:
                problems.append(f"{where}: no base for {gfx}; the card must skip it (skip_gpu_arch)")
                continue
            given = args.get("BASE_DOCKER")
            if given and given != want:
                problems.append(f"{where}: base for {gfx} is {given}; the release/model base is {want}")
            if not given and want != base_for(fwd["base"], gfx):
                problems.append(f"{where}: the model's base differs from the release's; set docker_build_arg BASE_DOCKER={want}")
    return problems


# -------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("resolve")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--recipes", action="append", default=[], help="a recipe file (models.yaml); repeat for several")
    s.add_argument("--framework", required=True, choices=sorted(COMPONENTS))
    s.add_argument("--rocm", required=True)
    s.add_argument("--gfx", default="")
    s.add_argument("--model", default="")
    s.add_argument("--target", default="")
    s.add_argument("--base", default="")
    s.add_argument("--set", action="append", default=[], metavar="PREFIX=VALUE")
    s.add_argument("--out", required=True)
    s = sub.add_parser("check")
    s.add_argument("--matrix", default=MATRIX)
    a = p.parse_args(argv)
    try:
        if a.cmd == "resolve":
            overrides = dict(x.split("=", 1) for x in a.set)
            sel = select(_yaml(a.matrix), load_recipes(a.recipes), a.framework, a.rocm, a.gfx, a.model or None,
                         a.target or None, a.base or None, overrides)
            write(sel, a.out)
            print(env_text(sel), end="")
        elif a.cmd == "check":
            problems = check(_yaml(a.matrix))
            for line in problems:
                print(f"rocm.py check: {line}", file=sys.stderr)
            if problems:
                return 1
            print("rocm.py check: Dockerfiles, releases, recipes, cards and the verified list agree")
    except RocmError as e:
        print(f"rocm.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
