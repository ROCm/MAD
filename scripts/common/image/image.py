#!/usr/bin/env python3
"""What MAD's framework images hold, read from compat/rocm.yaml and the models' recipes.

The framework Dockerfiles (docker/vllm.ubuntu.amd.Dockerfile, docker/sglang.ubuntu.amd.Dockerfile)
run this during the build; nobody needs to run it to build or launch anything (docs/images.md).

Which build of each component an image installs, highest first:
  1. a build argument (MORI=, AITER=, VLLM=, ...): a build key from compat/rocm.yaml components, a
     wheel URL, git+<repo>@<commit> (that component's build steps, from another commit), a pip
     requirement, or `none`;
  2. the model's recipe (models.yaml, `image:`), when MODEL names one;
  3. the release's defaults for the framework (compat/rocm.yaml releases.<rocm>.frameworks.<name>).

  image.py select --framework F --rocm R --gfx G [--model M] [--target T] [--base IMAGE]
                  [--set component=value ...] --recipes MODELS_YAML --out DIR
                                  (in the build) write DIR/install, DIR/components/<c>.sh, DIR/env.sh,
                                  DIR/pip-constraints.txt, DIR/packages.txt, DIR/checks, DIR/plan.json
  image.py record DIR             (in the build) write /opt/mad/image.json: the selection, the versions
                                  really installed, and the image's features
  image.py check                  (offline) the cards, recipes, releases and verified list agree
"""
import argparse
import json
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAD = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MATRIX = os.path.join(MAD, "compat", "rocm.yaml")
RECIPES = {"vllm": "scripts/vllm_dissag/models.yaml", "sglang": "scripts/sglang_disagg/models.yaml"}
TARGETS = {"vllm": ("vllm", "vllm-di"), "sglang": ("sglang", "sglang-di")}
RECORD = "/opt/mad/image.json"


class ImageError(ValueError):
    pass


def _yaml(path):
    import yaml   # imported here: `record` runs in images that may not have PyYAML
    with open(path) as f:
        return yaml.safe_load(f) or {}


def fill(text, gfx):
    return str(text).replace("{gpu_arch}", gfx or "all")


def base_for(base, gfx):
    """A base given once for every GPU, or one per GPU."""
    if isinstance(base, dict):
        if gfx not in base:
            raise ImageError(f"no base image for {gfx} (has: {', '.join(base)})")
        return base[gfx]
    return base


# ------------------------------------------------------------------------------------- selection
def defaults(matrix, framework, rocm):
    rel = (matrix.get("releases") or {}).get(str(rocm))
    if rel is None:
        raise ImageError(f"ROCm release {rocm!r} is not in compat/rocm.yaml "
                         f"(have: {', '.join(str(r) for r in matrix.get('releases') or {})})")
    fw = (rel.get("frameworks") or {}).get(framework)
    if fw is None:
        have = [r for r, v in (matrix.get("releases") or {}).items() if framework in (v.get("frameworks") or {})]
        raise ImageError(f"release {rocm} has no {framework} defaults (releases with {framework}: "
                         f"{', '.join(str(h) for h in have) or 'none'})")
    return fw


def model_image(recipes, model):
    if not model:
        return {}
    if model not in recipes:
        raise ImageError(f"model {model!r} is not in the recipes (models.yaml)")
    return (recipes[model] or {}).get("image") or {}


def _override(matrix, comp, value, current):
    """A build argument's value as a build entry (and a label for it)."""
    value = value.strip()
    builds = (matrix.get("components") or {}).get(comp) or {}
    if value.lower() == "none":
        return None, "none"
    if value in builds:
        return builds[value], value
    if value.startswith("git+") and "@" in value[4:]:
        repo, commit = value[4:].rsplit("@", 1)
        # The selected build's steps when it is a source build, else those of a source build of the
        # component in compat/rocm.yaml.
        model_entry = current if (current or {}).get("source") else next(
            (e for e in builds.values() if e.get("source")), None)
        if not model_entry:
            raise ImageError(f"{comp}={value}: git+<repo>@<commit> needs source build steps for {comp}, "
                             f"and compat/rocm.yaml has no source build of it")
        entry = json.loads(json.dumps(model_entry))
        entry["source"]["repo"], entry["source"]["commit"] = repo, commit
        return entry, value
    if value.startswith(("http://", "https://")):
        return {"url": value}, value
    return {"run": [f"pip install {shlex.quote(value)}"]}, value


def select(matrix, recipes, framework, rocm, gfx, model=None, target=None, base=None, overrides=None, named=()):
    """The image's selection: base, {component: (build label, entry)}, extras, and whether verified."""
    if not gfx:
        raise ImageError("set MAD_SYSTEM_GPU_ARCHITECTURE (--build-arg): an image is built for one GPU, "
                         "and an image built for the wrong one fails at run time")
    fw = defaults(matrix, framework, rocm)
    per_gpu = fw.get(gfx) or {}      # what the release builds differently on this GPU (optional)
    img = model_image(recipes, model)
    comps = matrix.get("components") or {}
    chosen, notes = {}, []
    for comp, key in {**(fw.get("components") or {}), **(per_gpu.get("components") or {}),
                      **(img.get("components") or {})}.items():
        if key is None:
            chosen[comp] = ("none", None)
            continue
        if key not in (comps.get(comp) or {}):
            raise ImageError(f"{comp} {key} is not a build in compat/rocm.yaml components")
        chosen[comp] = (key, comps[comp][key])
    given = {c: v for c, v in (overrides or {}).items() if v and v.strip()}
    for comp, value in given.items():
        entry, label = _override(matrix, comp, value, (chosen.get(comp) or (None, None))[1])
        chosen[comp] = (label, entry)
        notes.append(f"{comp}={label} (build argument)")
    for comp, (label, entry) in list(chosen.items()):
        if entry and entry.get("gpu_arch") and gfx not in entry["gpu_arch"]:
            chosen[comp] = (f"{label} (not on {gfx})", None)
        if entry and (entry.get("source") or {}).get("patches"):
            raise ImageError(f"{comp} {label}: MAD holds no patch files; build from the commit that carries the change")
    want = base_for(img.get("base") or per_gpu.get("base") or fw["base"], gfx)
    if base and base != want:
        notes.append(f"base {base} (release/model base: {want})")
    verified = None
    if not notes:
        for v in matrix.get("verified") or []:
            if (str(v.get("rocm")), v.get("framework"), v.get("target"), v.get("gfx"), v.get("model")) == \
                    (str(rocm), framework, target, gfx, model or None):
                verified = v
                break
    # pip constraints, build env and checks add up: the release's, its GPU's, then the model's.
    extras = {"pip_constraints": [], "build_env": {}, "checks": []}
    for layer in (fw, per_gpu, img):
        extras["pip_constraints"] += [c for c in layer.get("pip_constraints") or [] if c not in extras["pip_constraints"]]
        extras["build_env"].update(layer.get("build_env") or {})
        extras["checks"] += list(layer.get("checks") or [])
    return {"framework": framework, "rocm": str(rocm), "gfx": gfx, "model": model or None, "target": target,
            "base": base or want, "components": chosen, "img": extras, "overridden": notes, "verified": verified,
            "named": tuple(named)}


# ------------------------------------------------------------------------------------- the files
def _source_lines(comp, entry, gfx):
    """Clone and build the way madengine does, so the same entry gives the same result either way."""
    src = entry["source"]
    path = src.get("path") or f"/opt/mad/src/{comp}"
    commit, repo = shlex.quote(str(src["commit"])), shlex.quote(src["repo"])
    # A commit on no branch (a PR head, a deleted branch) is not in a clone: fetch it by its hash.
    checkout = (f"git -C {path} checkout --detach {commit} 2>/dev/null || "
                f"{{ git -C {path} fetch -q origin {commit} && git -C {path} checkout --detach FETCH_HEAD; }}")
    if src.get("sparse"):
        cones = " ".join(shlex.quote(d) for d in src["sparse"])
        lines = [f"rm -rf {path}", f"git clone --no-checkout --filter=blob:none {repo} {path}",
                 f"git -C {path} sparse-checkout set --cone {cones}", checkout]
    else:
        lines = [f"rm -rf {path}", f"git clone {repo} {path}", checkout]
    for pick in src.get("cherry_pick") or []:
        lines.append(f"git -C {path} -c user.name=mad -c user.email=mad@localhost cherry-pick {shlex.quote(pick)}")
    if src.get("submodules", not src.get("sparse")):
        lines.append(f"git -C {path} submodule update --init --recursive")
    lines.append(f"cd {path}")
    return lines + [fill(s, gfx) for s in src.get("steps") or []]


def _wheel_lines(matrix, entry, gfx, no_deps=False):
    pip = "pip install --no-cache-dir" + (" --no-deps" if no_deps else "")
    if entry.get("url"):
        url = fill(entry["url"], gfx)
        if entry.get("sha256"):
            fname = shlex.quote("/tmp/" + url.rsplit("/", 1)[-1])
            return [f"wget -q -O {fname} {shlex.quote(url)}",
                    f"echo {shlex.quote(entry['sha256'])}'  '{fname} | sha256sum -c -",
                    f"{pip} {fname}", f"rm -f {fname}"]
        return [f"{pip} {shlex.quote(url)}"]
    index = (matrix.get("indexes") or {})[entry["index"]]
    return [f"{pip} --pre --extra-index-url {shlex.quote(index)} {shlex.quote(fill(entry['requirement'], gfx))}"]


def install_lines(matrix, comp, entry, gfx):
    pys = [str(p) for p in entry.get("python") or []]
    lines = []
    if pys:
        lines.append(f"python3 -c 'import sys; v=\"%d.%d\" % sys.version_info[:2]; assert v in {json.dumps(pys)}, "
                     f"\"this build needs python {' or '.join(pys)}; the base has \" + v'")
    lines += [f"export {k}={shlex.quote(fill(v, gfx))}" for k, v in (entry.get("env") or {}).items()]
    if entry.get("source"):
        return lines + _source_lines(comp, entry, gfx)
    if entry.get("run"):
        return lines + [fill(s, gfx) for s in entry["run"]]
    excluded = [e["name"] for e in entry.get("exclude") or []]
    lines += _wheel_lines(matrix, entry, gfx, no_deps=bool(excluded))
    if excluded:   # the wheel went in without its dependencies: add them, less the excluded ones
        lines += [f"python3 /opt/mad/image.py deps {shlex.quote(comp)} --exclude "
                  + " ".join(shlex.quote(e) for e in excluded) + " > /tmp/mad-deps.txt",
                  "pip install --no-cache-dir -r /tmp/mad-deps.txt", "rm -f /tmp/mad-deps.txt"]
    return lines


def write(matrix, sel, out):
    """The build's files: one script per selected component, run by `install <component>`."""
    gfx = sel["gfx"]
    os.makedirs(os.path.join(out, "components"), exist_ok=True)
    head = ["#!/bin/bash", "set -eo pipefail", '. "$(dirname "$0")/../env.sh"']
    packages = []
    for comp, (label, entry) in sel["components"].items():
        if entry is None:
            continue
        packages += entry.get("system_packages") or []
        body = head + [f"# {comp} {label}", "(", *[f"  {l}" for l in install_lines(matrix, comp, entry, gfx)], ")"]
        with open(os.path.join(out, "components", f"{comp}.sh"), "w") as f:
            f.write("\n".join(body) + "\n")
    img = sel["img"]
    files = {
        "env.sh": "".join(f"export {k}={shlex.quote(fill(v, gfx))}\n" for k, v in (img.get("build_env") or {}).items()),
        "pip-constraints.txt": "".join(f"{c}\n" for c in img.get("pip_constraints") or []),
        "packages.txt": " ".join(dict.fromkeys(packages)) + "\n",
        "checks": "#!/bin/bash\nset -eo pipefail\n" + "".join(f"{fill(c, gfx)}\n" for c in img.get("checks") or []),
        "install": ("#!/bin/bash\n# install COMPONENT: its build, as compat/rocm.yaml and the model's recipe select it.\n"
                    "# install --extras: the selected components no step of the Dockerfile names (a model's own\n"
                    "# extra builds), in the order selected.\n"
                    'set -e; d="$(dirname "$0")"\n'
                    'one() { if [ -f "$d/components/$1.sh" ]; then echo "== $1"; bash "$d/components/$1.sh"; '
                    'else echo "== $1: not selected; the base\'s stays"; fi; }\n'
                    'if [ "$1" = "--extras" ]; then for c in $(cat "$d/extras"); do one "$c"; done; else one "$1"; fi\n'),
        "extras": "".join(f"{c}\n" for c, (_, e) in sel["components"].items()
                          if e is not None and c not in (sel.get("named") or ())),
        "plan.json": json.dumps(plan(matrix, sel), indent=2) + "\n",
    }
    for name, text in files.items():
        with open(os.path.join(out, name), "w") as f:
            f.write(text)


def plan(matrix, sel):
    comps = {}
    for comp, (label, entry) in sel["components"].items():
        src = (entry or {}).get("source") or {}
        comps[comp] = {"build": label, **({"source": f"{src['repo']}@{src['commit']}"} if src else {})}
    rules = matrix.get("features") or {}
    builds = {f"{c} {lab}" for c, (lab, e) in sel["components"].items() if e is not None}
    return {k: sel[k] for k in ("framework", "rocm", "gfx", "model", "target", "base", "overridden")} | {
        "components": comps, "verified": sel["verified"],
        "features": sorted(f for f, r in rules.items() if builds & set(r.get("builds") or [])),
        "feature_rules": {f: r for f, r in rules.items() if r.get("min")}}


def summary(sel):
    lines = [f"{sel['framework']} on ROCm {sel['rocm']} for {sel['gfx']}"
             + (f", model {sel['model']}" if sel["model"] else "") + f": base {sel['base']}"]
    for comp, (label, entry) in sel["components"].items():
        lines.append(f"  {comp:12} {label}" + ("" if entry is not None else " (left out)"))
    if sel["verified"]:
        lines.append(f"verified: {sel['verified'].get('evidence')}")
    else:
        lines.append("NOT VERIFIED: no run in compat/rocm.yaml `verified` covers this selection"
                     + (" (" + "; ".join(sel["overridden"]) + ")" if sel["overridden"] else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- in the image
def _version(text):
    try:
        from packaging.version import Version
        return Version(text)
    except Exception:
        return None


def record(directory, out=RECORD):
    """The selection, what is really installed, and the features (rules re-checked on real versions)."""
    from importlib import metadata
    with open(os.path.join(directory, "plan.json")) as f:
        rec = json.load(f)
    pkgs = {}
    for dist in metadata.distributions():
        n = dist.metadata.get("Name")
        if n:
            pkgs[n.lower().replace("_", "-")] = dist.version

    def installed(name):
        for cand in (name, f"amd-{name}"):
            v = pkgs.get(cand.lower().replace("_", "-"))
            if v:
                return v
        return None

    feats = set(rec["features"])
    for feat, rule in (rec.pop("feature_rules", None) or {}).items():
        for comp, minimum in rule["min"].items():
            have, want = _version(installed(comp) or ""), _version(str(minimum))
            if have is not None and want is not None and have >= want:
                feats.add(feat)
    rec["features"] = sorted(feats)
    rec["installed"] = {c: installed(c) for c in rec["components"]}
    rec["python"] = "%d.%d.%d" % sys.version_info[:3]
    try:
        with open("/opt/rocm/.info/version") as f:
            rec["rocm_version"] = f.read().strip()
    except OSError:
        pass
    rec["packages"] = dict(sorted(pkgs.items()))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"{rec['framework']} image: features {' '.join(rec['features']) or '-'}")


def deps(dist, exclude=()):
    """An installed distribution's declared requirements, less `exclude`."""
    from importlib import metadata
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    drop = {canonicalize_name(e) for e in exclude}
    out = []
    for text in metadata.requires(dist) or []:
        req = Requirement(text)
        if canonicalize_name(req.name) in drop or (req.marker is not None and not req.marker.evaluate({"extra": ""})):
            continue
        out.append(str(req))
    return out


# ------------------------------------------------------------------------------------- offline check
def cards(root=MAD):
    for dirpath, _, files in sorted(os.walk(os.path.join(root, "scripts"))):
        if "models.json" in files:
            path = os.path.join(dirpath, "models.json")
            with open(path) as f:
                for card in json.load(f):
                    yield os.path.relpath(path, root), card


def check(matrix, root=MAD):
    problems = []
    comps = matrix.get("components") or {}
    recipes = {fw: _yaml(os.path.join(root, p)) for fw, p in RECIPES.items()}

    def builds_exist(where, mapping):
        for comp, key in (mapping or {}).items():
            if key is not None and key not in (comps.get(comp) or {}):
                problems.append(f"{where}: {comp} {key} is not a build in compat/rocm.yaml components")

    for comp, builds in comps.items():
        for key, entry in builds.items():
            if (entry.get("source") or {}).get("patches"):
                problems.append(f"{comp} {key}: has patches; MAD holds no patch files (build from the commit)")
    for rocm, rel in (matrix.get("releases") or {}).items():
        for fw, d in (rel.get("frameworks") or {}).items():
            if fw not in RECIPES:
                problems.append(f"release {rocm}: unknown framework {fw}")
            if not d.get("base"):
                problems.append(f"release {rocm} {fw}: no base")
            builds_exist(f"release {rocm} {fw}", d.get("components"))
            for gfx, per in d.items():
                if gfx.startswith("gfx"):
                    builds_exist(f"release {rocm} {fw} {gfx}", (per or {}).get("components"))
    for fw, rec in recipes.items():
        for model, r in rec.items():
            if isinstance(r, dict) and r.get("image") and not model.startswith("_"):
                builds_exist(f"{RECIPES[fw]} {model}", r["image"].get("components"))
    for v in matrix.get("verified") or []:
        fw = v.get("framework")
        if fw not in TARGETS or v.get("target") not in TARGETS[fw]:
            problems.append(f"verified {v}: unknown framework or target")
        elif v.get("model") and v["model"] not in recipes[fw]:
            problems.append(f"verified {v}: model {v['model']} is not in {RECIPES[fw]}")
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
            fwd = defaults(matrix, fw, args.get("ROCM", "7.2"))
        except ImageError as e:
            problems.append(f"{where}: {e}")
            continue
        base = img.get("base") or fwd["base"]
        skips = card.get("skip_gpu_arch") or []
        skips = {s.strip() for s in (skips.split(",") if isinstance(skips, str) else skips)}
        for gfx in ("gfx942", "gfx950"):
            if gfx in skips:
                continue
            try:
                want = base_for(base, gfx)
            except ImageError:
                problems.append(f"{where}: no base for {gfx}; the card must skip it (skip_gpu_arch)")
                continue
            given = args.get(f"BASE_IMAGE_{gfx.upper()}") or args.get("BASE_IMAGE")
            if given and given != want:
                problems.append(f"{where}: base for {gfx} is {given}; the release/model base is {want}")
            if not given and want != base_for(fwd["base"], gfx):
                problems.append(f"{where}: the model's base differs from the release's; set docker_build_arg BASE_IMAGE={want}")
    return problems


# -------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--matrix", default=MATRIX)
    s.add_argument("--recipes", required=True)
    s.add_argument("--framework", required=True, choices=sorted(TARGETS))
    s.add_argument("--rocm", required=True)
    s.add_argument("--gfx", default="")
    s.add_argument("--model", default="")
    s.add_argument("--target", default="")
    s.add_argument("--base", default="")
    s.add_argument("--set", action="append", default=[], metavar="COMPONENT=VALUE")
    s.add_argument("--named", default="", help="the components the Dockerfile's own steps install, comma-separated")
    s.add_argument("--out", required=True)
    s = sub.add_parser("record")
    s.add_argument("dir")
    s = sub.add_parser("deps")
    s.add_argument("dist")
    s.add_argument("--exclude", nargs="*", default=[])
    s = sub.add_parser("check")
    s.add_argument("--matrix", default=MATRIX)
    a = p.parse_args(argv)
    try:
        if a.cmd == "select":
            overrides = dict(x.split("=", 1) for x in a.set)
            sel = select(_yaml(a.matrix), _yaml(a.recipes), a.framework, a.rocm, a.gfx, a.model or None,
                         a.target or None, a.base or None, overrides,
                         tuple(n for n in a.named.split(",") if n))
            write(_yaml(a.matrix), sel, a.out)
            print(summary(sel))
        elif a.cmd == "record":
            record(a.dir)
        elif a.cmd == "deps":
            print("\n".join(deps(a.dist, a.exclude)))
        elif a.cmd == "check":
            problems = check(_yaml(a.matrix))
            for line in problems:
                print(f"image.py check: {line}", file=sys.stderr)
            if problems:
                return 1
            print("image.py check: releases, recipes, cards and the verified list agree")
    except ImageError as e:
        print(f"image.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
