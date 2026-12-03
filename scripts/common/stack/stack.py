#!/usr/bin/env python3
"""Stacks: what MAD's images are, read from compat/stacks/<name>.yaml and the builds in compat/rocm.yaml.
No madengine needed.

One generic Dockerfile (docker/mad_stack.ubuntu.amd.Dockerfile) builds every stack: a card gives it
the workload's base image (BASE_DOCKER) and a stack name (MAD_STACK); inside the build this script
turns the stack into plain shell scripts (/opt/mad/stack/*.sh, kept in the image so anyone can read
exactly what was installed and how). Users never need to run it: `docker build` (or madengine) does.

For people:
  stack.py show STACK [--arch A]      what the stack is: base, each build (wheel / source / steps), deltas, features
  stack.py docker STACK [--arch A]    the plain `docker build` command for it
  stack.py ledger                     every delta: where it lives, why, the upstream PR, what retires it
  stack.py check                      the matrix, the stacks and the cards that use them are consistent
  stack.py drift [STACK ...] [--json] [--fail]
                                      (online) how far each stack with an `upstream:` recipe has drifted:
                                      the recipe since the commit it follows, the components it pins
                                      against ours, and whether each delta's upstream PR has merged

For the launchers and the Dockerfile:
  stack.py features STACK             the stack's features, space-separated
  stack.py resolve STACK [--arch A] --out DIR [--base IMAGE]
                                      write DIR/{env,setup,packages,install,finish}.sh and plan.json
  stack.py record DIR                 (in the image) write /opt/mad/stack.json: the plan plus the versions installed
  stack.py deps DIST --exclude X ...  (in the image) a wheel's declared requirements, less the excluded ones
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
DOCKERFILE = "docker/mad_stack.ubuntu.amd.Dockerfile"
GENERIC = "mad_stack"   # a card's "dockerfile" ends in this name when it uses the generic Dockerfile
# Always installed before anything else (what source builds and checks need), as madengine does.
BASE_PACKAGES = ["ca-certificates", "curl", "git", "jq", "wget", "libatomic1", "libgomp1"]
STACK_JSON = "/opt/mad/stack.json"
BUILD_INFO = "/opt/mad/build_info.json"   # the same record, where madengine's build manifest reads it


class StackError(ValueError):
    pass


def load(path=MATRIX):
    """compat/rocm.yaml (the builds, deltas, features) with every stack from compat/stacks/<name>.yaml
    next to it; the file name is the stack's name. Problems (a stack defined twice) are kept in
    `_problems` for `check`."""
    import glob
    import yaml   # imported here: `record` runs inside images that may not have PyYAML
    with open(path) as f:
        matrix = yaml.safe_load(f) or {}
    inline = matrix.get("stacks") or {}
    stacks, files, problems = dict(inline), {}, []
    if inline:
        problems.append(f"{os.path.basename(path)}: stacks belong in compat/stacks/<name>.yaml, one file each "
                        f"(found: {', '.join(inline)})")
    for fpath in sorted(glob.glob(os.path.join(os.path.dirname(path), "stacks", "*.yaml"))):
        name = os.path.splitext(os.path.basename(fpath))[0]
        with open(fpath) as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            problems.append(f"compat/stacks/{name}.yaml: not a mapping of stack settings")
            continue
        if name in stacks:
            problems.append(f"stack {name} is defined twice ({files.get(name, os.path.basename(path))} and "
                            f"compat/stacks/{name}.yaml)")
        stacks[name] = data
        files[name] = f"compat/stacks/{name}.yaml"
    matrix["stacks"] = stacks
    matrix["_stack_files"] = files
    matrix["_problems"] = problems
    return matrix


def fill(text, arch):
    """{gpu_arch} in any value (as madengine's compose.fill)."""
    return str(text).replace("{gpu_arch}", arch or "all")


# ------------------------------------------------------------------------------------------- stacks
def _merge(out, own):
    """`own` over `out`: env merges, system_packages add up, any other key replaces."""
    for key, value in own.items():
        if key == "env":
            out["env"] = {**(out.get("env") or {}), **value}
        elif key == "system_packages":
            out[key] = list(dict.fromkeys(list(out.get(key) or []) + list(value)))
        else:
            out[key] = value
    return out


def stack(matrix, name, arch=None):
    """The stack with its `extends` chain applied, then (for `arch`) its `variants` for that GPU, both
    with the same rule: env merges, system_packages add up, any other key replaces."""
    stacks = matrix.get("stacks") or {}
    if name not in stacks:
        have = ", ".join(s for s, v in stacks.items() if not v.get("abstract"))
        raise StackError(f"no stack {name!r} (compat/stacks/{name}.yaml; have: {have or 'none'})")
    own = dict(stacks[name])
    gpu_stacks = own.pop("gpu_stacks", None)
    if gpu_stacks:
        # One image name for "each GPU's own stack": on a GPU it is exactly that GPU's stack.
        base = {a: base_of(stack(matrix, s, a), a) for a, s in gpu_stacks.items()}
        if not arch:
            return {**own, "base": base, "gpu_stacks": dict(gpu_stacks)}
        if arch not in gpu_stacks:
            raise StackError(f"stack {name} names no stack for {arch} (has: {', '.join(gpu_stacks)})")
        return {**stack(matrix, gpu_stacks[arch], arch), "base": base}
    parent = own.pop("extends", None)
    variants = own.pop("variants", None) or {}
    if parent:
        out = stack(matrix, parent)
        out.pop("abstract", None)
        out = _merge(out, own)
    else:
        out = own
    if arch and arch in variants:
        out = _merge(out, dict(variants[arch]))
    return out


def items(matrix, st, arch=None):
    """[(component, build key, entry)] in install order; a build whose gpu_arch excludes `arch` is skipped."""
    comps = matrix.get("components") or {}
    out = []
    for ref in st.get("components") or []:
        parts = str(ref).split()
        if len(parts) != 2:
            raise StackError(f"component {ref!r}: write it as '<component> <build>'")
        name, key = parts
        if key not in (comps.get(name) or {}):
            raise StackError(f"component {ref!r} is not a build in compat/rocm.yaml components")
        entry = comps[name][key]
        if arch and entry.get("gpu_arch") and arch not in entry["gpu_arch"]:
            continue
        out.append((name, key, entry))
    return out


def base_of(st, arch):
    base = st.get("base") or {}
    if arch not in base:
        raise StackError(f"the stack has no base image for {arch} (has: {', '.join(base) or 'none'})")
    return base[arch]


def kind(entry):
    for key, k in (("url", "wheel"), ("requirement", "index"), ("source", "source"), ("run", "steps")):
        if entry.get(key):
            return k
    raise StackError("a build needs url, requirement, source or run")


# ----------------------------------------------------------------------------------- deltas, owners
def owner(repo):
    m = re.search(r"github\.com[/:]([^/]+)/", repo or "")
    return m.group(1) if m else None


def lives_in(matrix, entry):
    """'upstream' for a project organization's repository (rocm.yaml `organizations`), else 'personal fork
    (<owner>)'. Wheels, index requirements and steps say what they fetch in the entry itself."""
    repo = (entry.get("source") or {}).get("repo")
    if not repo:
        return "upstream"
    who = owner(repo)
    if who in (matrix.get("organizations") or []):
        return "upstream"
    return f"personal fork ({who})" if who else f"other ({repo})"


def deltas(matrix, st=None, arch=None):
    """Every delta of a stack (or, without one, of the whole matrix): build, where it lives, why,
    upstream, retires_when. A build is a delta when declared under `deltas` or not from upstream."""
    declared = matrix.get("deltas") or {}
    if st is None:
        refs = [(n, k, e) for n, builds in (matrix.get("components") or {}).items() for k, e in builds.items()]
    else:
        refs = items(matrix, st, arch)
    out = []
    for name, key, entry in refs:
        ref = f"{name} {key}"
        where = lives_in(matrix, entry)
        if ref in declared or where != "upstream":
            src = entry.get("source") or {}
            out.append({"build": ref, "lives_in": where,
                        "source": f"{src['repo']}@{src['commit']}" if src else None,
                        **(declared.get(ref) or {})})
    return out


# --------------------------------------------------------------------------------------- features
def _version(text):
    try:
        from packaging.version import Version
        return Version(text)
    except Exception:
        return None


def build_version(key):
    """The version a build key names ("0.29.1.dev0+rocm10.1.0.g98dff2a81@frameworks-vllm"), or None for a commit."""
    head = key.split("@", 1)[0]
    if re.fullmatch(r"[0-9a-f]{7,40}(\+[0-9a-f]{7,40})*", head):
        return None
    return head


def features(matrix, st, arch=None, installed=None):
    """The features a stack has: a rule's `builds` names one of its builds, or a component's version (from
    `installed`, else from its build key) is at least the rule's `min`."""
    its = items(matrix, st, arch)
    refs = {f"{n} {k}" for n, k, _ in its}
    versions = {n: build_version(k) for n, k, _ in its}
    versions.update(installed or {})
    out = []
    for feat, rule in (matrix.get("features") or {}).items():
        if refs & set(rule.get("builds") or []):
            out.append(feat)
            continue
        for comp, minimum in (rule.get("min") or {}).items():
            have, want = _version(versions.get(comp) or ""), _version(str(minimum))
            if have is not None and want is not None and have >= want:
                out.append(feat)
                break
    return sorted(out)


# ------------------------------------------------------------------------------------ the scripts
def _source_lines(name, entry, arch):
    """Clone and build the way madengine does, so the same entry gives the same result either way."""
    src = entry["source"]
    if src.get("patches"):
        raise StackError(f"{name}: MAD holds no patch files; build from the commit that carries the change "
                         f"and declare it under deltas")
    path = src.get("path") or f"/opt/mad/src/{name}"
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
    return lines + [fill(s, arch) for s in src.get("steps") or []]


def _wheel_lines(matrix, entry, arch, no_deps=False):
    pip = "pip install --no-cache-dir" + (" --no-deps" if no_deps else "")
    if entry.get("url"):
        url = fill(entry["url"], arch)
        if entry.get("sha256"):
            fname = shlex.quote("/tmp/" + url.rsplit("/", 1)[-1])
            return [f"wget -q -O {fname} {shlex.quote(url)}",
                    f"echo {shlex.quote(entry['sha256'])}'  '{fname} | sha256sum -c -",
                    f"{pip} {fname}", f"rm -f {fname}"]
        return [f"{pip} {shlex.quote(url)}"]
    index = (matrix.get("indexes") or {})[entry["index"]]
    return [f"{pip} --pre --extra-index-url {shlex.quote(index)} "
            f"{shlex.quote(fill(entry['requirement'], arch))}"]


def _python_check(entry):
    pys = [str(p) for p in entry.get("python") or []]
    if not pys:
        return []
    want = " or ".join(pys)
    return [f"python3 -c 'import sys; v=\"%d.%d\" % sys.version_info[:2]; "
            f"assert v in {json.dumps(pys)}, \"this build needs python {want}; the base has \" + v'"]


def _script(title, blocks):
    out = ["#!/bin/bash", f"# {title}",
           "# Written by scripts/common/stack/stack.py from compat/stacks/ and compat/rocm.yaml: change those, not this.",
           "set -eo pipefail", 'MAD_STACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"', '. "$MAD_STACK_DIR/env.sh"']
    for comment, lines in blocks:
        out += ["", f"# {comment}", "(", *[f"  {line}" for line in lines], ")"]
    return "\n".join(out) + "\n"


def target_arch(st, arch):
    """The GPU to build for: the one given, else the stack's only one. A stack with several needs it."""
    if arch:
        return arch
    bases = list(st.get("base") or {})
    if len(bases) == 1:
        return bases[0]
    raise StackError(f"set MAD_SYSTEM_GPU_ARCHITECTURE (--build-arg): the stack builds for {', '.join(bases)}, "
                     f"and an image built for the wrong GPU fails at run time")


def resolve(matrix, name, arch, base=None):
    """Everything the generic Dockerfile runs for this stack on this GPU, as {file name: text}."""
    st = stack(matrix, name)
    if st.get("abstract"):
        raise StackError(f"{name} is abstract: settings for other stacks, not an image")
    arch = target_arch(st, arch)
    st = stack(matrix, name, arch)
    want = base_of(st, arch)
    if base is not None and base != want:
        raise StackError(f"stack {name} on {arch} is built on {want}, but the build was given {base}. "
                         f"Pass the stack's base (stack.py docker {name} --arch {arch}) or change the stack.")
    its = items(matrix, st, arch)
    packages = list(BASE_PACKAGES) + list(st.get("system_packages") or [])
    for _, _, entry in its:
        packages += entry.get("system_packages") or []
    packages = list(dict.fromkeys(packages))

    env = {k: fill(v, arch) for k, v in (st.get("env") or {}).items()}
    env_sh = ["# The stack's environment: sourced by every build step and, through BASH_ENV and",
              "# /etc/bash.bashrc, by every bash in the running image (once: children inherit it).",
              '[ -n "${MAD_STACK_ENV:-}" ] && return 0',
              f"export MAD_STACK_ENV={shlex.quote(name)}"]
    env_sh += [f'export {k}="{v}"' for k, v in env.items()]

    blocks = []
    for comp, key, entry in its:
        k = kind(entry)
        excluded = [e["name"] for e in entry.get("exclude") or []]
        if excluded and k not in ("wheel", "index"):
            raise StackError(f"{comp} {key}: `exclude` applies to a wheel's dependencies; this build is {k}")
        lines = _python_check(entry)
        lines += [f"export {e}={shlex.quote(fill(v, arch))}" for e, v in (entry.get("env") or {}).items()]
        if k == "source":
            lines += _source_lines(comp, entry, arch)
            where = f"source {entry['source']['repo']} @ {entry['source']['commit']}"
        elif k == "steps":
            lines += [fill(s, arch) for s in entry["run"]]
            where = "steps"
        else:
            lines += _wheel_lines(matrix, entry, arch, no_deps=bool(excluded))
            where = "wheel" if k == "wheel" else f"index {entry['index']}"
            if excluded:
                # The wheel went in without its dependencies; add them, less the excluded ones.
                lines += [f'python3 "$MAD_STACK_DIR/stack.py" deps {shlex.quote(comp)} --exclude '
                          + " ".join(shlex.quote(e) for e in excluded) + " > /tmp/mad-deps.txt",
                          "pip install --no-cache-dir -r /tmp/mad-deps.txt", "rm -f /tmp/mad-deps.txt"]
        blocks.append((f"{comp} {key} [{where}]", lines))

    plan = {"stack": name, "gpu_arch": arch, "base": want,
            "components": [{"name": c, "build": k, "kind": kind(e),
                            **({"source": f"{e['source']['repo']}@{e['source']['commit']}"} if e.get("source") else {})}
                           for c, k, e in its],
            "deltas": deltas(matrix, st, arch),
            "features": features(matrix, st, arch),
            "feature_rules": {f: r for f, r in (matrix.get("features") or {}).items() if r.get("min")},
            "env": env}
    setup = [("setup", [fill(s, arch) for s in st["setup"]])] if st.get("setup") else []
    finish = [("finish", [fill(s, arch) for s in st["finish"]])] if st.get("finish") else []
    return {
        "env.sh": "\n".join(env_sh) + "\n",
        "setup.sh": _script(f"{name} ({arch}): setup", setup),
        "packages.sh": _script(f"{name} ({arch}): system packages",
                               [("apt lists are kept: some source builds run apt themselves",
                                 ["export DEBIAN_FRONTEND=noninteractive", "apt-get update -y",
                                  "apt-get install -y --no-install-recommends " + " ".join(packages)])]),
        "install.sh": _script(f"{name} ({arch}): the components, in order", blocks),
        "finish.sh": _script(f"{name} ({arch}): finish -- checks the image must pass, then cleanup", finish),
        "plan.json": json.dumps(plan, indent=2) + "\n",
    }


# ------------------------------------------------------------------------------------------ record
def record(directory, out=(STACK_JSON, BUILD_INFO)):
    """In the image: the plan, what is really installed, and the features re-evaluated on real versions."""
    from importlib import metadata
    with open(os.path.join(directory, "plan.json")) as f:
        plan = json.load(f)
    pkgs = {}
    for dist in metadata.distributions():
        n = dist.metadata.get("Name")
        if n:
            pkgs[n.lower()] = dist.version
    feats = set(plan["features"])
    for feat, rule in (plan.pop("feature_rules", None) or {}).items():
        for comp, minimum in rule["min"].items():
            have, want = _version(pkgs.get(comp.lower()) or ""), _version(str(minimum))
            if have is not None and want is not None and have >= want:
                feats.add(feat)
    plan["features"] = sorted(feats)
    def installed(name):   # the python distribution for a component: its name, or AMD's amd- / amd_ one
        for cand in (name, f"amd-{name}", f"amd_{name}"):
            for key in (cand.lower(), cand.lower().replace("-", "_"), cand.lower().replace("_", "-")):
                if key in pkgs:
                    return pkgs[key]
        return None
    plan["installed"] = {c["name"]: installed(c["name"]) for c in plan["components"]}
    plan["python"] = "%d.%d.%d" % sys.version_info[:3]
    try:
        with open("/opt/rocm/.info/version") as f:
            plan["rocm_version"] = f.read().strip()
    except OSError:
        pass
    plan["packages"] = dict(sorted(pkgs.items()))
    for path in out:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(plan, f, indent=2)
    print(f"stack {plan['stack']} ({plan['gpu_arch']}): features {' '.join(plan['features']) or '-'}")
    for c in plan["components"]:
        print(f"  {c['name']:14} {c['build']:32} installed {plan['installed'][c['name']] or '(not a python package)'}")


def deps(dist, exclude=()):
    """(In the image) the installed distribution's declared requirements, less `exclude`: what a wheel
    installed with --no-deps still needs."""
    from importlib import metadata
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    drop = {canonicalize_name(e) for e in exclude}
    out = []
    for text in metadata.requires(dist) or []:
        req = Requirement(text)
        if canonicalize_name(req.name) in drop:
            continue
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        out.append(str(req))
    return out


# ---------------------------------------------------------------------------------- show, ledger
def docker_command(matrix, name, arch=None, tag=None):
    st = stack(matrix, name)
    arch = arch or next(iter(st.get("base") or {}), "gfx942")
    return (f"docker build -f {DOCKERFILE} -t {tag or f'mad/{name}:{arch}'} \\\n"
            f"  --build-arg BASE_DOCKER={base_of(st, arch)} \\\n"
            f"  --build-arg MAD_STACK={name} --build-arg MAD_SYSTEM_GPU_ARCHITECTURE={arch} .")


def show(matrix, name, arch=None):
    st = stack(matrix, name)
    arches = [arch] if arch else list(st.get("base") or {})
    out = [f"stack {name}"]
    for a in arches:
        out.append(f"\n[{a}] base {base_of(st, a)}")
        for comp, key, entry in items(matrix, stack(matrix, name, a), a):
            src = entry.get("source") or {}
            what = {"source": f"source {src.get('repo')} @ {str(src.get('commit'))[:12]}",
                    "wheel": f"wheel {entry.get('url')}",
                    "index": f"{entry.get('requirement')} from {entry.get('index')}",
                    "steps": "steps"}[kind(entry)]
            out.append(f"  {comp:14} {key:32} {what}")
        out.append(f"  features: {' '.join(features(matrix, stack(matrix, name, a), a)) or '-'}")
    ds = [d for a in arches for d in deltas(matrix, stack(matrix, name, a), a)]
    ds = list({d["build"]: d for d in ds}.values())
    if ds:
        out.append("\ndeltas:")
        for d in ds:
            out.append(f"  {d['build']} -- {d['lives_in']}: {d.get('why', '(why missing)')}; "
                       f"upstream {d.get('upstream', '?')}; retires when {d.get('retires_when', '?')}")
    out.append("\nbuild:\n" + docker_command(matrix, name, arches[0] if arches else None))
    return "\n".join(out)


def ledger(matrix):
    users = {}
    for sname, raw in (matrix.get("stacks") or {}).items():
        if raw.get("abstract"):
            continue
        for a in stack(matrix, sname).get("base") or {}:
            for c, k, _ in items(matrix, stack(matrix, sname, a), a):
                if sname not in users.setdefault(f"{c} {k}", []):
                    users[f"{c} {k}"].append(sname)
    rows = []
    for d in deltas(matrix):
        rows.append(f"{d['build']}\n  lives in:     {d['lives_in']}  {d.get('source') or ''}\n"
                    f"  why:          {d.get('why', 'MISSING')}\n  upstream:     {d.get('upstream', 'MISSING')}\n"
                    f"  retires when: {d.get('retires_when', 'MISSING')}\n"
                    f"  used by:      {', '.join(users.get(d['build'], [])) or '-'}")
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------- drift
# A stack may name the upstream recipe it follows (optional):
#   upstream:
#     recipe: {repo: https://github.com/vllm-project/vllm, path: docker/Dockerfile.rocm_base, ref: <commit>}
#     track: main                    # what "now" is (a branch or tag); default main
#     pins: {MORI_BRANCH: mori, AITER_BRANCH: amd-aiter}   # the recipe's ARG -> our component
# `stack.py drift` (online) reports how far the stack is from it. Nothing here runs in a build.

GITHUB = re.compile(r"https://github\.com/([^/]+)/([^/.]+?)(?:\.git)?/?$")
PR_REF = re.compile(r"\b([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)#(\d+)\b")
SHA = re.compile(r"[0-9a-f]{7,40}")


def _http(url, token=None):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "mad-stack-drift",
                                               **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode()


class Online:
    """What `drift` reads from the network; tests pass their own."""

    def __init__(self, token=None):
        self.token = token if token is not None else os.environ.get("GITHUB_TOKEN")

    def file(self, repo, ref, path):
        owner, name = GITHUB.match(repo).groups()
        return _http(f"https://raw.githubusercontent.com/{owner}/{name}/{ref}/{path}")

    def resolve(self, repo, ref):
        """The commit a branch or tag names (git ls-remote: no API quota), or the ref itself for a hash."""
        import subprocess
        if SHA.fullmatch(ref or ""):
            return ref
        out = subprocess.run(["git", "ls-remote", repo, f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}",
                              f"refs/heads/{ref}"], capture_output=True, text=True, timeout=60).stdout.split()
        return out[0] if out else None

    def pull(self, owner, repo, number):
        return json.loads(_http(f"https://api.github.com/repos/{owner}/{repo}/pulls/{number}", self.token))


def recipe_args(text):
    """ARG NAME=value defaults in a Dockerfile (the first default of each name)."""
    out = {}
    for m in re.finditer(r'(?m)^\s*ARG\s+([A-Za-z_][A-Za-z0-9_]*)=("?)([^"\s#]*)\2', text):
        out.setdefault(m.group(1), m.group(3))
    return out


def _our_build(matrix, st, comp):
    """(build key, commit or version, source repo) of a component the stack installs on any GPU."""
    for arch in st.get("base") or {}:
        for c, key, entry in items(matrix, st, arch):
            if c == comp:
                src = entry.get("source") or {}
                return key, str(src.get("commit") or build_version(key) or key), src.get("repo")
    return None, None, None


def _same(ours, theirs, resolve, repo):
    """Whether our build is what upstream pins: equal strings or versions, or the same commit."""
    if not ours or not theirs:
        return False
    if ours.lstrip("v") == theirs.lstrip("v"):
        return True
    if SHA.fullmatch(ours) and repo:
        sha = resolve(repo, theirs)
        return bool(sha) and (sha.startswith(ours) or ours.startswith(sha))
    return False


def drift(matrix, names=None, online=None):
    """{stack: report} for every stack with an `upstream:` recipe (or the ones named)."""
    online = online or Online()
    out = {}
    for name, raw in (matrix.get("stacks") or {}).items():
        if (names and name not in names) or (raw or {}).get("abstract"):
            continue
        st = stack(matrix, name)
        up = st.get("upstream")
        if not up:
            if names:
                out[name] = {"error": "no upstream: recipe named (optional; add one to track drift)"}
            continue
        rec, track = up["recipe"], str(up.get("track") or "main")
        rep = {"recipe": f"{rec['repo']} {rec['path']}", "follows": rec["ref"], "track": track}
        try:
            then_text, now_text = (online.file(rec["repo"], r, rec["path"]) for r in (rec["ref"], track))
            then, now = recipe_args(then_text), recipe_args(now_text)
        except Exception as e:  # noqa: BLE001 -- a report, not a gate
            out[name] = {**rep, "error": f"cannot read the recipe: {e}"}
            continue
        rep["recipe_changed"] = then_text != now_text
        rep["args_changed"] = {k: [then.get(k), now.get(k)] for k in sorted(set(then) | set(now))
                               if then.get(k) != now.get(k)}
        pins = []
        for arg, comp in (up.get("pins") or {}).items():
            key, ours, our_repo = _our_build(matrix, st, comp)
            repo_arg = arg[:-len("_BRANCH")] + "_REPO" if arg.endswith("_BRANCH") else None
            repo = ((now.get(repo_arg) or then.get(repo_arg)) if repo_arg else None) or our_repo
            pins.append({"arg": arg, "component": comp, "ours": f"{comp} {key}" if key else None,
                         "pinned_then": then.get(arg), "pinned_now": now.get(arg),
                         "current": _same(ours, now.get(arg), online.resolve, repo)})
        rep["pins"] = pins
        prs = []
        for d in deltas(matrix, st):
            for owner, r, num in PR_REF.findall(str(d.get("upstream") or "")):
                try:
                    pr = online.pull(owner, r, num)
                    state = ("merged" if pr.get("merged_at") else
                             "closed without merging" if pr.get("state") == "closed" else pr.get("state"))
                except Exception as e:  # noqa: BLE001
                    state = f"unknown ({e.__class__.__name__})"
                prs.append({"build": d["build"], "pr": f"{owner}/{r}#{num}", "state": state})
        rep["deltas"] = prs
        out[name] = rep
    return out


COMPONENT_ARG = re.compile(r"(_BRANCH|_VERSION|_COMMIT)$|^BASE_IMAGE$")


def drift_text(report, verbose=False):
    lines = []
    for name, rep in report.items():
        lines.append(f"stack {name}")
        if rep.get("error"):
            lines.append(f"  {rep['error']}")
            continue
        lines.append(f"  follows {rep['recipe']} @ {rep['follows'][:12]}; compared with {rep['track']}: "
                     + ("recipe changed" if rep["recipe_changed"] else "recipe unchanged"))
        shown = {k: v for k, v in rep["args_changed"].items() if verbose or COMPONENT_ARG.search(k)}
        for k, (a, b) in shown.items():
            lines.append(f"    ARG {k}: {a} -> {b}")
        if len(shown) < len(rep["args_changed"]):
            lines.append(f"    ... and {len(rep['args_changed']) - len(shown)} other build arguments (--verbose)")
        for p in rep["pins"]:
            state = "same as upstream now" if p["current"] else "differs from upstream now"
            lines.append(f"  {p['arg']:16} ours {p['ours'] or '(not installed)'}; upstream pinned "
                         f"{p['pinned_then']} at the commit followed, {p['pinned_now']} now: {state}")
        for d in rep["deltas"]:
            hint = {"merged": " -- can it retire?",
                    "closed without merging": " -- the delta has no path upstream"}.get(d["state"], "")
            lines.append(f"  delta {d['build']}: {d['pr']} {d['state']}{hint}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------- check
def cards(root=MAD):
    for dirpath, _, files in sorted(os.walk(os.path.join(root, "scripts"))):
        if "models.json" in files:
            path = os.path.join(dirpath, "models.json")
            with open(path) as f:
                for card in json.load(f):
                    yield os.path.relpath(path, root), card


def check(matrix, root=MAD):
    """Problems, as strings: every stack resolves on every GPU it names; no patches; every build that is
    not upstream's has a complete delta and every declared delta names a build; a build comes after what
    it requires; and every card on the generic Dockerfile names a stack and passes that stack's bases."""
    problems = list(matrix.get("_problems") or [])
    comps = matrix.get("components") or {}
    for ref, d in (matrix.get("deltas") or {}).items():
        name, _, key = ref.partition(" ")
        if key not in (comps.get(name) or {}):
            problems.append(f"deltas: {ref!r} is not a build in components")
        for field in ("why", "upstream", "retires_when"):
            if not (d or {}).get(field):
                problems.append(f"deltas: {ref} has no {field}")
    for name, builds in comps.items():
        for key, entry in builds.items():
            if (entry.get("source") or {}).get("patches"):
                problems.append(f"{name} {key}: has patches; MAD holds no patch files (build from the commit)")
    for d in deltas(matrix):
        if not d.get("why"):
            problems.append(f"{d['build']}: built from a {d['lives_in']} but declares no delta")
    for sname, raw in (matrix.get("stacks") or {}).items():
        if raw.get("abstract"):
            continue
        try:
            st = stack(matrix, sname)
            for arch in st.get("base") or {}:
                resolve(matrix, sname, arch)
                its = items(matrix, stack(matrix, sname, arch), arch)
                listed = [c for c, _, _ in its]
                for n, (comp, _, entry) in enumerate(its):
                    for req in entry.get("requires") or []:
                        rname = re.split(r"[<>=!~ ]", req, maxsplit=1)[0]
                        if rname in listed[n + 1:] and rname not in listed[:n]:
                            problems.append(f"stack {sname}: {comp} requires {rname}, listed after it")
        except StackError as e:
            problems.append(f"stack {sname}: {e}")
    for sname, raw in (matrix.get("stacks") or {}).items():
        up = (raw or {}).get("upstream")
        if up is None or (raw or {}).get("abstract"):
            continue
        rec = (up or {}).get("recipe") or {}
        if not (GITHUB.match(str(rec.get("repo") or "")) and rec.get("path") and SHA.fullmatch(str(rec.get("ref") or ""))):
            problems.append(f"stack {sname}: upstream.recipe needs repo (a github.com URL), path and ref (a commit)")
            continue
        try:
            st = stack(matrix, sname)
            installed = {c for a in st.get("base") or {} for c, _, _ in items(matrix, stack(matrix, sname, a), a)}
        except StackError:
            continue
        for arg, comp in (up.get("pins") or {}).items():
            if comp not in installed:
                problems.append(f"stack {sname}: upstream pin {arg} names {comp}, which the stack does not install")
    known_arches = {a for raw in (matrix.get("stacks") or {}).values() for a in (raw.get("base") or {})}
    for path, card in cards(root):
        if os.path.basename(card.get("dockerfile") or "") != GENERIC:
            continue
        where = f"{path}: {card.get('name')}"
        args = card.get("docker_build_arg") or {}
        name = (card.get("env_vars") or {}).get("MAD_STACK")
        if not name or args.get("MAD_STACK") != name:
            problems.append(f"{where}: needs docker_build_arg MAD_STACK, equal to env_vars MAD_STACK")
            continue
        if card.get("dockercontext") != ".":
            problems.append(f"{where}: needs \"dockercontext\": \".\" (the build reads compat/)")
        try:
            st = stack(matrix, name)
        except StackError as e:
            problems.append(f"{where}: {e}")
            continue
        for arch, base in (st.get("base") or {}).items():
            given = args.get(f"BASE_DOCKER_{arch.upper()}") or args.get("BASE_DOCKER")
            if given != base:
                problems.append(f"{where}: base for {arch} is {given}; the stack's is {base}")
        skips = card.get("skip_gpu_arch") or []
        skips = {s.strip() for s in (skips.split(",") if isinstance(skips, str) else skips)}
        for arch in sorted(known_arches - set(st.get("base") or {}) - skips):
            problems.append(f"{where}: the stack has no base for {arch}; the card must skip it (skip_gpu_arch)")
    return problems


# -------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", default=MATRIX)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("show", "docker", "features"):
        s = sub.add_parser(cmd)
        s.add_argument("stack")
        s.add_argument("--arch")
        if cmd == "docker":
            s.add_argument("--tag")
    s = sub.add_parser("resolve")
    s.add_argument("stack")
    s.add_argument("--arch", default="", help="the GPU; may be empty when the stack has one base")
    s.add_argument("--out", required=True)
    s.add_argument("--base")
    sub.add_parser("ledger")
    sub.add_parser("check")
    s = sub.add_parser("drift")
    s.add_argument("stacks", nargs="*")
    s.add_argument("--json", action="store_true")
    s.add_argument("--verbose", action="store_true", help="every changed build argument, not only components")
    s.add_argument("--fail", action="store_true",
                   help="exit 1 when a pin differs from upstream now or a delta's PR is no longer open")
    s = sub.add_parser("record")
    s.add_argument("dir")
    s = sub.add_parser("deps")
    s.add_argument("dist")
    s.add_argument("--exclude", nargs="*", default=[])
    a = p.parse_args(argv)

    if a.cmd == "record":
        record(a.dir)
        return 0
    if a.cmd == "deps":
        print("\n".join(deps(a.dist, a.exclude)))
        return 0
    m = load(a.matrix)
    try:
        if a.cmd == "show":
            print(show(m, a.stack, a.arch))
        elif a.cmd == "docker":
            print(docker_command(m, a.stack, a.arch, a.tag))
        elif a.cmd == "features":
            print(" ".join(features(m, stack(m, a.stack, a.arch), a.arch)))
        elif a.cmd == "resolve":
            files = resolve(m, a.stack, a.arch, a.base)
            os.makedirs(a.out, exist_ok=True)
            for fname, text in files.items():
                with open(os.path.join(a.out, fname), "w") as f:
                    f.write(text)
            plan = json.loads(files["plan.json"])
            print(f"stack {a.stack} ({plan['gpu_arch']}) on {plan['base']}\n")
            print(files["install.sh"])
        elif a.cmd == "ledger":
            print(ledger(m))
        elif a.cmd == "drift":
            rep = drift(m, a.stacks or None)
            print(json.dumps(rep, indent=2) if a.json else
                  (drift_text(rep, a.verbose) or "no stack names an upstream recipe"))
            stale = any((not p["current"]) for r in rep.values() for p in r.get("pins", [])) or \
                any(d["state"] != "open" for r in rep.values() for d in r.get("deltas", []))
            return 1 if (a.fail and stale) else 0
        elif a.cmd == "check":
            problems = check(m)
            for line in problems:
                print(f"stack.py check: {line}", file=sys.stderr)
            if problems:
                return 1
            n = len([s for s, v in (m.get("stacks") or {}).items() if not v.get("abstract")])
            print(f"stack.py check: {n} stacks, their builds, deltas and cards are consistent")
    except StackError as e:
        print(f"stack.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
