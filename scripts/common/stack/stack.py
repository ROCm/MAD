#!/usr/bin/env python3
"""Stacks: what an image is, resolved from compat/rocm.yaml -- with no madengine.

A stack names a framework's official recipe (mirrored verbatim under docker/upstream/<framework>/),
the values of that recipe's own build arguments, the extras the recipe does not cover (built from
pinned commits by the generic docker/mad/overlay.Dockerfile), and checks on the finished image.
Every build that is not upstream's carries a `delta` (where it lives, why, the upstream PR, what
retires it). Features (rocm.yaml `features`) say what a stack can do; launchers branch on them.

  stack.py plan STACK [--tag T]      the build, as plain docker commands
  stack.py bake STACK [--tag T]      the same build as a `docker buildx bake` file (JSON)
  stack.py build STACK [--tag T]     run it (docker buildx bake)
  stack.py features STACK            the stack's features, space-separated
  stack.py json STACK                the stack record written into the image (/opt/mad/stack.json)
  stack.py ledger                    every delta: what, where it lives (upstream / org / personal fork), why, what retires it
  stack.py check-mirror [--online]   the mirrored upstream files are byte-identical to what MIRROR.yaml records
                                     (--online: and to upstream at that commit)
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.request

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
MAD = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MATRIX = os.path.join(MAD, "compat", "rocm.yaml")
OVERLAY = os.path.join(MAD, "docker", "mad", "overlay.Dockerfile")
# Owners whose repositories count as upstream / project organizations; anything else is a personal fork
# (allowed, never hidden: the ledger lists it).
ORGS = {"vllm-project", "ROCm", "ROCmSoftwarePlatform", "AMD-AGI", "ai-dynamo", "pytorch", "sgl-project",
        "openucx", "Dao-AILab", "kvcache-ai", "triton-lang", "deepseek-ai"}


def load(path=MATRIX):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def stack_of(matrix, name):
    stacks = matrix.get("stacks") or {}
    if name not in stacks:
        raise SystemExit(f"stack.py: no stack {name!r} in compat/rocm.yaml (have: {', '.join(stacks) or 'none'})")
    return stacks[name]


def mirror_of(stack):
    path = os.path.join(MAD, stack["upstream"]["mirror"])
    with open(path) as f:
        return os.path.dirname(path), yaml.safe_load(f)


def owner_kind(repo):
    m = re.search(r"github\.com[/:]([^/]+)/", repo or "")
    if not m:
        return "other"
    return "upstream" if m.group(1) in ORGS else "personal fork"


def builds(stack):
    """The stack's builds, as 'name key' strings (what feature rules match)."""
    out = []
    src = stack.get("source")
    if src:
        out.append(f"{stack.get('framework', 'framework')} {src['commit'][:8]}@source")
    for name, e in (stack.get("extras") or {}).items():
        if e.get("build"):
            out.append(f"{name} {e['build']}")
    return out


def _version_key(v):
    try:
        from packaging.version import Version
        return Version(v)
    except Exception:
        return tuple(int(x) if x.isdigit() else x for x in re.split(r"[.+-]", str(v)))


def features(matrix, stack, installed=None):
    """Features the stack has: a rule's `builds` matches one of its builds, or its `min` versions are
    met by `installed` (the image's own versions, from /opt/mad/stack.json, when known)."""
    have = set(builds(stack))
    installed = {k.lower(): v for k, v in (installed or {}).items()}
    out = []
    for name, rule in (matrix.get("features") or {}).items():
        if have & set(rule.get("builds") or []):
            out.append(name)
            continue
        mins = rule.get("min") or {}
        if mins and installed and all(p in installed and _version_key(installed[p]) >= _version_key(v)
                                      for p, v in mins.items()):
            out.append(name)
    return sorted(out)


def deltas(stack):
    out = []
    if (stack.get("source") or {}).get("delta"):
        s = stack["source"]
        out.append({"build": f"{stack.get('framework')} @ {s['commit'][:12]}", "repo": s["repo"], **s["delta"]})
    for name, e in (stack.get("extras") or {}).items():
        if e.get("delta"):
            repo = re.sub(r"^git\+", "", (e.get("pip") or "").split("@")[0])
            out.append({"build": f"{name} {e.get('build', '')}".strip(), "repo": repo, **e["delta"]})
    for d in out:
        d["lives_in"] = owner_kind(d["repo"])
    return out


def record(matrix, name):
    stack = stack_of(matrix, name)
    _, mirror = mirror_of(stack)
    return {"stack": name, "framework": stack.get("framework"),
            "upstream": {"repo": mirror["repo"], "commit": mirror["commit"]},
            "source": stack.get("source", {}).get("repo") and {k: stack["source"][k] for k in ("repo", "commit")},
            "args": stack.get("args") or {}, "builds": builds(stack),
            "features": features(matrix, stack), "deltas": deltas(stack)}


def _steps(matrix, name, tag):
    """(source checkout, [(dockerfile, context, args, target, image)]) for the stack."""
    stack = stack_of(matrix, name)
    mdir, mirror = mirror_of(stack)
    src = stack.get("source") or {"repo": mirror["repo"] if mirror["repo"].endswith(".git") else mirror["repo"] + ".git",
                                  "commit": mirror["commit"]}
    files = list((mirror.get("files") or {}).keys())
    args = stack.get("args") or {}
    tag = tag or f"mad/{name}"
    steps, prev = [], None
    for i, f in enumerate(files):
        a = dict(args.get(f) or {})
        if prev:
            a.setdefault("BASE_IMAGE", prev)
        if f == "Dockerfile.rocm":                 # vLLM's recipe fetches the source it builds itself
            a.setdefault("VLLM_REPO", src["repo"])
            a.setdefault("VLLM_BRANCH", src["commit"])
        image = f"{tag}:{'upstream' if i == len(files) - 1 else f.split('.')[-1]}"
        target = "final" if i == len(files) - 1 else None
        steps.append((os.path.join(mdir, f), "{SRC}", a, target, image))
        prev = image
    extras = stack.get("extras") or {}
    ov = {"UPSTREAM_IMAGE": prev,
          "MAD_SOURCE_WHEELS": " ".join(e["pip"] for e in extras.values() if e.get("pip")),
          "MAD_INDEX_WHEELS": " ".join(e["pip_index"] for e in extras.values() if e.get("pip_index")),
          "MAD_CHECKS": "; ".join(stack.get("checks") or []),
          "MAD_STACK_JSON": json.dumps(record(matrix, name), sort_keys=True)}
    steps.append((OVERLAY, os.path.dirname(OVERLAY), ov, None, f"{tag}:latest"))
    return src, steps


def plan(matrix, name, tag=None):
    src, steps = _steps(matrix, name, tag)
    lines = ["set -e", f"SRC=$(mktemp -d)/src",
             f"git clone {shlex.quote(src['repo'])} \"$SRC\"",
             f"git -C \"$SRC\" fetch origin {src['commit']} && git -C \"$SRC\" checkout --detach {src['commit']}"]
    for dockerfile, ctx, args, target, image in steps:
        cmd = ["docker", "build", "-f", os.path.relpath(dockerfile, MAD)]
        for k, v in args.items():
            cmd += ["--build-arg", f"{k}={v}"]
        if target:
            cmd += ["--target", target]
        cmd += ["-t", image, ctx.replace("{SRC}", "$SRC") if ctx == "{SRC}" else os.path.relpath(ctx, MAD)]
        lines.append(" ".join(c if c == "$SRC" else shlex.quote(c) for c in cmd))
    return "\n".join(lines) + "\n"


def bake(matrix, name, src_dir, tag=None):
    _, steps = _steps(matrix, name, tag)
    targets, prev = {}, None
    for i, (dockerfile, ctx, args, target, image) in enumerate(steps):
        t = f"step{i}"
        a = dict(args)
        spec = {"dockerfile": os.path.abspath(dockerfile),
                "context": src_dir if ctx == "{SRC}" else os.path.abspath(ctx), "tags": [image]}
        for k in ("BASE_IMAGE", "UPSTREAM_IMAGE"):
            if prev and a.get(k) == targets[prev]["tags"][0]:
                spec.setdefault("contexts", {})[a[k]] = f"target:{prev}"
        if target:
            spec["target"] = target
        spec["args"] = a
        targets[t] = spec
        prev = t
    return {"group": {"default": {"targets": [prev]}}, "target": targets}


def check_mirror(online=False):
    bad = []
    for root, _, files in os.walk(os.path.join(MAD, "docker", "upstream")):
        if "MIRROR.yaml" not in files:
            continue
        with open(os.path.join(root, "MIRROR.yaml")) as f:
            m = yaml.safe_load(f)
        for name, info in (m.get("files") or {}).items():
            local = os.path.join(root, name)
            got = hashlib.sha256(open(local, "rb").read()).hexdigest() if os.path.exists(local) else None
            if got != info["sha256"]:
                bad.append(f"{os.path.relpath(local, MAD)}: sha256 {got} is not the recorded {info['sha256']} "
                           f"(edited? MAD changes a build only through its arguments)")
            if online and got:
                url = m["repo"].replace("github.com", "raw.githubusercontent.com") + f"/{m['commit']}/{info['path']}"
                up = hashlib.sha256(urllib.request.urlopen(url, timeout=60).read()).hexdigest()
                if up != got:
                    bad.append(f"{os.path.relpath(local, MAD)}: differs from upstream {info['path']} at {m['commit'][:12]}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "bake", "build", "features", "json", "ledger", "check-mirror"])
    ap.add_argument("stack", nargs="?")
    ap.add_argument("--tag")
    ap.add_argument("--src", help="bake/build: a checkout of the stack's source (else cloned to a temp dir)")
    ap.add_argument("--online", action="store_true")
    a = ap.parse_args(argv)
    m = load()
    if a.cmd == "check-mirror":
        bad = check_mirror(a.online)
        print("\n".join(bad) or "mirrors: byte-identical to their recorded upstream files")
        return 1 if bad else 0
    if a.cmd == "ledger":
        rows = [(n, d) for n in (m.get("stacks") or {}) for d in deltas(m["stacks"][n])]
        print("| stack | build | lives in | repo | why | upstream | retires when |\n|---|---|---|---|---|---|---|")
        for n, d in rows:
            print(f"| {n} | {d['build']} | {d['lives_in']} | {d['repo']} | {d.get('why', '')} | {d.get('upstream', '')} "
                  f"| {json.dumps(d.get('retires_when', ''))} |")
        personal = sum(d["lives_in"] == "personal fork" for _, d in rows)
        if personal:
            print(f"\nWARN: {personal} build(s) come from a personal fork (allowed; listed so it is known)", file=sys.stderr)
        return 0
    if not a.stack:
        ap.error(f"{a.cmd} needs a STACK")
    if a.cmd == "features":
        print(" ".join(features(m, stack_of(m, a.stack))))
    elif a.cmd == "json":
        print(json.dumps(record(m, a.stack), indent=1, sort_keys=True))
    elif a.cmd == "plan":
        sys.stdout.write(plan(m, a.stack, a.tag))
    elif a.cmd in ("bake", "build"):
        src = a.src
        if not src:
            src_info, _ = _steps(m, a.stack, a.tag)
            src = os.path.join(tempfile.mkdtemp(prefix="mad-stack."), "src")
            if a.cmd == "build":
                subprocess.run(["git", "clone", src_info["repo"], src], check=True)
                subprocess.run(["git", "-C", src, "fetch", "origin", src_info["commit"]], check=True)
                subprocess.run(["git", "-C", src, "checkout", "--detach", src_info["commit"]], check=True)
        spec = bake(m, a.stack, src, a.tag)
        if a.cmd == "bake":
            print(json.dumps(spec, indent=1))
        else:
            f = os.path.join(os.path.dirname(src), "bake.json")
            json.dump(spec, open(f, "w"))
            # bake reads the source checkout and the MAD tree (Dockerfiles, overlay context): grant
            # exactly those (buildx asks for filesystem entitlements outside the working directory).
            return subprocess.run(["docker", "buildx", "bake", f"--allow=fs.read={os.path.abspath(src)}",
                                   f"--allow=fs.read={MAD}", "-f", f], cwd=MAD).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
