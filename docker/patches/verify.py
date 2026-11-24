#!/usr/bin/env python3
"""Prove each patch in docker/patches/ rebuilds the fork commit it replaces.

The patched builds are the source builds in compat/rocm.yaml that carry `patches:` and a
`fork_commit`. For each: check the patch file's sha256 against the one recorded, fetch the
upstream commit and the fork commit (no file contents beyond what the patch touches), apply
the patch to the upstream tree in a scratch index, and require the result to be the fork
commit's tree. Needs git and network access to the upstream repository; GitHub serves a
fork's commits through the repository it was forked from.

  docker/patches/verify.py [--work DIR]   # the full check (network)
  docker/patches/verify.py --offline      # only what needs no network: every patched build
                                          # names its fork commit, every patch file exists
                                          # and matches its recorded sha256
"""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
MATRIX = os.path.join(os.path.dirname(os.path.dirname(HERE)), "compat", "rocm.yaml")


def patched_builds(matrix_path=MATRIX):
    """(component, build key, source) for every source build that carries patches."""
    with open(matrix_path) as f:
        components = (yaml.safe_load(f) or {}).get("components") or {}
    for comp, builds in components.items():
        for key, entry in (builds or {}).items():
            source = (entry or {}).get("source") or {}
            if source.get("patches"):
                yield comp, key, dict(source, fork_commit=entry.get("fork_commit"))


def static_problems(comp, key, source):
    """What is wrong with a patched build without fetching anything."""
    problems = []
    if not source.get("fork_commit"):
        problems.append("no fork_commit: nothing to prove the patches against")
    for p in source["patches"]:
        path = os.path.join(HERE, p["file"])
        if not os.path.isfile(path):
            problems.append(f"{p['file']}: no such file under docker/patches/")
            continue
        with open(path, "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        if got != p.get("sha256"):
            problems.append(f"{p['file']}: sha256 {got} is not the recorded {p.get('sha256')}")
    return problems


def git(repo, *args, env=None, check=True):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, env=env, check=check).stdout.strip()


def rebuilds_fork(work, comp, source):
    """Upstream commit + every patch, in order == the fork commit's tree."""
    repo = os.path.join(work, comp)
    if not os.path.isdir(repo):
        subprocess.run(["git", "init", "-q", "--bare", repo], check=True)
    git(repo, "fetch", "-q", "--filter=blob:none", source["repo"], source["commit"], source["fork_commit"])
    idx = os.path.join(work, f"index-{os.getpid()}")
    env = dict(os.environ, GIT_INDEX_FILE=idx)
    try:
        git(repo, "read-tree", source["commit"], env=env)
        for p in source["patches"]:
            git(repo, "apply", "--cached", "--binary", os.path.join(HERE, p["file"]), env=env)
        tree = git(repo, "write-tree", env=env)
    finally:
        if os.path.exists(idx):
            os.unlink(idx)
    return tree == git(repo, "rev-parse", f"{source['fork_commit']}^{{tree}}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None, help="scratch directory for the bare repositories")
    ap.add_argument("--offline", action="store_true", help="only the checks that need no network")
    a = ap.parse_args(argv)
    work = None if a.offline else (a.work or tempfile.mkdtemp(prefix="mad-patch-verify."))
    bad = n = 0
    for comp, key, source in patched_builds():
        n += 1
        problems = static_problems(comp, key, source)
        if not problems and not a.offline:
            try:
                if not rebuilds_fork(work, comp, source):
                    problems.append(f"{source['commit'][:10]} + patches != fork {source['fork_commit'][:10]}")
            except subprocess.CalledProcessError as e:
                problems.append(f"git {' '.join(e.cmd[3:5])} failed: {(e.stderr or '').strip()[:200]}")
        bad += bool(problems)
        what = "patches present and recorded" if a.offline else "upstream + patches == fork"
        print(f"{'BAD ' if problems else 'ok  '} {comp} {key}: " + ("; ".join(problems) or what))
    if n == 0:
        print("no patched builds in compat/rocm.yaml", file=sys.stderr)
        return 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
