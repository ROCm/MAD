#!/usr/bin/env python3
"""What did upstream fix in this library after the version in the image? (debug-numeric step 7, once a component is named)

    python3 scripts/known_fixes.py <component> --since <commit | tag | YYYY-MM-DD> [--words mfma,lds,fp8] [--top 8]
    python3 scripts/known_fixes.py --repo ORG/REPO [--path DIR] --since ...

component: hipblaslt, rocblas, ck, aiter, triton-rocm, triton, transformer-engine, vllm, sglang, pytorch (give --path).
Lists the commits after --since that touch the component and whose message speaks of a wrong or non-finite result, or whose
title fixes something your --words name; best match first (symptom words count once each, yours double). No GPU, no torch, a few calls to GitHub's public API.

  KNOWN_FIX <sha> <date> score=<n> [<words>] <title>
  KNOWN_FIXES=<shown> scanned=<commits> repo=<..> since=<date>

A hit is a hypothesis: read its diff, check that the image's source lacks it and that it covers THIS kernel, then test the
change on the reproducer. No hit is no evidence. --words are sent nowhere (matched here); GitHub sees only repository, path and
version. Unauthenticated calls are limited to 60 an hour per address (GITHUB_TOKEN raises it); a commit list is kept for a
week in ~/.cache/numeric-doctor, so asking again with other --words costs none.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

REPOS = {"hipblaslt": ("ROCm/rocm-libraries", "projects/hipblaslt"), "rocblas": ("ROCm/rocm-libraries", "projects/rocblas"),
         "ck": ("ROCm/rocm-libraries", "projects/composablekernel"), "aiter": ("ROCm/aiter", ""), "triton-rocm": ("ROCm/triton", ""),
         "triton": ("triton-lang/triton", ""), "transformer-engine": ("ROCm/TransformerEngine", ""), "vllm": ("vllm-project/vllm", ""),
         "sglang": ("sgl-project/sglang", ""), "pytorch": ("pytorch/pytorch", "")}
SYMPTOM = {"nan": r"\bnans?\b", "non-finite": r"non-?finite", "inf": r"\binfs?\b|infinity", "wrong": r"\b(?:wrong|incorrect|inaccurate|garbage)\b",
           "corrupt": r"corrupt", "race": r"\brac(?:e|es|y)\b", "intermittent": r"intermittent|non-?determinis|flaky|sporadic",
           "uninitialized": r"uninitiali[sz]ed|leftover|stale", "overflow": r"overflow|out[- ]of[- ]bounds", "wait": r"waitcnt|\bdrain|missing (?:wait|barrier|sync)",
           "hazard": r"\bhazard", "miscompile": r"miscompil"}


def get(url):
    h = {"Accept": "application/vnd.github+json", "User-Agent": "numeric-doctor"}
    if os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=40) as r:  # nosec B310 # always https://api.github.com/
        return json.load(r)


def commits(repo, path, since, pages):
    """([[sha, date, message]], whether older ones were left out), from the cache when it is under a week old."""
    d = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "numeric-doctor")
    f = os.path.join(d, re.sub(r"[^\w.-]+", "_", "commits_%s_%s_%s_%d.json" % (repo, path, since, pages)))
    try:
        if time.time() - os.path.getmtime(f) < 7 * 86400:
            with open(f) as h:
                return json.load(h)
    except (OSError, ValueError):
        pass
    api, out, more = "https://api.github.com/repos/%s/commits" % repo, [], True
    when = since if re.fullmatch(r"\d{4}-\d\d-\d\d", since) else get(api + "/" + since)["commit"]["committer"]["date"][:10]
    for page in range(1, pages + 1):
        L = get("%s?since=%sT00:00:00Z&per_page=100&page=%d%s" % (api, when, page, "&path=" + path if path else ""))
        out += [[c["sha"][:10], c["commit"]["committer"]["date"][:10], c["commit"]["message"]] for c in L]
        more = len(L) == 100
        if not more:
            break
    try:
        os.makedirs(d, exist_ok=True)
        with open(f + ".tmp%d" % os.getpid(), "w") as h:
            json.dump([out, more], h)
        os.replace(h.name, f)
    except OSError:
        pass
    return out, more


def score(message, words):
    m = message.lower()
    sym = [k for k, rx in SYMPTOM.items() if re.search(rx, m)]
    own = [w for w in words if re.search(r"(?<![a-z0-9])%s" % re.escape(w), m)]
    title = message.split("\n", 1)[0].lower()
    fix = re.search(r"\bfix", title) and any(w in title for w in own)       # a fix that names your op may name no symptom
    if not sym and not fix:
        return 0, []
    return len(sym) + 2 * len(own) + 2 * any(re.search(SYMPTOM[k], title) for k in sym) + 2 * bool(fix), sym + own


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("component", nargs="?", choices=sorted(REPOS))
    ap.add_argument("--repo")
    ap.add_argument("--path")
    ap.add_argument("--since", required=True)
    ap.add_argument("--words", default="")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--pages", type=int, default=20, help="100 commits each")
    a = ap.parse_args(argv)
    if not a.component and not a.repo:
        ap.error("a component or --repo")
    repo, path = REPOS.get(a.component, (a.repo, ""))
    repo, path = a.repo or repo, a.path if a.path is not None else path
    words = [w.strip().lower() for w in a.words.split(",") if w.strip()]
    try:
        L, more = commits(repo, path, a.since, a.pages)
    except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
        print("KNOWN_FIXES=ERROR %s (offline, an unknown version, or the hourly limit): ledger it and go on" % str(e)[:160])
        return 2
    seen = []
    for sha, day, msg in L:
        s, on = score(msg, words)
        if s:
            seen.append((s, day, sha, on, msg.split("\n", 1)[0]))
    seen.sort(key=lambda x: (-x[0], x[1]))
    for s, d, sha, on, title in seen[:a.top]:
        print("KNOWN_FIX %s %s score=%d [%s] %s" % (sha, d, s, ",".join(on), title[:150]))
    print("KNOWN_FIXES=%d scanned=%d%s repo=%s%s since=%s" % (min(len(seen), a.top), len(L), " (stopped at --pages: older commits not read)" if more else "", repo, "/" + path if path else "", a.since))
    return 0


if __name__ == "__main__":
    sys.exit(main())
