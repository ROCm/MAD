#!/usr/bin/env python3
"""Print the vLLM requirements (common + rocm) the installed environment does not meet,
skipping the packages the base image pins (torch, triton, amd-aiter, flydsl).
Usage: unmet_requirements.py <vllm-src> [--check]  (--check exits 1 if any are unmet)."""
import importlib.metadata as md
import sys

from packaging.requirements import Requirement

PINNED = {"torch", "torchvision", "torchaudio", "triton", "amd-aiter", "flydsl"}
src = sys.argv[1]
unmet = []
for name in ("requirements/common.txt", "requirements/rocm.txt"):
    for line in open(f"{src}/{name}"):
        line = line.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        try:
            req = Requirement(line)
        except ValueError:
            continue
        if req.name.lower() in PINNED or (req.marker and not req.marker.evaluate()):
            continue
        try:
            ok = not req.specifier or req.specifier.contains(md.version(req.name), prereleases=True)
        except md.PackageNotFoundError:
            ok = False
        if not ok:
            unmet.append(str(req))
print("\n".join(unmet))
sys.exit(1 if "--check" in sys.argv and unmet else 0)
