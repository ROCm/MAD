#!/usr/bin/env python3
"""Patch vLLM v0.31's env_override.py to avoid libkineto/HSA tool conflict.

vLLM's _maybe_promote_torch_symbols_for_rocm() loads libtorch_cpu.so with
RTLD_GLOBAL before `import torch`. This pulls libhsa-runtime64 into the
global symbol scope, preventing external HSA tools (loaded via HSA_TOOLS_LIB)
from registering their OnLoad callback — the tool's queue intercept never
fires and zero GPU kernel records are captured.

This script patches the installed env_override.py in-place to skip the
RTLD_GLOBAL promotion when HSA_TOOLS_LIB is set.

Usage (inside container, before running vllm):
    python3 patch_libkineto_conflict.py [--dry-run]
"""
import argparse
import importlib.util
import os
import re
import sys


def find_env_override():
    spec = importlib.util.find_spec("vllm")
    if not spec:
        return None
    if spec.submodule_search_locations:
        vllm_dir = spec.submodule_search_locations[0]
    elif spec.origin:
        vllm_dir = os.path.dirname(spec.origin)
    else:
        return None
    return os.path.join(vllm_dir, "env_override.py")


PATCH_MARKER = "# PATCHED: skip RTLD_GLOBAL when external profiler active"

CALL_PATTERN = re.compile(
    r'^\s*(_maybe_promote_torch_symbols_for_rocm\(\))\s*$',
    re.MULTILINE,
)

CALL_REPLACEMENT = (
    'if not os.environ.get("HSA_TOOLS_LIB"):  ' + PATCH_MARKER + '\n'
    r'    \1'
)


def patch(path, dry_run=False):
    with open(path, "r") as f:
        src = f.read()

    if PATCH_MARKER in src:
        print(f"Already patched: {path}")
        return True

    if "HSA_TOOLS_LIB" in src:
        print(f"Upstream fix already present (HSA_TOOLS_LIB guard found): {path}")
        return True

    if "_maybe_promote_torch_symbols_for_rocm" not in src:
        print(f"SKIP: _maybe_promote_torch_symbols_for_rocm not found in {path} "
              f"(may be a different vLLM version)", file=sys.stderr)
        return True

    new_src, count = CALL_PATTERN.subn(CALL_REPLACEMENT, src, count=1)
    if count == 0:
        print(f"ERROR: found the function but not its module-level call in {path}",
              file=sys.stderr)
        return False

    if dry_run:
        print(f"Would patch: {path}")
        for line in new_src.splitlines():
            if PATCH_MARKER in line or "HSA_TOOLS_LIB" in line:
                print(f"  {line}")
        return True

    with open(path, "w") as f:
        f.write(new_src)
    print(f"Patched: {path}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be changed without modifying files")
    parser.add_argument("--path", type=str, default=None,
                        help="Explicit path to env_override.py (auto-detected if omitted)")
    args = parser.parse_args()

    path = args.path or find_env_override()
    if not path or not os.path.exists(path):
        print(f"ERROR: env_override.py not found (searched: {path})", file=sys.stderr)
        sys.exit(1)

    if not patch(path, dry_run=args.dry_run):
        sys.exit(1)


if __name__ == "__main__":
    main()
