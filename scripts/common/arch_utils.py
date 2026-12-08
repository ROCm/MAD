"""Shared architecture detection, override resolution, and perf-path helpers.

Used by vllm, sglang, atom, and trtllm benchmark runners to avoid
duplicating GPU-detection and arch_overrides logic in each runner.
"""

import os
import re
import functools
import subprocess

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------

ARCH_OVERRIDES_KEY = 'arch_overrides'

_ARCH_FAMILY = {'sm_103': 'sm_100', 'sm_107': 'sm_100'}
_CANONICAL_ARCH_RE = re.compile(r'^(gfx[0-9a-f]+|sm_\d+)$')

DEFAULT_MERGE_SECTIONS = ('env', 'extra_args', 'bench_args')

# ---------------------------------------------------------------------------
# Architecture detection
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _detect_arch():
    """Ask ROCm or NVIDIA for the local architecture; '' when it cannot be determined."""
    try:
        out = subprocess.run(['rocm_agent_enumerator'], capture_output=True,
                             text=True, timeout=10)
        targets = [t for t in out.stdout.split() if t.startswith('gfx') and t != 'gfx000']
        if targets:
            return targets[0]
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10)
        caps = [c.strip() for c in out.stdout.split('\n') if c.strip()]
        if caps:
            major, minor = caps[0].split('.')
            return f"sm_{major}{minor}"
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    return ''


def current_arch():
    """GPU architecture for this host, e.g. 'gfx950' or 'sm_90'; 'unknown' if undetermined.

    The env var may contain a product name (e.g. 'NVIDIA B200') rather than a
    canonical architecture id — only trust gfx*/sm_* values.
    """
    env_arch = os.environ.get('MAD_SYSTEM_GPU_ARCHITECTURE', '')
    if env_arch and _CANONICAL_ARCH_RE.match(env_arch):
        return env_arch
    return _detect_arch() or 'unknown'

# ---------------------------------------------------------------------------
# Override helpers
# ---------------------------------------------------------------------------


def _overlay(common, override):
    """Return `common` with `override` applied on top — override wins.

    A null (YAML `~`) value deletes the key.
    """
    out = dict(common or {})
    for k, v in (override or {}).items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    return out


def apply_arch_overrides(entry, arch, merge_sections=None):
    """Resolve `entry`'s `arch_overrides` block against `arch`.

    Returns `(resolved_entry, applied)`. `merge_sections` controls which
    dict-valued keys are merged key-by-key rather than replaced wholesale.
    """
    if merge_sections is None:
        merge_sections = DEFAULT_MERGE_SECTIONS
    resolved = dict(entry or {})
    sections = resolved.pop(ARCH_OVERRIDES_KEY, None) or {}
    applied = {}
    match = sections.get(arch) or sections.get(_ARCH_FAMILY.get(arch, '')) or {}
    for key, value in match.items():
        if key in merge_sections:
            resolved[key] = _overlay(resolved.get(key) or {}, value)
            applied[key] = sorted(value or {})
        else:
            resolved[key] = value
            applied[key] = value
    return resolved, applied

# ---------------------------------------------------------------------------
# Perf file vendor auto-selection
# ---------------------------------------------------------------------------


def resolve_perf_path(config_dir, explicit_perf_path=None):
    """Return the perf config path, auto-selecting perf_nvidia.yaml when appropriate."""
    if explicit_perf_path:
        return explicit_perf_path
    gpu_vendor = os.environ.get('MAD_GPU_VENDOR', '').upper()
    if gpu_vendor == 'NVIDIA':
        nvidia_perf = os.path.join(config_dir, 'perf_nvidia.yaml')
        if os.path.exists(nvidia_perf):
            print(f"Auto-selected perf_nvidia.yaml for GPU vendor: {gpu_vendor}")
            return nvidia_perf
        print(f"perf_nvidia.yaml not found, falling back to perf.yaml")
    return os.path.join(config_dir, 'perf.yaml')
