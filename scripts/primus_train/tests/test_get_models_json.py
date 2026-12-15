#!/usr/bin/env python3
"""get_models_json must give every discovered Primus config a unique madengine name."""

import importlib.util
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("madengine")

MODULE = Path(__file__).resolve().parents[1] / "get_models_json.py"
_spec = importlib.util.spec_from_file_location("primus_get_models_json", MODULE)
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)


def _discover(root: Path):
    _mod.PRIMUS_ROOT = str(root)
    _mod.CONFIGS_GLOB = str(root / "examples" / "*" / "configs" / "**" / "*.yaml")
    return {m.name: m for m in _mod.list_models() if m.name != "default"}


def _touch(root: Path, rel: str):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("modules: {}\n")


def test_same_file_name_in_two_subfolders_gets_distinct_names():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = "examples/vision/configs/MI355X"
        _touch(root, f"{base}/dynamic/stage1-posttrain.yaml")
        _touch(root, f"{base}/pinned/stage1-posttrain.yaml")
        _touch(root, f"{base}/vggt-posttrain.yaml")
        models = _discover(root)
        assert sorted(models) == [
            "vision_MI355X_dynamic_stage1-posttrain",
            "vision_MI355X_pinned_stage1-posttrain",
            "vision_MI355X_vggt-posttrain",
        ]
        assert models["vision_MI355X_pinned_stage1-posttrain"].args == (
            f"--config_path {base}/pinned/stage1-posttrain.yaml"
        )


def test_names_without_a_collision_are_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _touch(root, "examples/megatron/configs/MI355X/llama3.1_8B-BF16-pretrain.yaml")
        _touch(root, "examples/megatron/configs/MI355X/diffusion/flux_535m_pretrain.yaml")
        _touch(root, "examples/torchtitan/configs/MI300X/llama3.1_8B-BF16-pretrain.yaml")
        models = _discover(root)
        assert sorted(models) == [
            "megatron_MI355X_flux_535m_pretrain",
            "megatron_MI355X_llama3.1_8B-BF16-pretrain",
            "torchtitan_MI300X_llama3.1_8B-BF16-pretrain",
        ]
        assert max(Counter(m.name for m in models.values()).values()) == 1
