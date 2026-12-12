"""Unit tests for WiSE-FT safetensors drafter blending."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from photon_forge.cli import main as cli_main
from photon_forge.wise_ft import wise_blend_safetensors


def _make_ckpt(root: Path, val: float, block_size: int = 8) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tensors = {
        "layer.weight": torch.full((4, 8), val, dtype=torch.bfloat16),
        "norm.weight": torch.full((8,), val * 2.0, dtype=torch.bfloat16),
    }
    save_file(tensors, str(root / "model.safetensors"))
    cfg = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": block_size}}
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


def test_wise_blend_70_30_and_cli(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "ft"
    out_dir = tmp_path / "out"
    _make_ckpt(base_dir, 1.0, block_size=8)
    _make_ckpt(ft_dir, 3.0, block_size=16)

    rep = wise_blend_safetensors(base_dir, ft_dir, out_dir, alpha=0.70, dtype="bfloat16")
    assert rep["tensor_count"] == 2
    assert rep["block_size"] == 16
    assert len(rep["sha256"]) == 64

    w = load_file(str(out_dir / "model.safetensors"))
    # 0.70 * 3.0 + 0.30 * 1.0 = 2.40
    assert torch.allclose(w["layer.weight"].float(), torch.full((4, 8), 2.40), atol=0.02)
    assert torch.allclose(w["norm.weight"].float(), torch.full((8,), 4.80), atol=0.04)

    # Boundary alpha=0.0 and alpha=1.0
    out0 = tmp_path / "out0"
    wise_blend_safetensors(base_dir, ft_dir, out0, alpha=0.0, block_size=8)
    assert torch.equal(load_file(str(out0 / "model.safetensors"))["layer.weight"], load_file(str(base_dir / "model.safetensors"))["layer.weight"])
    assert json.loads((out0 / "config.json").read_text())["dflash_config"]["block_size"] == 8

    out1 = tmp_path / "out1"
    rc = cli_main(["wise-blend", "--base-dir", str(base_dir), "--finetuned-dir", str(ft_dir), "--out-dir", str(out1), "--alpha", "1.0"])
    assert rc == 0
    assert torch.equal(load_file(str(out1 / "model.safetensors"))["layer.weight"], load_file(str(ft_dir / "model.safetensors"))["layer.weight"])


def test_wise_blend_refusals(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    ft_dir = tmp_path / "ft"
    out_dir = tmp_path / "out"
    _make_ckpt(base_dir, 1.0)
    _make_ckpt(ft_dir, 2.0)

    with pytest.raises(ValueError, match="alpha"):
        wise_blend_safetensors(base_dir, ft_dir, out_dir, alpha=1.2)
    with pytest.raises(ValueError, match="alpha"):
        wise_blend_safetensors(base_dir, ft_dir, out_dir, alpha=-0.1)

    # Key mismatch
    bad_key = tmp_path / "bad_key"
    bad_key.mkdir()
    save_file({"other": torch.ones((4, 8), dtype=torch.bfloat16)}, str(bad_key / "model.safetensors"))
    with pytest.raises(ValueError, match="key mismatch"):
        wise_blend_safetensors(base_dir, bad_key, out_dir, alpha=0.7)

    # Shape mismatch
    bad_shape = tmp_path / "bad_shape"
    bad_shape.mkdir()
    save_file(
        {"layer.weight": torch.ones((2, 8), dtype=torch.bfloat16), "norm.weight": torch.ones((8,), dtype=torch.bfloat16)},
        str(bad_shape / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        wise_blend_safetensors(base_dir, bad_shape, out_dir, alpha=0.7)

    # Non-finite values
    bad_nan = tmp_path / "bad_nan"
    bad_nan.mkdir()
    save_file(
        {"layer.weight": torch.full((4, 8), float("nan"), dtype=torch.bfloat16), "norm.weight": torch.ones((8,), dtype=torch.bfloat16)},
        str(bad_nan / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="non-finite"):
        wise_blend_safetensors(base_dir, bad_nan, out_dir, alpha=0.7)
