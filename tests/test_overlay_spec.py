"""Tests for photon_v1 and track2_looped_core_photon overlay export, INT8 packing, and tamper checks."""
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from photon_forge.bridge import ContextChunker, ContextConverter
from photon_forge.export.overlay import export_photon_overlay, verify_overlay_dir


def _dummy_ckpt(has_mid: bool = True) -> dict:
    H, C = 32, 2
    ch = ContextChunker(H, C, mid_dim=H, score_hid=16)
    cv = ContextConverter(H, C, mid_dim=H, has_mid_block=has_mid)
    return {
        "chunk_size": C,
        "mid_dim": H,
        "chunker": ch.state_dict(),
        "converter": cv.state_dict(),
        "backbone": {"layers.6.input_layernorm.weight": torch.ones(H, dtype=torch.float32)},
        "lora": {
            "6": {
                "rank": 4,
                "alpha": 8.0,
                "scale": 2.0,
                "a2": torch.randn(4, 4, 16, dtype=torch.bfloat16) * 0.05,
                "b2": torch.randn(4, H, 4, dtype=torch.bfloat16) * 0.05,
                "ax": torch.randn(4, 4, H, dtype=torch.bfloat16) * 0.05,
                "bx": torch.randn(4, H, 4, dtype=torch.bfloat16) * 0.05,
            }
        },
        "meta": {"unit_test": True},
    }


@pytest.mark.parametrize("schema", ["photon_v1", "track2_looped_core_photon"])
@pytest.mark.parametrize("lora_quant", ["bf16", "int8_rowwise"])
def test_export_and_verify_overlay_roundtrip(tmp_path: Path, schema: str, lora_quant: str) -> None:
    out_dir = tmp_path / f"{schema}_{lora_quant}"
    sf_path = export_photon_overlay(_dummy_ckpt(), out_dir, schema=schema, lora_quant=lora_quant, split_layers=(6, 18))
    rep = verify_overlay_dir(out_dir)
    assert rep["tensors"] > 10

    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        pfx = "track2" if schema == "track2_looped_core_photon" else "photon"
        if lora_quant == "int8_rowwise":
            assert f"{pfx}.moe_lora.6.a2.q" in keys
            assert f"{pfx}.moe_lora.6.a2.scale" in keys
            assert f.get_tensor(f"{pfx}.moe_lora.6.a2.q").dtype == torch.int8
        else:
            assert f"{pfx}.moe_lora.6.a2" in keys
            assert f.get_tensor(f"{pfx}.moe_lora.6.a2").dtype == torch.bfloat16

    # Planted fault: corrupting 1 byte must fail SHA-256 verification loudly!
    raw = bytearray(sf_path.read_bytes())
    raw[-1] ^= 0xFF
    sf_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_overlay_dir(out_dir)

    # Confirm config records exact split_layers
    cfg_p = out_dir / ("track2_config.json" if schema == "track2_looped_core_photon" else "photon_config.json")
    cfg = json.loads(cfg_p.read_text())
    assert cfg["prelude_end"] == 6 and cfg["coda_start"] == 18
