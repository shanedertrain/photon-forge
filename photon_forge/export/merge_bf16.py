"""Offline BF16 merger: fold adapted backbone + linear LoRA (`b2 @ a2 * scale`) into a HF checkpoint.

Produces a clean, standard HuggingFace BF16 model folder ready for offline re-quantization
(e.g. `Morrowmake/fitq`, FP8, or GGUF) alongside a slim companion PHOTON bridge overlay
(containing `ContextChunker`, `ContextConverter`, and any optional nonlinear `ax/bx` residuals).
Folding `a2/b2` into BF16 before FITQ/FP8 eliminates runtime linear-LoRA overhead completely!
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import torch


def merge_linear_lora_delta(
    base_weight: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact FP32-accumulated merge `W_new = W_base + (b @ a) * scale`, cast back to `base_weight.dtype`.

    Supports both 2D dense matrices (`[out, in]`, `a: [r, in]`, `b: [out, r]`) and
    3D grouped MoE tensors (`[E, out, in]`, `a: [E, r, in]`, `b: [E, out, r]`).
    """
    delta = torch.matmul(b.float(), a.float()) * float(scale)
    if delta.shape != base_weight.shape:
        raise ValueError(f"Delta shape {tuple(delta.shape)} != base weight shape {tuple(base_weight.shape)}")
    return (base_weight.float() + delta).to(base_weight.dtype)


def merge_checkpoint_to_hf_bf16(
    base_model: torch.nn.Module,
    ckpt: Mapping[str, Any],
    base_model_dir: str | Path,
    out_hf_dir: str | Path,
    companion_overlay_dir: str | Path | None = None,
    keep_nonlinear_x: bool = True,
) -> dict[str, Any]:
    """Apply adapted backbone + linear LoRA (`a2/b2` or dense `a/b`) onto `base_model` and save HF BF16."""
    from photon_forge.export.overlay import export_photon_overlay

    lm = getattr(getattr(base_model, "model", base_model), "language_model", getattr(base_model, "model", base_model))
    sd = lm.state_dict()
    merged_bb = 0
    merged_lora_layers = 0
    retained_nonlinear_layers = 0

    with torch.no_grad():
        for name, val in (ckpt.get("backbone") or {}).items():
            if name in sd:
                sd[name].copy_(val.to(device=sd[name].device, dtype=sd[name].dtype))
                merged_bb += 1

        slim_lora: dict[str, dict[str, Any]] = {}
        for l_str, ld in (ckpt.get("lora") or {}).items():
            li = int(l_str)
            scale = float(ld["scale"])
            layer = lm.layers[li]
            # 1. Fold linear MoE `w2` LoRA (`a2/b2`) directly into `mlp.experts.down_proj`
            if ld.get("a2") is not None and ld.get("b2") is not None and hasattr(layer.mlp, "experts"):
                w_down = layer.mlp.experts.down_proj
                w_down.copy_(
                    merge_linear_lora_delta(
                        w_down.data,
                        ld["a2"].to(w_down.device),
                        ld["b2"].to(w_down.device),
                        scale,
                    )
                )
                merged_lora_layers += 1
            # 2. Fold linear dense LoRA (`a/b`) directly into `mlp.down_proj.weight`
            elif ld.get("a") is not None and ld.get("b") is not None and hasattr(layer.mlp, "down_proj"):
                w_down = layer.mlp.down_proj.weight
                w_down.copy_(
                    merge_linear_lora_delta(
                        w_down.data,
                        ld["a"].to(w_down.device),
                        ld["b"].to(w_down.device),
                        scale,
                    )
                )
                merged_lora_layers += 1

            # 3. Preserve optional nonlinear SiLU `ax/bx` in the slim companion overlay
            if keep_nonlinear_x and ld.get("ax") is not None and ld.get("bx") is not None:
                slim_lora[l_str] = {
                    "rank": ld["rank"],
                    "alpha": ld.get("alpha", ld["rank"] * scale),
                    "scale": scale,
                    "ax": ld["ax"],
                    "bx": ld["bx"],
                }
                retained_nonlinear_layers += 1

    out_path = Path(out_hf_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(str(out_path), safe_serialization=True)

    # Copy tokenizer & extra config metadata from source directory
    src = Path(base_model_dir)
    for fn in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        sp = src / fn
        if sp.exists() and not (out_path / fn).exists():
            shutil.copy2(sp, out_path / fn)

    # Strip any legacy quantization_config so FITQ/FP8 treats this cleanly as BF16
    cfg_p = out_path / "config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text())
        if "quantization_config" in cfg:
            del cfg["quantization_config"]
            cfg_p.write_text(json.dumps(cfg, indent=2) + "\n")

    if companion_overlay_dir is not None:
        slim_ckpt = {
            "chunk_size": ckpt["chunk_size"],
            "mid_dim": ckpt["mid_dim"],
            "chunker": ckpt["chunker"],
            "converter": ckpt["converter"],
            "backbone": {},  # already folded into the BF16 HF checkpoint!
            "lora": slim_lora,
            "meta": {**(ckpt.get("meta") or {}), "bf16_merged": True},
        }
        export_photon_overlay(slim_ckpt, companion_overlay_dir, schema="photon_v1", lora_quant="int8_rowwise")

    return {
        "out_hf_dir": str(out_path),
        "merged_backbone_tensors": merged_bb,
        "merged_linear_lora_layers": merged_lora_layers,
        "retained_nonlinear_layers": retained_nonlinear_layers,
    }
