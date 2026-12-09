"""Export engine-independent PHOTON overlays (`photon_config.json` + `photon_overlay.safetensors`).

Supports two schema profiles:
  - `photon_v1`: generic schema for any `ModelAdapter` (`HFTransformerAdapter`, custom MoEs, etc.),
    with optional pre-quantized per-row INT8 LoRA tensors (`*.q` + `*.scale`).
  - `track2_looped_core_photon`: exact drop-in schema consumed by `inkling-cmp-engine --track2`
    (`track2_config.json` + `track2_overlay.safetensors`, BF16 LoRA quantized to INT8 on load).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Literal, Mapping

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from photon_forge.lora import quantize_rowwise_i8


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def export_photon_overlay(
    ckpt: Mapping[str, Any],
    out_dir: str | Path,
    schema: Literal["photon_v1", "track2_looped_core_photon"] = "photon_v1",
    lora_quant: Literal["bf16", "int8_rowwise"] = "bf16",
    split_layers: tuple[int, int] | None = None,
    rms_eps: float = 1e-4,
) -> Path:
    """Export a trained PHOTON checkpoint dict into a verified, self-contained overlay directory."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    C = int(ckpt["chunk_size"])
    mid = int(ckpt["mid_dim"])
    pfx = "track2" if schema == "track2_looped_core_photon" else "photon"
    tensors: dict[str, torch.Tensor] = {}

    # 1. Adapted non-expert backbone tensors (attention, norms, routers)
    for name, val in (ckpt.get("backbone") or {}).items():
        t = val.detach().cpu().contiguous()
        if t.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            t = t.to(torch.bfloat16)
        tensors[name] = t

    # 2. Optional standalone runtime LoRA tensors
    lora_state = ckpt.get("lora") or {}
    lora_layers: list[int] = []
    lora_rank = 0
    lora_scale = 0.0
    has_w2 = False
    has_x = False

    def _emit_lora(base_key: str, tensor: torch.Tensor) -> None:
        if lora_quant == "int8_rowwise":
            q, sc = quantize_rowwise_i8(tensor)
            tensors[f"{base_key}.q"] = q
            tensors[f"{base_key}.scale"] = sc
        else:
            tensors[base_key] = tensor.detach().cpu().to(torch.bfloat16).contiguous()

    for l_str in sorted(lora_state.keys(), key=int):
        li = int(l_str)
        ld = lora_state[l_str]
        lora_layers.append(li)
        lora_rank = int(ld["rank"])
        lora_scale = float(ld["scale"])
        # MoE adapter (`a2/b2`, `ax/bx`)
        if ld.get("a2") is not None and ld.get("b2") is not None:
            has_w2 = True
            a2 = ld["a2"].detach().cpu().to(torch.bfloat16).contiguous()
            b2_t = ld["b2"].detach().cpu().transpose(-1, -2).to(torch.bfloat16).contiguous()
            _emit_lora(f"{pfx}.moe_lora.{li}.a2", a2)
            _emit_lora(f"{pfx}.moe_lora.{li}.b2_t", b2_t)
        if ld.get("ax") is not None and ld.get("bx") is not None:
            has_x = True
            ax = ld["ax"].detach().cpu().to(torch.bfloat16).contiguous()
            bx_t = ld["bx"].detach().cpu().transpose(-1, -2).to(torch.bfloat16).contiguous()
            _emit_lora(f"{pfx}.moe_lora.{li}.ax", ax)
            _emit_lora(f"{pfx}.moe_lora.{li}.bx_t", bx_t)
        # Dense adapter (`a/b`)
        if ld.get("a") is not None and ld.get("b") is not None:
            has_w2 = True
            a = ld["a"].detach().cpu().to(torch.bfloat16).contiguous()
            b_t = ld["b"].detach().cpu().transpose(-1, -2).to(torch.bfloat16).contiguous()
            _emit_lora(f"{pfx}.dense_lora.{li}.a", a)
            _emit_lora(f"{pfx}.dense_lora.{li}.b_t", b_t)

    # 3. ContextChunker bridge tensors
    ch = ckpt["chunker"]
    tensors[f"{pfx}.chunker.pos_emb"] = ch["pos_emb"].detach().cpu().float().contiguous()
    tensors[f"{pfx}.chunker.score_fc1.weight"] = ch["score_fc1.weight"].detach().cpu().to(torch.bfloat16).contiguous()
    tensors[f"{pfx}.chunker.score_fc1.bias"] = ch["score_fc1.bias"].detach().cpu().float().contiguous()
    tensors[f"{pfx}.chunker.score_fc2.weight"] = ch["score_fc2.weight"].detach().cpu().float().reshape(-1).contiguous()
    tensors[f"{pfx}.chunker.score_fc2.bias"] = ch["score_fc2.bias"].detach().cpu().float().reshape(1).contiguous()
    tensors[f"{pfx}.chunker.score_pos"] = ch["score_pos"].detach().cpu().float().contiguous()
    tensors[f"{pfx}.chunker.norm.weight"] = ch["norm.weight"].detach().cpu().float().contiguous()
    tensors[f"{pfx}.chunker.w_gate_up"] = torch.cat(
        [
            ch["w_gate.weight"].detach().cpu().to(torch.bfloat16),
            ch["w_up.weight"].detach().cpu().to(torch.bfloat16),
        ],
        dim=0,
    ).contiguous()
    tensors[f"{pfx}.chunker.w_down"] = ch["w_down.weight"].detach().cpu().to(torch.bfloat16).contiguous()

    # 4. ContextConverter bridge tensors
    cv = ckpt["converter"]
    H = int(cv["bos_h"].numel())
    tensors[f"{pfx}.converter.bos_h"] = cv["bos_h"].detach().cpu().reshape(H).to(torch.bfloat16).contiguous()
    tensors[f"{pfx}.converter.z_norm.weight"] = cv["z_norm.weight"].detach().cpu().float().contiguous()
    tensors[f"{pfx}.converter.p_norm.weight"] = cv["p_norm.weight"].detach().cpu().float().contiguous()
    tensors[f"{pfx}.converter.z_to_slots"] = cv["z_to_slots.weight"].detach().cpu().to(torch.bfloat16).contiguous()
    tensors[f"{pfx}.converter.off_emb"] = cv["off_emb"].detach().cpu().float().contiguous()
    has_mid = "bos_mid" in cv and cv["bos_mid"] is not None
    if has_mid:
        tensors[f"{pfx}.converter.bos_mid"] = cv["bos_mid"].detach().cpu().reshape(H).to(torch.bfloat16).contiguous()
        tensors[f"{pfx}.converter.mid_norm.weight"] = cv["mid_norm.weight"].detach().cpu().float().contiguous()
        tensors[f"{pfx}.converter.mid_to_slots"] = cv["mid_to_slots.weight"].detach().cpu().to(torch.bfloat16).contiguous()
        tensors[f"{pfx}.converter.mid_off_emb"] = cv["mid_off_emb"].detach().cpu().float().contiguous()
    tensors[f"{pfx}.converter.w_fuse_gu"] = torch.cat(
        [
            cv["fuse_gate.weight"].detach().cpu().to(torch.bfloat16),
            cv["mlp_gate.weight"].detach().cpu().to(torch.bfloat16),
            cv["mlp_up.weight"].detach().cpu().to(torch.bfloat16),
        ],
        dim=0,
    ).contiguous()
    tensors[f"{pfx}.converter.fuse_gate_bias"] = cv["fuse_gate.bias"].detach().cpu().float().contiguous()
    tensors[f"{pfx}.converter.mlp_down"] = cv["mlp_down.weight"].detach().cpu().to(torch.bfloat16).contiguous()

    sf_name = "track2_overlay.safetensors" if schema == "track2_looped_core_photon" else "photon_overlay.safetensors"
    cfg_name = "track2_config.json" if schema == "track2_looped_core_photon" else "photon_config.json"
    sf_path = out_path / sf_name
    save_file(tensors, str(sf_path))
    os.chmod(sf_path, 0o644)

    cfg: dict[str, Any] = {
        "arch": schema,
        "chunk_size": C,
        "mid_dim": mid,
        "rms_eps": rms_eps,
        "overlay_file": sf_name,
        "overlay_sha256": _sha256_file(sf_path),
        "num_tensors": len(tensors),
        "num_backbone_tensors": len(ckpt.get("backbone") or {}),
        "has_mid_block": has_mid,
        "lora_quant": lora_quant,
        "moe_lora_rank": lora_rank,
        "moe_lora_scale": lora_scale,
        "moe_lora_layers": lora_layers,
        "moe_lora_has_w2": has_w2,
        "moe_lora_has_x": has_x,
        "source_meta": ckpt.get("meta") or {},
    }
    if split_layers is not None:
        cfg["prelude_end"] = int(split_layers[0])
        cfg["coda_start"] = int(split_layers[1])
    (out_path / cfg_name).write_text(json.dumps(cfg, indent=2) + "\n")
    dt = time.perf_counter() - t0
    print(f"[EXPORT] {len(tensors)} tensors ({sf_path.stat().st_size / 1e6:.1f} MB) -> {sf_path} in {dt:.2f}s", flush=True)
    return sf_path


def verify_overlay_dir(overlay_dir: str | Path) -> dict[str, Any]:
    """Independently verify an exported overlay folder's JSON config, SHA-256, and finite tensor values."""
    p = Path(overlay_dir)
    cfg_path = p / "photon_config.json" if (p / "photon_config.json").exists() else p / "track2_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No photon_config.json or track2_config.json found in {p}")
    cfg = json.loads(cfg_path.read_text())
    sf_path = p / cfg["overlay_file"]
    if not sf_path.exists():
        raise FileNotFoundError(f"Missing overlay file {sf_path}")
    actual_sha = _sha256_file(sf_path)
    if "overlay_sha256" in cfg and cfg["overlay_sha256"] != actual_sha:
        raise ValueError(f"SHA-256 mismatch: expected {cfg['overlay_sha256']}, got {actual_sha}")

    n_tensors = 0
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if t.is_floating_point() and not torch.isfinite(t).all():
                raise ValueError(f"Non-finite values in tensor {k}")
            n_tensors += 1
    return {"config": cfg_path.name, "overlay": sf_path.name, "tensors": n_tensors, "sha256": actual_sha}
