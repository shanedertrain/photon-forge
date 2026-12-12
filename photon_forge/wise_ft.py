"""WiSE-FT weight-space ensembling for lossless speculative drafters (DFlash2 / PHOTON).

Blends a fine-tuned drafter checkpoint with its pretrained base weights in FP32
(``alpha * finetuned + (1 - alpha) * base``) before casting back to BF16/FP16.
Used to retain general-domain breadth from a pretrained B=8 drafter while keeping
the longer-horizon acceptance gains of an on-policy B=16 distillation run.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wise_blend_safetensors(
    base_dir: str | Path,
    finetuned_dir: str | Path,
    out_dir: str | Path,
    *,
    alpha: float = 0.70,
    weights_name: str = "model.safetensors",
    block_size: int | None = None,
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Blend two same-shape safetensors checkpoints: ``alpha * finetuned + (1 - alpha) * base``.

    Args:
        base_dir: Directory containing the base ``model.safetensors`` (and ``config.json``).
        finetuned_dir: Directory containing the fine-tuned ``model.safetensors`` (and ``config.json``).
        out_dir: Output directory to write blended ``model.safetensors`` and ``config.json``.
        alpha: Blend weight on ``finetuned_dir`` in ``[0.0, 1.0]``. Default ``0.70`` (70/30 WiSE-FT).
        weights_name: Safetensors filename inside both directories.
        block_size: Optional override for ``dflash_config.block_size`` in output ``config.json``.
        dtype: Output tensor dtype (``bfloat16``, ``float16``, or ``float32``).

    Returns:
        Summary dict containing ``out_dir``, ``alpha``, ``tensor_count``, ``sha256``, and ``block_size``.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"unsupported dtype {dtype!r}; choose from {sorted(_DTYPE_MAP)}")
    out_dtype = _DTYPE_MAP[dtype]

    base_path = Path(base_dir) / weights_name
    ft_path = Path(finetuned_dir) / weights_name
    if not base_path.is_file():
        raise FileNotFoundError(f"missing base weights: {base_path}")
    if not ft_path.is_file():
        raise FileNotFoundError(f"missing finetuned weights: {ft_path}")

    w_base = load_file(str(base_path), device="cpu")
    w_ft = load_file(str(ft_path), device="cpu")

    if set(w_base.keys()) != set(w_ft.keys()):
        only_base = sorted(set(w_base.keys()) - set(w_ft.keys()))
        only_ft = sorted(set(w_ft.keys()) - set(w_base.keys()))
        raise ValueError(
            f"checkpoint key mismatch (only_base={only_base[:4]}, only_ft={only_ft[:4]})"
        )

    blended: dict[str, torch.Tensor] = {}
    for key in sorted(w_base.keys()):
        tb = w_base[key]
        tf = w_ft[key]
        if tb.shape != tf.shape:
            raise ValueError(f"shape mismatch for {key}: base={tuple(tb.shape)} vs ft={tuple(tf.shape)}")
        if tb.is_floating_point() and tf.is_floating_point():
            bf32 = tb.to(torch.float32)
            ff32 = tf.to(torch.float32)
            if not torch.isfinite(bf32).all() or not torch.isfinite(ff32).all():
                raise ValueError(f"non-finite values in tensor {key}")
            out_t = (alpha * ff32 + (1.0 - alpha) * bf32).to(out_dtype).contiguous()
        else:
            out_t = tf.clone().contiguous()
        blended[key] = out_t

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_weights = out_root / weights_name
    save_file(blended, str(out_weights))

    # Prefer finetuned config.json (captures updated block_size / metadata), falling back to base.
    cfg_src = Path(finetuned_dir) / "config.json"
    if not cfg_src.is_file():
        cfg_src = Path(base_dir) / "config.json"
    out_block_size: int | None = None
    if cfg_src.is_file():
        cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
        if block_size is not None:
            if block_size <= 0:
                raise ValueError(f"block_size must be positive, got {block_size}")
            cfg.setdefault("dflash_config", {})["block_size"] = int(block_size)
        if isinstance(cfg.get("dflash_config"), dict) and "block_size" in cfg["dflash_config"]:
            out_block_size = int(cfg["dflash_config"]["block_size"])
        (out_root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Carry license if present and not already written.
    for fname in ("LICENSE", "NOTICE"):
        src = Path(base_dir) / fname
        dst = out_root / fname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)

    sha = _sha256_file(out_weights)
    return {
        "out_dir": str(out_root),
        "weights": str(out_weights),
        "alpha": float(alpha),
        "dtype": str(out_dtype),
        "tensor_count": len(blended),
        "block_size": out_block_size,
        "sha256": sha,
    }
