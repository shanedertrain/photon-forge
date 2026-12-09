"""Model-agnostic DDP PHOTON distillation trainer (supports HFTransformerAdapter & Inkling2LoopAdapter)."""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from photon_forge.adapters import ModelAdapter, run_photon_train_forward
from photon_forge.bridge import ContextChunker, ContextConverter
from photon_forge.data.tap_dataset import SingleTapDataset
from photon_forge.train.losses import full_vocab_tap3_loss


@dataclass
class DistillConfig:
    chunk_size: int = 2
    total_steps: int = 200
    grad_accum: int = 1
    lr_bridge: float = 5.0e-4
    lr_backbone: float = 5.0e-5
    lr_lora: float = 1.5e-4
    w_comp: float = 3.0
    w_hid: float = 0.20
    w_ce: float = 0.05
    freeze_backbone: bool = False
    grad_ckpt: bool = True
    eval_every: int = 50
    save_every: int = 50
    out_dir: str = "./photon_out"


def save_photon_checkpoint(
    out_dir: str,
    tag: str,
    chunker: ContextChunker,
    converter: ContextConverter,
    param_names: list[str],
    backbone_params: list[nn.Parameter],
    meta: dict[str, Any],
    lora_dict: Optional[nn.ModuleDict] = None,
) -> str:
    """Atomically save a full PHOTON training checkpoint (bridges + adapted backbone + runtime LoRA)."""
    os.makedirs(out_dir, exist_ok=True)
    lora_out: dict[str, dict[str, Any]] = {}
    if lora_dict is not None:
        for k, mod in lora_dict.items():
            entry: dict[str, Any] = {
                "rank": int(mod.rank),
                "alpha": float(mod.alpha),
                "scale": float(mod.scale),
            }
            for fn in ("a2", "b2", "ax", "bx", "a", "b"):
                t = getattr(mod, fn, None)
                if t is not None:
                    entry[fn] = t.detach().cpu()
            lora_out[k] = entry

    ckpt = {
        "meta": meta,
        "chunk_size": chunker.C,
        "mid_dim": chunker.mid_dim,
        "chunker": {k: v.detach().cpu() for k, v in chunker.state_dict().items()},
        "converter": {k: v.detach().cpu() for k, v in converter.state_dict().items()},
        "backbone": {n: p.detach().cpu() for n, p in zip(param_names, backbone_params)},
        "lora": lora_out,
    }
    tmp = os.path.join(out_dir, f"{tag}.pt.tmp")
    dst = os.path.join(out_dir, f"{tag}.pt")
    torch.save(ckpt, tmp)
    os.replace(tmp, dst)
    return dst


def load_photon_checkpoint(
    path: str,
    chunker: ContextChunker,
    converter: ContextConverter,
    param_names: list[str],
    backbone_params: list[nn.Parameter],
    lora_dict: Optional[nn.ModuleDict] = None,
) -> tuple[dict[str, Any], int]:
    """Load bridges, adapted backbone tensors, and runtime LoRA from a saved checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    chunker.load_state_dict(ckpt["chunker"])
    converter.load_state_dict(ckpt["converter"])
    bb = ckpt.get("backbone") or {}
    loaded = 0
    with torch.no_grad():
        for n, p in zip(param_names, backbone_params):
            if n in bb:
                p.copy_(bb[n].to(device=p.device, dtype=p.dtype))
                loaded += 1
        if lora_dict is not None and ckpt.get("lora"):
            for k, mod in lora_dict.items():
                if k in ckpt["lora"]:
                    ld = ckpt["lora"][k]
                    for fn in ("a2", "b2", "ax", "bx", "a", "b"):
                        dst_p = getattr(mod, fn, None)
                        src_t = ld.get(fn)
                        if dst_p is not None and src_t is not None:
                            dst_p.copy_(src_t.to(device=dst_p.device, dtype=dst_p.dtype))
    return ckpt.get("meta") or {}, loaded


def run_distillation(
    adapter: ModelAdapter,
    chunker: ContextChunker,
    converter: ContextConverter,
    train_ds: SingleTapDataset,
    val_ds: Optional[SingleTapDataset],
    cfg: DistillConfig,
    lora_dict: Optional[nn.ModuleDict] = None,
    resume_path: str = "",
) -> dict[str, Any]:
    """Run single-GPU or torchrun multi-GPU DDP distillation with optional `--freeze-backbone`."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = next(chunker.parameters()).device

    param_names, backbone_params = adapter.collect_backbone_params(include_routers=True)
    if resume_path:
        load_photon_checkpoint(resume_path, chunker, converter, param_names, backbone_params, lora_dict=lora_dict)

    # Configure exact requires_grad masks
    for p in adapter.lm_head_weight().detach():  # noqa: B007
        pass
    if cfg.freeze_backbone:
        chunker.requires_grad_(False)
        converter.requires_grad_(False)
        for p in backbone_params:
            p.requires_grad_(False)
        bridge_params: list[nn.Parameter] = []
        bb_refs: list[nn.Parameter] = []
        bb_fp32: list[nn.Parameter] = []
    else:
        chunker.requires_grad_(True)
        converter.requires_grad_(True)
        for p in backbone_params:
            p.requires_grad_(True)
        bridge_params = list(chunker.parameters()) + list(converter.parameters())
        bb_refs = list(backbone_params)
        bb_fp32 = [p.detach().float().clone().requires_grad_(True) for p in bb_refs]

    lora_refs: list[nn.Parameter] = []
    lora_fp32: list[nn.Parameter] = []
    if lora_dict is not None:
        for p in lora_dict.parameters():
            p.requires_grad_(True)
            lora_refs.append(p)
            lora_fp32.append(p.detach().float().clone().requires_grad_(True))

    all_refs = bb_refs + lora_refs
    all_fp32 = bb_fp32 + lora_fp32

    param_groups: list[dict[str, Any]] = []
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": cfg.lr_bridge, "weight_decay": 1e-4})
    if bb_fp32:
        param_groups.append({"params": bb_fp32, "lr": cfg.lr_backbone, "weight_decay": 1e-3})
    if lora_fp32:
        param_groups.append({"params": lora_fp32, "lr": cfg.lr_lora, "weight_decay": 1e-3})
    if not param_groups:
        raise ValueError("No trainable parameters! Attach runtime LoRA or set freeze_backbone=False.")

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    warmup = max(2, min(20, cfg.total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, cfg.total_steps - warmup))),
    )

    unembed = adapter.lm_head_weight().detach()
    freeze_upto = adapter.prelude_end if cfg.freeze_backbone else max(0, adapter.prelude_end - 1)
    rng = random.Random(2026 + rank * 997)
    order = list(range(len(train_ds)))
    rng.shuffle(order)
    ptr = rank
    history: list[dict[str, Any]] = []
    best_kl = 1e9

    for step in range(1, cfg.total_steps + 1):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for p in all_refs:
            p.grad = None

        acc_kl = 0.0
        for _ in range(cfg.grad_accum):
            idx = order[ptr % len(order)]
            ptr += world
            ids_1d, tap3, lmask, _ = train_ds.get(idx)
            ids = ids_1d.unsqueeze(0).to(device)
            h = run_photon_train_forward(
                adapter, chunker, converter, ids, grad_ckpt=cfg.grad_ckpt, freeze_prelude_upto=freeze_upto
            )
            m = full_vocab_tap3_loss(
                unembed,
                h,
                tap3,
                ids,
                lmask,
                w_comp=cfg.w_comp,
                w_hid=cfg.w_hid,
                w_ce=cfg.w_ce,
                softcap=adapter.logit_softcap,
                backward=True,
                loss_scale=1.0 / cfg.grad_accum,
            )
            acc_kl += m["kl"] / cfg.grad_accum

        for p_ref, p_fp in zip(all_refs, all_fp32):
            if p_ref.grad is not None:
                p_fp.grad = p_ref.grad.float()
                p_ref.grad = None
        if world > 1 and dist.is_initialized():
            for p in bridge_params + all_fp32:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        if bridge_params:
            torch.nn.utils.clip_grad_norm_(bridge_params, 1.0)
        if bb_fp32:
            torch.nn.utils.clip_grad_norm_(bb_fp32, 1.0)
        if lora_fp32:
            torch.nn.utils.clip_grad_norm_(lora_fp32, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p_ref, p_fp in zip(all_refs, all_fp32):
                p_ref.copy_(p_fp.to(p_ref.dtype))

        if rank == 0 and (step % max(1, cfg.eval_every) == 0 or step == cfg.total_steps):
            val_kl = acc_kl
            if val_ds is not None and len(val_ds) > 0:
                v_sum = 0.0
                n_v = min(len(val_ds), 16)
                with torch.no_grad():
                    for vi in range(n_v):
                        ids_1d, tap3, lmask, _ = val_ds.get(vi)
                        ids = ids_1d.unsqueeze(0).to(device)
                        h = run_photon_train_forward(adapter, chunker, converter, ids, grad_ckpt=False)
                        vm = full_vocab_tap3_loss(
                            unembed, h, tap3, ids, lmask, softcap=adapter.logit_softcap, backward=False
                        )
                        v_sum += vm["kl"]
                val_kl = v_sum / n_v
            rec = {"step": step, "train_kl": round(acc_kl, 5), "val_kl": round(val_kl, 5), "step_s": round(time.perf_counter() - t0, 2)}
            history.append(rec)
            if val_kl < best_kl:
                best_kl = val_kl
                save_photon_checkpoint(cfg.out_dir, "best", chunker, converter, param_names, backbone_params, rec, lora_dict)
            if cfg.save_every > 0 and (step % cfg.save_every == 0 or step == cfg.total_steps):
                save_photon_checkpoint(cfg.out_dir, f"step_{step:04d}", chunker, converter, param_names, backbone_params, rec, lora_dict)

    if rank == 0:
        os.makedirs(cfg.out_dir, exist_ok=True)
        with open(os.path.join(cfg.out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
    return {"best_val_kl": best_kl, "steps": cfg.total_steps, "history": history}
