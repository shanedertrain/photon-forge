"""Quantization-safe runtime MoE & Linear LoRA adapters, SWA soup, 2-tier scaling, and INT8 quantization.

Design motivation:
  Merging low-rank updates directly into frozen 4-bit block-quantized (NVFP4/MXFP4) MoE weights
  suffers severe requantization loss because block-16 FP4 dynamic range is dominated by base `W`.
  Keeping standalone runtime LoRA (`a2/b2` linear `w2` path + optional `ax/bx` nonlinear SiLU
  residual) preserves 100% adapter fidelity; per-row symmetric INT8 quantization on load cuts
  runtime HBM traffic 2.0x (`cos > 0.9999`) while dedicating all 8 bits to `dW` alone.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedMoERuntimeAdapter(nn.Module):
    """Per-expert standalone runtime adapter matching `t2::moe_lora_fused_i8_kernel`.

    Computes for each routed `(token, expert)` pair:
      1. Linear `w2` LoRA (`has_w2`):         `((act @ a2.T) @ b2.T) * scale`
      2. Nonlinear `x` SiLU residual (`has_x`): `(silu(x @ ax.T) @ bx.T) * scale`
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        inter_size: int,
        rank: int = 16,
        alpha: float = 32.0,
        has_w2: bool = True,
        has_x: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.inter_size = inter_size
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.has_w2 = has_w2
        self.has_x = has_x

        if has_w2:
            self.a2 = nn.Parameter(torch.empty(num_experts, rank, inter_size, device=device, dtype=dtype))
            self.b2 = nn.Parameter(torch.zeros(num_experts, hidden_size, rank, device=device, dtype=dtype))
            nn.init.kaiming_uniform_(self.a2, a=math.sqrt(5))
        else:
            self.register_parameter("a2", None)
            self.register_parameter("b2", None)

        if has_x:
            self.ax = nn.Parameter(torch.empty(num_experts, rank, hidden_size, device=device, dtype=dtype))
            self.bx = nn.Parameter(torch.zeros(num_experts, hidden_size, rank, device=device, dtype=dtype))
            nn.init.kaiming_uniform_(self.ax, a=math.sqrt(5))
        else:
            self.register_parameter("ax", None)
            self.register_parameter("bx", None)

    def apply_grouped(
        self,
        x_s: torch.Tensor,
        act: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        """Compute delta using PyTorch `torch._grouped_mm` (CUDA) or fallback loop (CPU)."""
        out = torch.zeros(x_s.shape[0], self.hidden_size, device=x_s.device, dtype=x_s.dtype)
        use_gmm = x_s.is_cuda and hasattr(torch, "_grouped_mm") and x_s.dtype == torch.bfloat16
        if use_gmm:
            if self.a2 is not None and self.b2 is not None:
                t2 = torch._grouped_mm(act, self.a2.transpose(1, 2), offs=offs)
                d2 = torch._grouped_mm(t2, self.b2.transpose(1, 2), offs=offs)
                out = out + d2 * self.scale
            if self.ax is not None and self.bx is not None:
                tx = F.silu(torch._grouped_mm(x_s, self.ax.transpose(1, 2), offs=offs))
                dx = torch._grouped_mm(tx, self.bx.transpose(1, 2), offs=offs)
                out = out + dx * self.scale
            return out

        # Reference CPU / non-bf16 path: exact same math per expert slice.
        offs_list = [0] + offs.tolist()
        for e in range(self.num_experts):
            s0, s1 = offs_list[e], offs_list[e + 1]
            if s0 == s1:
                continue
            acc = torch.zeros(s1 - s0, self.hidden_size, device=x_s.device, dtype=torch.float32)
            if self.a2 is not None and self.b2 is not None:
                t2 = F.linear(act[s0:s1].float(), self.a2[e].float())
                acc = acc + F.linear(t2, self.b2[e].float()) * self.scale
            if self.ax is not None and self.bx is not None:
                tx = F.silu(F.linear(x_s[s0:s1].float(), self.ax[e].float()))
                acc = acc + F.linear(tx, self.bx[e].float()) * self.scale
            out[s0:s1] = acc.to(x_s.dtype)
        return out


class DenseLinearRuntimeAdapter(nn.Module):
    """Standalone runtime LoRA (+ optional nonlinear SiLU residual) for dense MLP/projection layers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        nonlinear: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.nonlinear = nonlinear
        self.a = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
        self.b = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.linear(x.to(self.a.dtype), self.a)
        if self.nonlinear:
            z = F.silu(z)
        return (F.linear(z, self.b) * self.scale).to(x.dtype)

    def merged_delta(self) -> torch.Tensor:
        """Return exact `[out_features, in_features]` delta matrix (only valid when `nonlinear=False`)."""
        if self.nonlinear:
            raise ValueError("Cannot linearly merge a nonlinear SiLU adapter into a base weight matrix.")
        return (self.b.float() @ self.a.float()) * self.scale


def quantize_rowwise_i8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization (`scale = amax / 127.0`) matching `up_i8_rowwise` in Rust.

    Quantizes along the last dimension (`cols`), returning `(q_i8, scales_f32)` with
    `scales_f32.shape == weight.shape[:-1]`.
    """
    wf = weight.detach().float()
    amax = wf.abs().amax(dim=-1)
    scales = torch.where(amax > 0.0, amax / 127.0, torch.zeros_like(amax))
    inv = torch.where(amax > 0.0, 127.0 / amax.clamp_min(1e-30), torch.zeros_like(amax))
    q = torch.round(wf * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q.contiguous(), scales.to(torch.float32).contiguous()


def dequantize_rowwise_i8(q_i8: torch.Tensor, scales_f32: torch.Tensor) -> torch.Tensor:
    """Reconstruct FP32 weights from symmetric per-row INT8 + FP32 scales."""
    return q_i8.float() * scales_f32.float().unsqueeze(-1)


def soup_lora_checkpoints(
    ckpts: Sequence[Mapping[str, Any]],
    weights: Sequence[float] | None = None,
    desc: str = "swa_lora",
) -> dict[str, Any]:
    """Polyak / SWA linear average over LoRA factors from frozen-backbone checkpoints in the same basin."""
    if not ckpts:
        raise ValueError("soup_lora_checkpoints requires at least one checkpoint")
    if weights is None:
        w_list = [1.0 / len(ckpts)] * len(ckpts)
    else:
        if len(weights) != len(ckpts):
            raise ValueError("weights and ckpts must have identical length")
        w_list = [float(w) for w in weights]

    base = ckpts[-1]
    out: dict[str, Any] = {k: v for k, v in base.items() if k != "lora"}
    out_lora: dict[str, dict[str, Any]] = {}
    for lk, ld in base.get("lora", {}).items():
        d: dict[str, Any] = {}
        for fn, fv in ld.items():
            if isinstance(fv, torch.Tensor):
                acc = sum(w * c["lora"][lk][fn].float() for c, w in zip(ckpts, w_list))
                d[fn] = acc.to(fv.dtype)
            else:
                d[fn] = fv
        out_lora[lk] = d
    out["lora"] = out_lora
    out["meta"] = {**(base.get("meta") or {}), "soup": desc}
    return out


def scale_lora_tiers(
    ckpt: Mapping[str, Any],
    coda_start_layer: int,
    core_mul: float = 1.0,
    coda_mul: float = 0.55,
) -> dict[str, Any]:
    """Apply 2-tier Core vs Coda LoRA amplitude scaling (protects Coda long-context readout)."""
    out: dict[str, Any] = {k: v for k, v in ckpt.items() if k != "lora"}
    out_lora: dict[str, dict[str, Any]] = {}
    for lk, ld in ckpt.get("lora", {}).items():
        li = int(lk)
        mul = core_mul if li < coda_start_layer else coda_mul
        d = dict(ld)
        for fn in ("b2", "bx", "b"):
            if isinstance(d.get(fn), torch.Tensor):
                d[fn] = (d[fn].float() * mul).to(d[fn].dtype)
        out_lora[lk] = d
    out["lora"] = out_lora
    out["meta"] = {**(ckpt.get("meta") or {}), "tier_scale": {"core": core_mul, "coda": coda_mul}}
    return out
