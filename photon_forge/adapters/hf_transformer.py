"""Generic HuggingFace causal Transformer adapter (Llama, Qwen2/3, Mistral, Gemma, DeepSeek).

Splits any standard `model.model.layers` decoder stack into:
  - Prelude: `layers[0 : prelude_end]`      at full token rate `T`
  - Core:    `layers[prelude_end : coda_start]` at coarse chunk rate `T // C`
  - Coda:    `layers[coda_start : num_layers]`  at full token rate `T`

Supports both dense MLPs and MoE layers, automatic `rotary_emb` invocation across transformers
4.45–5.x, dual `DynamicCache` streaming, and standalone runtime LoRA attachment.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache

from photon_forge.adapters import ModelAdapter, StreamingState
from photon_forge.lora import DenseLinearRuntimeAdapter


class HFTransformerAdapter(ModelAdapter):
    """Wrap any standard HuggingFace `AutoModelForCausalLM` decoder model for PHOTON retrofitting."""

    def __init__(
        self,
        model: nn.Module,
        prelude_end: Optional[int] = None,
        coda_start: Optional[int] = None,
    ):
        self.model = model
        self.base = getattr(model, "model", model)
        self.layers: nn.ModuleList = self.base.layers
        n_layers = len(self.layers)
        if n_layers < 4:
            raise ValueError(f"Need >= 4 layers for Prelude/Core/Coda split, got {n_layers}")
        # Default heuristic: ~15-20% Prelude, ~60-70% Core, ~15-20% Coda (minimum 1 layer each).
        self._prelude_end = max(1, round(n_layers * 0.20)) if prelude_end is None else prelude_end
        self._coda_start = min(n_layers - 1, n_layers - max(1, round(n_layers * 0.20))) if coda_start is None else coda_start
        if not (0 < self._prelude_end < self._coda_start < n_layers):
            raise ValueError(
                f"Invalid split: prelude_end={self._prelude_end}, coda_start={self._coda_start}, n_layers={n_layers}"
            )
        self._rotary = getattr(self.base, "rotary_emb", None)
        self._hidden = int(model.config.hidden_size)
        self._softcap = getattr(model.config, "final_logit_softcapping", None)

    @property
    def hidden_size(self) -> int:
        return self._hidden

    @property
    def prelude_end(self) -> int:
        return self._prelude_end

    @property
    def coda_start(self) -> int:
        return self._coda_start

    @property
    def logit_softcap(self) -> Optional[float]:
        return float(self._softcap) if self._softcap is not None else None

    def lm_head_weight(self) -> torch.Tensor:
        return self.model.lm_head.weight

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.base.embed_tokens(input_ids)

    def make_streaming_state(self, chunk_size: int) -> StreamingState:
        return StreamingState(
            chunk_size=chunk_size,
            full_cache=DynamicCache(),
            core_cache=DynamicCache(),
        )

    def _build_causal_mask(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_len: int,
    ) -> torch.Tensor:
        """Build 4D additive causal mask `[B, 1, q_len, kv_len]` handling cached offsets cleanly."""
        B, q_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype
        q_pos = position_ids[0]  # [q_len]
        k_pos = torch.arange(kv_len, device=device, dtype=torch.long)
        allow = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [q_len, kv_len]
        mask = torch.zeros((q_len, kv_len), device=device, dtype=dtype)
        mask.masked_fill_(~allow, torch.finfo(dtype).min)
        return mask.unsqueeze(0).unsqueeze(0).expand(B, 1, q_len, kv_len)

    def _call_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        pos_emb: Any,
        cache: Any,
        attn_mask: torch.Tensor,
        grad_ckpt: bool,
    ) -> torch.Tensor:
        kwargs: dict[str, Any] = {
            "attention_mask": attn_mask,
            "position_ids": position_ids,
            "use_cache": cache is not None,
        }
        if cache is not None:
            import inspect
            params = inspect.signature(layer.forward).parameters
            if "cache" in params:
                kwargs["cache"] = cache
            else:
                kwargs["past_key_values"] = cache
        if pos_emb is not None:
            kwargs["position_embeddings"] = pos_emb

        if grad_ckpt:
            def _fn(h: torch.Tensor) -> torch.Tensor:
                out = layer(h, **kwargs)
                return out[0] if isinstance(out, tuple) else out
            return checkpoint(_fn, hidden_states, use_reentrant=False)

        out = layer(hidden_states, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    def _run_range(
        self,
        start: int,
        end: int,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Any,
        grad_ckpt: bool,
        freeze_upto: int = 0,
    ) -> torch.Tensor:
        pos_emb = self._rotary(hidden_states, position_ids) if self._rotary is not None else None
        q_len = hidden_states.shape[1]
        past_len = int(position_ids[0, 0].item()) if cache is not None else 0
        attn_mask = self._build_causal_mask(hidden_states, position_ids, past_len + q_len)

        h = hidden_states
        for idx in range(start, end):
            layer = self.layers[idx]
            if idx < freeze_upto and grad_ckpt:
                with torch.no_grad():
                    h = self._call_layer(layer, h, position_ids, pos_emb, cache, attn_mask, grad_ckpt=False)
                if idx == freeze_upto - 1:
                    h = h.detach().requires_grad_(True)
            else:
                h = self._call_layer(layer, h, position_ids, pos_emb, cache, attn_mask, grad_ckpt=grad_ckpt)
        return h

    def run_prelude(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
        freeze_upto: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self._run_range(0, self._prelude_end, hidden_states, position_ids, cache, grad_ckpt, freeze_upto)
        return h, None

    def run_core(
        self,
        z_h: torch.Tensor,
        z_b: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        z_out = self._run_range(self._prelude_end, self._coda_start, z_h, position_ids, cache, grad_ckpt)
        return z_out, None

    def run_coda(
        self,
        hidden_states: torch.Tensor,
        block_states: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
    ) -> torch.Tensor:
        h = self._run_range(self._coda_start, len(self.layers), hidden_states, position_ids, cache, grad_ckpt)
        return self.base.norm(h)

    def collect_backbone_params(self, include_routers: bool = True) -> tuple[list[str], list[nn.Parameter]]:
        names: list[str] = []
        params: list[nn.Parameter] = []
        for idx in range(self._prelude_end, len(self.layers)):
            layer = self.layers[idx]
            for n, p in layer.named_parameters():
                if "experts" in n or "_runtime_lora" in n:
                    continue
                if not include_routers and ("mlp.gate" in n or "router" in n):
                    continue
                if "mlp." in n and not ("mlp.gate" in n or "router" in n):
                    # Leave dense MLP weights frozen by default; adapt via runtime LoRA.
                    continue
                names.append(f"layers.{idx}.{n}")
                params.append(p)
        for n, p in self.base.norm.named_parameters():
            names.append(f"norm.{n}")
            params.append(p)
        return names, params

    def attach_dense_mlp_lora(
        self,
        rank: int = 16,
        alpha: float = 32.0,
        nonlinear: bool = False,
        start_layer: Optional[int] = None,
    ) -> nn.ModuleDict:
        """Attach quantization-safe standalone runtime LoRA to `mlp.down_proj` across Core+Coda."""
        s = self._prelude_end if start_layer is None else start_layer
        lora_dict = nn.ModuleDict()
        for idx in range(s, len(self.layers)):
            mlp = getattr(self.layers[idx], "mlp", None)
            down = getattr(mlp, "down_proj", None)
            if not isinstance(down, nn.Linear):
                continue
            mod = DenseLinearRuntimeAdapter(
                in_features=down.in_features,
                out_features=down.out_features,
                rank=rank,
                alpha=alpha,
                nonlinear=nonlinear,
                dtype=down.weight.dtype,
                device=down.weight.device,
            )
            lora_dict[str(idx)] = mod
            orig_fwd = down.forward

            def _wrapped(x: torch.Tensor, _orig=orig_fwd, _m=mod) -> torch.Tensor:
                return _orig(x) + _m(x)

            down.forward = _wrapped  # type: ignore[method-assign]
        return lora_dict
