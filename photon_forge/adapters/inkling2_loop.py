"""Inkling-2-Loop (Looped-Core + AttnRes + MoE) PHOTON adapter.

Wraps HuggingFace `Inkling2LoopForConditionalGeneration`:
  - Prelude: `L0..L5` (6 visits) at full token rate `T`
  - Looped Core: `L6..L17 x 3 passes` (36 visits = 75% of compute & KV) at coarse chunk rate `T // C`
  - Coda: `L18..L23` (6 visits) at full token rate `T`, with exact zero-lag `blk[1] = pre_loop_h`
    and causally shifted `blk[2] = z_mid[g-1]`!
"""
from __future__ import annotations

import copy
import types
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache

from photon_forge.adapters import ModelAdapter, StreamingState
from photon_forge.lora import GroupedMoERuntimeAdapter


def _init_loop_cache(config: Any) -> DynamicCache:
    """Create a DynamicCache sized for all 48 looped layer visits."""
    c = DynamicCache(config=config)
    ls = config.loop_layer_index_start
    le = config.loop_layer_index_end
    if len(c.layers) == config.num_hidden_layers:
        loop_layers = c.layers[ls:le]
        c.layers += [copy.deepcopy(layer) for layer in loop_layers * (config.loop_num_passes - 1)]
    return c


class Inkling2LoopAdapter(ModelAdapter):
    """Adapter for `Inkling2LoopForConditionalGeneration` (Inkling-2-Mini)."""

    def __init__(self, model: nn.Module, valid_vocab: int = 200058):
        self.model = model
        self.lm = model.model.language_model
        self.cfg = self.lm.config
        self._valid_vocab = valid_vocab
        self._loop_start = int(self.cfg.loop_layer_index_start)
        self._loop_end = int(self.cfg.loop_layer_index_end)
        self._num_passes = int(self.cfg.loop_num_passes)
        self._hidden = int(self.cfg.hidden_size)
        self._softcap = float(getattr(self.cfg, "final_logit_softcapping", 30.0))

    @property
    def hidden_size(self) -> int:
        return self._hidden

    @property
    def prelude_end(self) -> int:
        return self._loop_start

    @property
    def coda_start(self) -> int:
        return self._loop_end

    @property
    def uses_block_states(self) -> bool:
        return True

    @property
    def logit_softcap(self) -> Optional[float]:
        return self._softcap

    @property
    def valid_vocab_size(self) -> int:
        return self._valid_vocab

    def lm_head_weight(self) -> torch.Tensor:
        return self.model.lm_head.weight[: self._valid_vocab]

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm.embed_tokens(input_ids)

    def make_streaming_state(self, chunk_size: int) -> StreamingState:
        return StreamingState(
            chunk_size=chunk_size,
            full_cache=_init_loop_cache(self.cfg),
            core_cache=_init_loop_cache(self.cfg),
        )

    def _call_plain(self, layer: nn.Module, h: torch.Tensor, bs: torch.Tensor, kw: dict[str, Any], use_ckpt: bool) -> torch.Tensor:
        if use_ckpt:
            return checkpoint(lambda _h, _b: layer(_h, _b, **kw), h, bs, use_reentrant=False)
        return layer(h, bs, **kw)

    def _call_msg(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        bs: torch.Tensor,
        prev_b: torch.Tensor,
        prev_h: torch.Tensor,
        loop_layer_idx: int,
        cache_offset: int,
        kw: dict[str, Any],
        use_ckpt: bool,
    ) -> torch.Tensor:
        if use_ckpt:
            def _fn(_h: torch.Tensor, _b: torch.Tensor, _pb: torch.Tensor, _ph: torch.Tensor) -> torch.Tensor:
                msg = self.lm.message_input(_pb, _ph, loop_layer_idx)
                return layer(_h, _b, msg, cache_offset=cache_offset, **kw)
            return checkpoint(_fn, h, bs, prev_b, prev_h, use_reentrant=False)
        msg = self.lm.message_input(prev_b, prev_h, loop_layer_idx)
        return layer(h, bs, msg, cache_offset=cache_offset, **kw)

    def run_prelude(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
        freeze_upto: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, H = hidden_states.shape
        block_states = hidden_states.new_zeros(B, T, 0, H)
        kw = {"attention_mask": None, "relative_distance": None, "conv_mask": None, "cache": cache, "position_ids": position_ids}
        h = hidden_states
        for l_idx, layer in enumerate(self.lm.layers[: self._loop_start]):
            if l_idx < freeze_upto and grad_ckpt:
                with torch.no_grad():
                    new_h = layer(h, block_states, **kw)
                    if layer.is_block_boundary:
                        block_states = torch.cat([block_states, h.unsqueeze(-2)], dim=-2)
                    h = new_h
                if l_idx == freeze_upto - 1 and freeze_upto < self._loop_start:
                    h = h.detach().requires_grad_(True)
                    block_states = block_states.detach()
            else:
                if grad_ckpt and not h.requires_grad and freeze_upto < self._loop_start:
                    h = h.requires_grad_(True)
                new_h = self._call_plain(layer, h, block_states, kw, grad_ckpt)
                if layer.is_block_boundary:
                    block_states = torch.cat([block_states, h.unsqueeze(-2)], dim=-2)
                h = new_h
        return h, block_states

    def run_core(
        self,
        z_h: torch.Tensor,
        z_b: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert z_b is not None
        kw = {"attention_mask": None, "relative_distance": None, "conv_mask": None, "cache": cache, "position_ids": position_ids}
        num_pre_blocks = z_b.shape[-2]
        num_loop_layers = self._loop_end - self._loop_start
        z_pre_h, z_pre_b = z_h, z_b

        # Pass 0
        for layer in self.lm.layers[self._loop_start : self._loop_end]:
            new_h = self._call_plain(layer, z_h, z_b, kw, grad_ckpt)
            if layer.is_block_boundary:
                z_b = torch.cat([z_b, z_h.unsqueeze(-2)], dim=-2)
            z_h = new_h

        # Passes 1..num_passes-1
        for loop_idx in range(1, self._num_passes):
            prev_b = z_b[..., num_pre_blocks + 1 :, :]
            prev_h = z_h
            z_h, z_b = z_pre_h, z_pre_b
            cache_offset = self.cfg.num_hidden_layers + (loop_idx - 1) * num_loop_layers - self._loop_start
            for loop_layer_idx, layer in enumerate(self.lm.layers[self._loop_start : self._loop_end]):
                new_h = self._call_msg(layer, z_h, z_b, prev_b, prev_h, loop_layer_idx, cache_offset, kw, grad_ckpt)
                if layer.is_block_boundary:
                    z_b = torch.cat([z_b, z_h.unsqueeze(-2)], dim=-2)
                z_h = new_h

        z_mid = z_b[..., -1, :]
        return z_h, z_mid

    def run_coda(
        self,
        hidden_states: torch.Tensor,
        block_states: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
    ) -> torch.Tensor:
        assert block_states is not None
        kw = {"attention_mask": None, "relative_distance": None, "conv_mask": None, "cache": cache, "position_ids": position_ids}
        h = hidden_states
        bs = block_states
        for layer in self.lm.layers[self._loop_end :]:
            new_h = self._call_plain(layer, h, bs, kw, grad_ckpt)
            if layer.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = new_h
        h = self.lm.final_input(bs, h)[0]
        return self.lm.norm(h).to(hidden_states.dtype)

    def collect_backbone_params(self, include_routers: bool = True) -> tuple[list[str], list[nn.Parameter]]:
        names: list[str] = []
        params: list[nn.Parameter] = []
        for name, p in self.lm.named_parameters():
            if "embed_tokens" in name or "experts" in name or "_runtime_lora" in name:
                continue
            if name.startswith("layers."):
                l_idx = int(name.split(".")[1])
                if l_idx < self._loop_start - 1:
                    continue
            if not include_routers and "mlp.gate" in name:
                continue
            names.append(name)
            params.append(p)
        return names, params

    def attach_moe_runtime_lora(
        self,
        rank: int = 16,
        alpha: float = 32.0,
        has_w2: bool = True,
        has_x: bool = True,
        tok_chunk: int = 1024,
        start_layer: Optional[int] = None,
    ) -> nn.ModuleDict:
        """Attach per-expert standalone runtime LoRA across Core + Coda MoE layers."""
        s = self._loop_start if start_layer is None else start_layer
        lora_dict = nn.ModuleDict()
        for l_idx in range(s, len(self.lm.layers)):
            exp = self.lm.layers[l_idx].mlp.experts
            mod = GroupedMoERuntimeAdapter(
                num_experts=exp.num_experts,
                hidden_size=exp.gate_up_proj.shape[2],
                inter_size=exp.down_proj.shape[2],
                rank=rank,
                alpha=alpha,
                has_w2=has_w2,
                has_x=has_x,
                device=exp.gate_up_proj.device,
            )
            exp._runtime_lora = mod
            lora_dict[str(l_idx)] = mod

        def _run_chunk(experts: nn.Module, hs: torch.Tensor, tk_idx: torch.Tensor, tk_w: torch.Tensor) -> torch.Tensor:
            T, H = hs.shape
            K = tk_idx.shape[1]
            E = experts.num_experts
            if T == 0:
                return hs.new_empty(0, H)
            flat_e = tk_idx.reshape(-1)
            flat_w = tk_w.reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e[order]
            tok_idx = order // K
            counts = torch.bincount(sorted_e, minlength=E).to(torch.int32)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            x_s = hs[tok_idx]
            h13 = torch._grouped_mm(x_s, experts.gate_up_proj.transpose(1, 2), offs=offs)
            act = experts._apply_gate(h13)
            o_s = torch._grouped_mm(act, experts.down_proj.transpose(1, 2), offs=offs)
            lora = getattr(experts, "_runtime_lora", None)
            if lora is not None:
                o_s = o_s + lora.apply_grouped(x_s, act, offs)
            o_s = o_s.float() * flat_w[order].unsqueeze(-1)
            out = torch.zeros(T, H, device=hs.device, dtype=torch.float32)
            out.index_add_(0, tok_idx, o_s)
            return out.to(hs.dtype)

        def _grouped_fwd(self_exp: nn.Module, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            T = hidden_states.shape[0]
            if T <= tok_chunk or not torch.is_grad_enabled():
                return _run_chunk(self_exp, hidden_states, top_k_index, top_k_weights)
            outs = []
            for s0 in range(0, T, tok_chunk):
                s1 = min(T, s0 + tok_chunk)
                idx_c = top_k_index[s0:s1]
                outs.append(
                    checkpoint(
                        lambda h_, w_, _i=idx_c: _run_chunk(self_exp, h_, _i, w_),
                        hidden_states[s0:s1],
                        top_k_weights[s0:s1],
                        use_reentrant=False,
                    )
                )
            return torch.cat(outs, dim=0)

        for layer in self.lm.layers:
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
                layer.mlp.experts.forward = types.MethodType(_grouped_fwd, layer.mlp.experts)
        return lora_dict
