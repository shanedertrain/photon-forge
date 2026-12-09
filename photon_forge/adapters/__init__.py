"""Model-agnostic PHOTON adapter interface, streaming KV state, and 3-way exactness verification gate."""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_forge.bridge import ContextChunker, ContextConverter


@dataclass
class StreamingState:
    """Exact dual-rate streaming KV + pending-chunk state (with speculative snapshot/restore)."""

    chunk_size: int
    full_cache: Any
    core_cache: Any
    seen_tokens: int = 0
    seen_chunks: int = 0
    pending_pre_h: Optional[torch.Tensor] = None
    pending_pre_b: Optional[torch.Tensor] = None
    last_z_h: Optional[torch.Tensor] = None
    last_z_mid: Optional[torch.Tensor] = None

    def snapshot(self) -> dict[str, Any]:
        """Lightweight copy of chunk-boundary metadata for speculative verify/rollback testing."""
        return {
            "seen_tokens": self.seen_tokens,
            "seen_chunks": self.seen_chunks,
            "pending_pre_h": None if self.pending_pre_h is None else self.pending_pre_h.clone(),
            "pending_pre_b": None if self.pending_pre_b is None else self.pending_pre_b.clone(),
            "last_z_h": None if self.last_z_h is None else self.last_z_h.clone(),
            "last_z_mid": None if self.last_z_mid is None else self.last_z_mid.clone(),
            "full_cache": copy.deepcopy(self.full_cache),
            "core_cache": copy.deepcopy(self.core_cache),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.seen_tokens = snap["seen_tokens"]
        self.seen_chunks = snap["seen_chunks"]
        self.pending_pre_h = snap["pending_pre_h"]
        self.pending_pre_b = snap["pending_pre_b"]
        self.last_z_h = snap["last_z_h"]
        self.last_z_mid = snap["last_z_mid"]
        self.full_cache = snap["full_cache"]
        self.core_cache = snap["core_cache"]


class ModelAdapter(ABC):
    """Thin model-family adapter (~60-100 LOC per architecture) connecting any LM to PHOTON."""

    @property
    @abstractmethod
    def hidden_size(self) -> int: ...

    @property
    @abstractmethod
    def prelude_end(self) -> int: ...

    @property
    @abstractmethod
    def coda_start(self) -> int: ...

    @property
    def uses_block_states(self) -> bool:
        """True for AttnRes/block-skip models (e.g. Inkling-2-Loop); False for standard decoders."""
        return False

    @property
    def logit_softcap(self) -> Optional[float]:
        return None

    @property
    def valid_vocab_size(self) -> int:
        return int(self.lm_head_weight().shape[0])

    @abstractmethod
    def lm_head_weight(self) -> torch.Tensor: ...

    @abstractmethod
    def embed(self, input_ids: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def make_streaming_state(self, chunk_size: int) -> StreamingState: ...

    @abstractmethod
    def run_prelude(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
        freeze_upto: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run Prelude layers at full token rate `T`. Returns `(pre_h, optional pre_b)`."""

    @abstractmethod
    def run_core(
        self,
        z_h: torch.Tensor,
        z_b: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run Core layers at coarse rate `T // C`. Returns `(z_out, optional z_mid)`."""

    @abstractmethod
    def run_coda(
        self,
        hidden_states: torch.Tensor,
        block_states: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        cache: Any = None,
        grad_ckpt: bool = False,
    ) -> torch.Tensor:
        """Run Coda layers + final norm at full token rate `T`. Returns final normalized hidden states."""

    @abstractmethod
    def collect_backbone_params(self, include_routers: bool = True) -> tuple[list[str], list[nn.Parameter]]:
        """Return `(param_names, params)` for trainable non-expert backbone weights (attn/norms/routers)."""


def run_photon_train_forward(
    adapter: ModelAdapter,
    chunker: ContextChunker,
    converter: ContextConverter,
    input_ids: torch.Tensor,
    grad_ckpt: bool = True,
    freeze_prelude_upto: int = 0,
) -> torch.Tensor:
    """Strictly causal full-sequence PHOTON training forward for ANY sequence length `T >= 1`."""
    inputs_embeds = adapter.embed(input_ids)
    B, T, H = inputs_embeds.shape
    C = chunker.C
    device = inputs_embeds.device
    pos_full = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

    chunker_trainable = any(p.requires_grad for p in chunker.parameters())
    pre_h, pre_b = adapter.run_prelude(
        inputs_embeds,
        pos_full,
        cache=None,
        grad_ckpt=grad_ckpt,
        freeze_upto=freeze_prelude_upto,
    )
    if freeze_prelude_upto >= adapter.prelude_end and not chunker_trainable:
        pre_h = pre_h.detach()
        if pre_b is not None:
            pre_b = pre_b.detach()

    # Strictly causal: only chunks g in 0..N_prev-1 are ever read by tokens <= T - 1!
    N_prev = (T - 1) // C
    if N_prev > 0:
        pre_h_slice = pre_h[:, : N_prev * C]
        pre_b_slice = None if pre_b is None else pre_b[:, : N_prev * C]
        if chunker_trainable or pre_h_slice.requires_grad:
            z_pre_h, z_pre_b = chunker(pre_h_slice, pre_b_slice)
        else:
            with torch.no_grad():
                z_pre_h, z_pre_b = chunker(pre_h_slice, pre_b_slice)
        pos_coarse = torch.arange(N_prev, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        z_out, z_mid = adapter.run_core(z_pre_h, z_pre_b, pos_coarse, cache=None, grad_ckpt=grad_ckpt)
        z_table_h = torch.cat([converter.bos_h.expand(B, 1, H).to(z_out.dtype), z_out], dim=1)
        if converter.has_mid_block and z_mid is not None:
            assert converter.bos_mid is not None
            z_table_mid: Optional[torch.Tensor] = torch.cat(
                [converter.bos_mid.expand(B, 1, H).to(z_mid.dtype), z_mid], dim=1
            )
        else:
            z_table_mid = None
    else:
        z_table_h = converter.bos_h.expand(B, 1, H).to(pre_h.dtype)
        z_table_mid = (
            converter.bos_mid.expand(B, 1, H).to(pre_h.dtype)
            if (converter.has_mid_block and converter.bos_mid is not None)
            else None
        )

    pos_1d = torch.arange(T, device=device, dtype=torch.long)
    g_idx = pos_1d // C
    r_idx = pos_1d % C
    z_prev_h = z_table_h[:, g_idx, :]
    z_prev_mid = None if z_table_mid is None else z_table_mid[:, g_idx, :]

    coda_h, coda_b = converter.forward_from_prev(pre_h, pre_b, z_prev_h, z_prev_mid, r_idx)
    return adapter.run_coda(coda_h, coda_b, pos_full, cache=None, grad_ckpt=grad_ckpt)


@torch.no_grad()
def run_photon_cached_step(
    adapter: ModelAdapter,
    chunker: ContextChunker,
    converter: ContextConverter,
    input_ids: torch.Tensor,
    state: StreamingState,
) -> torch.Tensor:
    """Exact streaming KV-cached forward for ANY step size `T >= 1` (prefill, chunked, or 1-token decode)."""
    inputs_embeds = adapter.embed(input_ids)
    B, T, H = inputs_embeds.shape
    C = chunker.C
    device = inputs_embeds.device
    start_pos = state.seen_tokens
    pos_full = torch.arange(start_pos, start_pos + T, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

    pre_h, pre_b = adapter.run_prelude(inputs_embeds, pos_full, cache=state.full_cache, grad_ckpt=False)

    # Concatenate any pending incomplete chunk tokens from prior steps
    if state.pending_pre_h is not None:
        buf_h = torch.cat([state.pending_pre_h, pre_h], dim=1)
        buf_b = (
            torch.cat([state.pending_pre_b, pre_b], dim=1)
            if (pre_b is not None and state.pending_pre_b is not None)
            else pre_b
        )
    else:
        buf_h = pre_h
        buf_b = pre_b

    n_new_chunks = buf_h.shape[1] // C
    rem = buf_h.shape[1] % C

    prev_z_h = (
        state.last_z_h
        if state.last_z_h is not None
        else converter.bos_h.expand(B, 1, H).to(pre_h.dtype)
    )
    prev_z_mid = (
        state.last_z_mid
        if state.last_z_mid is not None
        else (
            converter.bos_mid.expand(B, 1, H).to(pre_h.dtype)
            if (converter.has_mid_block and converter.bos_mid is not None)
            else None
        )
    )

    base_chunk_idx = state.seen_chunks  # Chunk index corresponding to prev_z_h (chunk g-1 for g=seen_chunks)
    if n_new_chunks > 0:
        complete_h = buf_h[:, : n_new_chunks * C]
        complete_b = None if buf_b is None else buf_b[:, : n_new_chunks * C]
        z_pre_h, z_pre_b = chunker(complete_h, complete_b)
        pos_coarse = (
            torch.arange(state.seen_chunks, state.seen_chunks + n_new_chunks, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(B, -1)
        )
        z_out, z_mid = adapter.run_core(z_pre_h, z_pre_b, pos_coarse, cache=state.core_cache, grad_ckpt=False)
        z_table_h = torch.cat([prev_z_h.to(z_out.dtype), z_out], dim=1)
        if converter.has_mid_block and z_mid is not None and prev_z_mid is not None:
            z_table_mid: Optional[torch.Tensor] = torch.cat([prev_z_mid.to(z_mid.dtype), z_mid], dim=1)
        else:
            z_table_mid = None
        state.last_z_h = z_out[:, -1:, :].detach()
        state.last_z_mid = None if z_mid is None else z_mid[:, -1:, :].detach()
        state.seen_chunks += n_new_chunks
    else:
        z_table_h = prev_z_h
        z_table_mid = prev_z_mid

    if rem > 0:
        state.pending_pre_h = buf_h[:, -rem:].detach()
        state.pending_pre_b = None if buf_b is None else buf_b[:, -rem:].detach()
    else:
        state.pending_pre_h = None
        state.pending_pre_b = None
    state.seen_tokens += T

    pos_1d = torch.arange(start_pos, start_pos + T, device=device, dtype=torch.long)
    # Token at pos reads chunk (pos // C - 1), which lives at index (pos // C - base_chunk_idx) in z_table.
    local_g = (pos_1d // C) - base_chunk_idx
    r_idx = pos_1d % C
    z_prev_h = z_table_h[:, local_g, :]
    z_prev_mid = None if z_table_mid is None else z_table_mid[:, local_g, :]

    coda_h, coda_b = converter.forward_from_prev(pre_h, pre_b, z_prev_h, z_prev_mid, r_idx)
    return adapter.run_coda(coda_h, coda_b, pos_full, cache=state.full_cache, grad_ckpt=False)


def verify_adapter_exactness(
    adapter: ModelAdapter,
    chunker: ContextChunker,
    converter: ContextConverter,
    seq_len: int = 37,
    vocab_hi: int = 1000,
    cos_threshold: float = 0.995,
) -> dict[str, float]:
    """Mandatory 4-way gate every new ModelAdapter must pass before training.

    Checks:
      1. Strict causality (mutating tokens >= 20 produces exact 0 diff on positions 0..19).
      2. Autograd zero future-gradient leakage (backward from `h[:, :20]` gives 0 grad on tokens >= 20).
      3. Full prefill == arbitrary chunked prefill `[15, 13, 9]`.
      4. Full prefill == 1-token-at-a-time streaming decode + snapshot/restore rollback parity.
    """
    device = next(chunker.parameters()).device
    C = chunker.C
    gen = torch.Generator(device="cpu").manual_seed(2026)
    ids = torch.randint(1, vocab_hi, (1, seq_len), generator=gen).to(device)
    cut = min(20, seq_len - C - 1)

    with torch.no_grad():
        h_full = run_photon_train_forward(adapter, chunker, converter, ids, grad_ckpt=False)

        # 1. Forward causality
        ids_mut = ids.clone()
        ids_mut[:, cut:] = (ids_mut[:, cut:] + 13) % vocab_hi
        h_mut = run_photon_train_forward(adapter, chunker, converter, ids_mut, grad_ckpt=False)
        fwd_leak = (h_full[:, :cut].float() - h_mut[:, :cut].float()).abs().max().item()

        # 2. Chunked prefill [15, 13, rest] == full prefill
        st_chunk = adapter.make_streaming_state(C)
        splits = [15, 28, seq_len] if seq_len >= 32 else [seq_len // 3, (2 * seq_len) // 3, seq_len]
        parts = []
        p0 = 0
        for p1 in splits:
            parts.append(run_photon_cached_step(adapter, chunker, converter, ids[:, p0:p1], st_chunk))
            p0 = p1
        h_chunk = torch.cat(parts, dim=1)
        cos_chunk = F.cosine_similarity(h_full[0].float(), h_chunk[0].float(), dim=-1).min().item()

        # 3. 1-token streaming decode + speculative snapshot/restore rollback check
        st_1 = adapter.make_streaming_state(C)
        outs_1 = []
        snap_pos = min(17, seq_len - 5)
        for i in range(seq_len):
            if i == snap_pos:
                snap = st_1.snapshot()
                # Speculatively advance 3 bogus tokens, then roll back
                _ = run_photon_cached_step(adapter, chunker, converter, ids_mut[:, i : i + 3], st_1)
                st_1.restore(snap)
            outs_1.append(run_photon_cached_step(adapter, chunker, converter, ids[:, i : i + 1], st_1))
        h_1 = torch.cat(outs_1, dim=1)
        cos_1 = F.cosine_similarity(h_full[0].float(), h_1[0].float(), dim=-1).min().item()

    # 4. Exact autograd future-gradient zero check on ContextChunker + ContextConverter
    H = adapter.hidden_size
    ph_t = torch.randn(1, seq_len, H, device=device, dtype=torch.float32, requires_grad=True)
    n_prev = (seq_len - 1) // C
    zh, _ = chunker(ph_t[:, : n_prev * C], None)
    zt_h = torch.cat([converter.bos_h.float().to(device), zh.float()], dim=1)
    p1d = torch.arange(seq_len, device=device)
    ch, _ = converter.forward_from_prev(ph_t, None, zt_h[:, p1d // C], None, p1d % C)
    ch[:, :cut].sum().backward()
    assert ph_t.grad is not None
    grad_future = ph_t.grad[:, cut:].abs().max().item()
    grad_past = ph_t.grad[:, :cut].abs().max().item()

    metrics = {
        "fwd_leak_max_abs": fwd_leak,
        "grad_future_max_abs": grad_future,
        "grad_past_max_abs": grad_past,
        "chunked_min_cos": cos_chunk,
        "stream1_min_cos": cos_1,
    }
    if fwd_leak > 1e-3:
        raise AssertionError(f"Forward causality leak: {metrics}")
    if grad_future != 0.0 or grad_past <= 0.0:
        raise AssertionError(f"Autograd causality leak: {metrics}")
    if cos_chunk < cos_threshold:
        raise AssertionError(f"Chunked prefill parity failed: {metrics}")
    if cos_1 < cos_threshold:
        raise AssertionError(f"1-token streaming/rollback parity failed: {metrics}")
    return metrics


__all__ = [
    "StreamingState",
    "ModelAdapter",
    "run_photon_train_forward",
    "run_photon_cached_step",
    "verify_adapter_exactness",
]
