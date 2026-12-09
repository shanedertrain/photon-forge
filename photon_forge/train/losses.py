"""Memory-chunked full-vocabulary KL + hidden-state alignment + completion CE distillation loss."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def _logits_with_cap(h: torch.Tensor, unembed: torch.Tensor, softcap: Optional[float]) -> torch.Tensor:
    logits = F.linear(h.to(unembed.dtype), unembed).float()
    if softcap is not None and softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def full_vocab_tap3_loss(
    unembed: torch.Tensor,
    student_h: torch.Tensor,
    teacher_h: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    w_comp: float = 2.0,
    w_hid: float = 0.20,
    w_ce: float = 0.05,
    softcap: Optional[float] = None,
    chunk_rows: int = 256,
    backward: bool = True,
    loss_scale: float = 1.0,
) -> dict[str, float]:
    """Exact full-vocab KL(teacher || student) computed in `chunk_rows` slices so 200K+ vocab fits in VRAM.

    Args:
        unembed: `[V, H]` LM head weight (frozen).
        student_h: `[1, T, H]` student final normalized hidden states (requires grad if `backward=True`).
        teacher_h: `[T, H]` pre-tapped teacher final normalized hidden states.
        input_ids: `[1, T]` token IDs.
        loss_mask: `[T]` float mask (`1.0` on assistant completion tokens, `0.0` on prompt).
        softcap: optional logit softcap (e.g. `30.0` for Inkling-2 / Gemma).
    """
    sh = student_h[0]  # [T, H]
    th = teacher_h.to(device=sh.device, dtype=sh.dtype)
    ids = input_ids[0].to(device=sh.device)
    lmask = loss_mask.to(device=sh.device, dtype=torch.float32)
    T = sh.shape[0]
    if T < 2:
        return {"kl": 0.0, "top1": 0.0, "comp_kl": 0.0, "comp_t1": 0.0, "hid_cos_d": 0.0}

    # Predict next token at positions 0..T-2
    n_pos = T - 1
    row_w = torch.where(lmask[:n_pos] > 0.5, torch.full((n_pos,), w_comp, device=sh.device), torch.ones(n_pos, device=sh.device))
    w_sum = row_w.sum().clamp_min(1.0)

    sh_det = sh[:n_pos].detach().requires_grad_(backward)
    tot_kl = 0.0
    tot_t1 = 0.0
    comp_kl = 0.0
    comp_t1 = 0.0
    comp_n = 0.0
    tot_cos_d = 0.0

    for s0 in range(0, n_pos, chunk_rows):
        s1 = min(n_pos, s0 + chunk_rows)
        sc = sh_det[s0:s1]
        tc = th[s0:s1]
        rw = row_w[s0:s1]
        cm = lmask[s0:s1]
        tgt = ids[s0 + 1 : s1 + 1]

        with torch.no_grad():
            t_logits = _logits_with_cap(tc, unembed, softcap)
            t_lprobs = F.log_softmax(t_logits, dim=-1)
            t_probs = t_lprobs.exp()
            t_top1 = t_logits.argmax(dim=-1)

        s_logits = _logits_with_cap(sc, unembed, softcap)
        s_lprobs = F.log_softmax(s_logits, dim=-1)
        kl_row = (t_probs * (t_lprobs - s_lprobs)).sum(dim=-1)
        cos_d_row = 1.0 - F.cosine_similarity(sc.float(), tc.float(), dim=-1)

        loss_c = ((kl_row + w_hid * cos_d_row) * rw).sum() / w_sum
        if w_ce > 0.0:
            ce_row = F.cross_entropy(s_logits, tgt, reduction="none")
            loss_c = loss_c + w_ce * (ce_row * rw).sum() / w_sum

        if backward:
            (loss_c * loss_scale).backward()

        with torch.no_grad():
            hit = (s_logits.argmax(dim=-1) == t_top1).float()
            tot_kl += kl_row.sum().item()
            tot_t1 += hit.sum().item()
            tot_cos_d += cos_d_row.sum().item()
            c_cnt = cm.sum().item()
            if c_cnt > 0:
                comp_kl += (kl_row * cm).sum().item()
                comp_t1 += (hit * cm).sum().item()
                comp_n += c_cnt

    if backward and sh_det.grad is not None:
        grad_full = torch.zeros_like(student_h)
        grad_full[0, :n_pos] = sh_det.grad
        student_h.backward(grad_full)

    return {
        "kl": tot_kl / n_pos,
        "top1": tot_t1 / n_pos,
        "comp_kl": comp_kl / comp_n if comp_n > 0 else 0.0,
        "comp_t1": comp_t1 / comp_n if comp_n > 0 else 0.0,
        "hid_cos_d": tot_cos_d / n_pos,
    }
