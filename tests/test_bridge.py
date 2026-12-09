"""Tests for ContextChunker and ContextConverter strict causality and initialization invariants."""
import pytest
import torch

from photon_forge.bridge import ContextChunker, ContextConverter


@pytest.mark.parametrize("chunk_size", [2, 4])
@pytest.mark.parametrize("has_mid", [False, True])
def test_bridge_strict_autograd_causality(chunk_size: int, has_mid: bool) -> None:
    torch.manual_seed(42)
    B, T, H = 1, 37, 64
    chunker = ContextChunker(H, chunk_size, mid_dim=H, score_hid=32)
    converter = ContextConverter(H, chunk_size, mid_dim=H, has_mid_block=has_mid)
    # Perturb zero-init output weights so non-trivial signal flows through every branch
    with torch.no_grad():
        chunker.w_down.weight.normal_(0, 0.05)
        chunker.score_fc2.weight.normal_(0, 0.1)
        converter.mlp_down.weight.normal_(0, 0.05)
        converter.fuse_gate.weight.normal_(0, 0.05)

    pre_h = torch.randn(B, T, H, requires_grad=True)
    pre_b = torch.randn(B, T, 1, H) if has_mid else None
    n_prev = (T - 1) // chunk_size
    zh, zb = chunker(pre_h[:, : n_prev * chunk_size], None if pre_b is None else pre_b[:, : n_prev * chunk_size])
    z_table = torch.cat([converter.bos_h, zh], dim=1)
    z_mid_table = torch.cat([converter.bos_mid, zh], dim=1) if has_mid else None

    pos = torch.arange(T)
    z_prev = z_table[:, pos // chunk_size]
    z_mid = None if z_mid_table is None else z_mid_table[:, pos // chunk_size]
    coda_h, coda_b = converter.forward_from_prev(pre_h, pre_b, z_prev, z_mid, pos % chunk_size)

    cut = 20
    loss = coda_h[:, :cut].sum() + (0.0 if coda_b is None else coda_b[:, :cut].sum())
    loss.backward()
    assert pre_h.grad is not None
    assert pre_h.grad[:, cut:].abs().max().item() == 0.0
    assert pre_h.grad[:, :cut].abs().max().item() > 0.0


def test_chunker_step0_is_exact_uniform_mean() -> None:
    torch.manual_seed(7)
    chunker = ContextChunker(32, chunk_size=4, mid_dim=32, score_hid=16)
    x = torch.randn(2, 12, 32)
    z, zb = chunker(x, None)
    assert zb is None
    expected = x.view(2, 3, 4, 32).mean(dim=2)
    assert torch.allclose(z, expected, atol=1e-5)
