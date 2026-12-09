"""Tests for runtime MoE/dense LoRA, per-row INT8 quantization, SWA soup, 2-tier scaling, and BF16 merge."""
import torch
import torch.nn.functional as F

from photon_forge.export.merge_bf16 import merge_linear_lora_delta
from photon_forge.lora import (
    DenseLinearRuntimeAdapter,
    GroupedMoERuntimeAdapter,
    dequantize_rowwise_i8,
    quantize_rowwise_i8,
    scale_lora_tiers,
    soup_lora_checkpoints,
)


def test_rowwise_i8_quantization_fidelity() -> None:
    torch.manual_seed(123)
    w = torch.randn(16, 8, 256) * 0.05
    w[0, 0].zero_()  # Verify zero-row edge case stays clean & finite
    q, sc = quantize_rowwise_i8(w)
    assert q.dtype == torch.int8
    assert sc.dtype == torch.float32
    assert sc.shape == (16, 8)
    assert sc[0, 0].item() == 0.0
    recon = dequantize_rowwise_i8(q, sc)
    cos = F.cosine_similarity(w.reshape(-1), recon.reshape(-1), dim=0).item()
    assert cos > 0.9999


def test_grouped_moe_adapter_matches_linear_merge() -> None:
    torch.manual_seed(99)
    E, H, I, R = 4, 32, 24, 8
    base_w2 = torch.randn(E, H, I) * 0.1
    mod = GroupedMoERuntimeAdapter(E, H, I, rank=R, alpha=16.0, has_w2=True, has_x=False, dtype=torch.float32)
    with torch.no_grad():
        mod.b2.normal_(0, 0.05)

    counts = torch.tensor([3, 0, 5, 2], dtype=torch.int32)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    act = torch.randn(int(counts.sum()), I)
    x_s = torch.randn(int(counts.sum()), H)

    # Runtime delta vs offline merged weight
    delta = mod.apply_grouped(x_s, act, offs)
    merged_w2 = merge_linear_lora_delta(base_w2, mod.a2, mod.b2, mod.scale)

    offs_l = [0] + offs.tolist()
    for e in range(E):
        s0, s1 = offs_l[e], offs_l[e + 1]
        if s0 == s1:
            continue
        ref = F.linear(act[s0:s1], merged_w2[e])
        got = F.linear(act[s0:s1], base_w2[e]) + delta[s0:s1]
        assert torch.allclose(got, ref, atol=1e-5)


def test_dense_adapter_merge_and_nonlinear_guard() -> None:
    torch.manual_seed(5)
    lin = DenseLinearRuntimeAdapter(48, 32, rank=6, alpha=12.0, nonlinear=False, dtype=torch.float32)
    with torch.no_grad():
        lin.b.normal_(0, 0.05)
    x = torch.randn(4, 48)
    y_rt = lin(x)
    y_mg = F.linear(x, lin.merged_delta())
    assert torch.allclose(y_rt, y_mg, atol=1e-5)

    nl = DenseLinearRuntimeAdapter(48, 32, rank=6, nonlinear=True, dtype=torch.float32)
    try:
        nl.merged_delta()
        raise AssertionError("Expected ValueError for nonlinear merge")
    except ValueError:
        pass


def test_soup_and_two_tier_scaling() -> None:
    ck1 = {"chunk_size": 4, "mid_dim": 32, "lora": {"6": {"rank": 4, "scale": 2.0, "b2": torch.ones(2, 8, 4)}, "18": {"rank": 4, "scale": 2.0, "b2": torch.ones(2, 8, 4)}}}
    ck2 = {"chunk_size": 4, "mid_dim": 32, "lora": {"6": {"rank": 4, "scale": 2.0, "b2": torch.full((2, 8, 4), 3.0)}, "18": {"rank": 4, "scale": 2.0, "b2": torch.full((2, 8, 4), 3.0)}}}
    avg = soup_lora_checkpoints([ck1, ck2])
    assert torch.allclose(avg["lora"]["6"]["b2"], torch.full((2, 8, 4), 2.0))

    tiered = scale_lora_tiers(avg, coda_start_layer=18, core_mul=0.9, coda_mul=0.5)
    assert torch.allclose(tiered["lora"]["6"]["b2"], torch.full((2, 8, 4), 1.8))
    assert torch.allclose(tiered["lora"]["18"]["b2"], torch.full((2, 8, 4), 1.0))
