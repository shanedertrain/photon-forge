"""End-to-end tests proving HFTransformerAdapter works cleanly on standard Llama/Qwen decoders."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from photon_forge.adapters import run_photon_train_forward, verify_adapter_exactness
from photon_forge.adapters.hf_transformer import HFTransformerAdapter
from photon_forge.bridge import ContextChunker, ContextConverter
from photon_forge.export.merge_bf16 import merge_checkpoint_to_hf_bf16
from photon_forge.train.losses import full_vocab_tap3_loss


def _tiny_llama() -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
    )
    torch.manual_seed(101)
    return LlamaForCausalLM(cfg).eval()


@pytest.mark.parametrize("chunk_size", [2, 4])
def test_hf_llama_exactness_causality_and_streaming(chunk_size: int) -> None:
    model = _tiny_llama()
    adapter = HFTransformerAdapter(model, prelude_end=1, coda_start=5)
    chunker = ContextChunker(64, chunk_size, mid_dim=64, score_hid=32)
    converter = ContextConverter(64, chunk_size, mid_dim=64, has_mid_block=False)
    with torch.no_grad():
        chunker.w_down.weight.normal_(0, 0.02)
        chunker.score_fc2.weight.normal_(0, 0.05)
        converter.mlp_down.weight.normal_(0, 0.02)
        converter.fuse_gate.weight.normal_(0, 0.02)

    metrics = verify_adapter_exactness(adapter, chunker, converter, seq_len=37, vocab_hi=250, cos_threshold=0.999)
    assert metrics["fwd_leak_max_abs"] < 1e-5
    assert metrics["grad_future_max_abs"] == 0.0
    assert metrics["chunked_min_cos"] > 0.9999
    assert metrics["stream1_min_cos"] > 0.9999


def test_hf_llama_freeze_backbone_and_distill_step(tmp_path) -> None:
    model = _tiny_llama()
    adapter = HFTransformerAdapter(model, prelude_end=1, coda_start=5)
    chunker = ContextChunker(64, chunk_size=2, mid_dim=64, score_hid=32)
    converter = ContextConverter(64, chunk_size=2, mid_dim=64, has_mid_block=False)

    model.requires_grad_(False)
    chunker.requires_grad_(False)
    converter.requires_grad_(False)
    lora_dict = adapter.attach_dense_mlp_lora(rank=4, alpha=8.0, nonlinear=False)
    for p in lora_dict.parameters():
        p.requires_grad_(True)
    with torch.no_grad():
        for mod in lora_dict.values():
            mod.b.normal_(0, 0.02)

    ids = torch.randint(1, 250, (1, 24))
    teacher_h = torch.randn(24, 64)
    lmask = torch.cat([torch.zeros(12), torch.ones(12)])

    h = run_photon_train_forward(adapter, chunker, converter, ids, grad_ckpt=True, freeze_prelude_upto=1)
    m = full_vocab_tap3_loss(adapter.lm_head_weight().detach(), h, teacher_h, ids, lmask, chunk_rows=8, backward=True)
    assert m["kl"] > 0.0

    # Verify ZERO backbone/bridge gradients and non-zero LoRA gradients across all adapted layers
    lora_ids = {id(p) for p in lora_dict.parameters()}
    bb_grads = sum(
        1
        for p in list(chunker.parameters()) + list(converter.parameters()) + list(model.parameters())
        if p.grad is not None and id(p) not in lora_ids
    )
    assert bb_grads == 0
    for k, mod in lora_dict.items():
        assert mod.b.grad is not None and mod.b.grad.abs().sum().item() > 0.0, f"Missing grad on layer {k}"

    # Verify offline BF16 merge produces clean HF checkpoint + verified slim overlay
    ckpt = {
        "chunk_size": 2,
        "mid_dim": 64,
        "chunker": chunker.state_dict(),
        "converter": converter.state_dict(),
        "backbone": {},
        "lora": {k: {"rank": mod.rank, "alpha": mod.alpha, "scale": mod.scale, "a": mod.a.detach(), "b": mod.b.detach()} for k, mod in lora_dict.items()},
        "meta": {"test": True},
    }
    base_dir = tmp_path / "base"
    model.save_pretrained(str(base_dir))
    rep = merge_checkpoint_to_hf_bf16(
        _tiny_llama(),
        ckpt,
        base_model_dir=base_dir,
        out_hf_dir=tmp_path / "merged",
        companion_overlay_dir=tmp_path / "slim_overlay",
    )
    assert rep["merged_linear_lora_layers"] == 5
    assert (tmp_path / "merged/config.json").exists()
    assert (tmp_path / "slim_overlay/photon_config.json").exists()
