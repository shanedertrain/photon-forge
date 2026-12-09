# PHOTON Overlay Artifact Specification (`photon_v1` / `track2_looped_core_photon`)

An engine-independent overlay directory contains two files:
1. `photon_config.json` (or `track2_config.json` for `track2_looped_core_photon` compatibility)
2. `photon_overlay.safetensors` (or `track2_overlay.safetensors`)

Base model weights (BF16, FP8, NVFP4, or FITQ) are **never modified** when serving an overlay.

## 1. JSON Metadata (`photon_config.json`)

```json
{
  "arch": "photon_v1",
  "chunk_size": 2,
  "mid_dim": 2304,
  "prelude_end": 6,
  "coda_start": 18,
  "rms_eps": 0.0001,
  "overlay_file": "photon_overlay.safetensors",
  "overlay_sha256": "<hex>",
  "num_tensors": 618,
  "num_backbone_tensors": 524,
  "has_mid_block": true,
  "lora_quant": "int8_rowwise",
  "moe_lora_rank": 16,
  "moe_lora_scale": 2.0,
  "moe_lora_layers": [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
  "moe_lora_has_w2": true,
  "moe_lora_has_x": true
}
```

## 2. Tensor Layout (`<pfx>` = `photon` or `track2`)

### ContextChunker (`L_prelude -> L_core`)
- `<pfx>.chunker.pos_emb`: `[C, H]` f32
- `<pfx>.chunker.score_fc1.weight`: `[score_hid, H]` bf16
- `<pfx>.chunker.score_fc1.bias`: `[score_hid]` f32
- `<pfx>.chunker.score_fc2.weight`: `[score_hid]` f32
- `<pfx>.chunker.score_fc2.bias`: `[1]` f32
- `<pfx>.chunker.score_pos`: `[C]` f32
- `<pfx>.chunker.norm.weight`: `[H]` f32
- `<pfx>.chunker.w_gate_up`: `[2 * mid_dim, H]` bf16 (`cat([w_gate, w_up], dim=0)`)
- `<pfx>.chunker.w_down`: `[H, mid_dim]` bf16

### ContextConverter (`L_core -> L_coda`, strictly causal with zero-lag Prelude skip)
- `<pfx>.converter.bos_h`: `[H]` bf16
- `<pfx>.converter.z_norm.weight`: `[H]` f32
- `<pfx>.converter.p_norm.weight`: `[H]` f32
- `<pfx>.converter.z_to_slots`: `[C * H, H]` bf16
- `<pfx>.converter.off_emb`: `[C, H]` f32
- Optional mid-core block tensors (`has_mid_block = true`): `bos_mid`, `mid_norm.weight`, `mid_to_slots`, `mid_off_emb`
- `<pfx>.converter.w_fuse_gu`: `[H + 2 * mid_dim, 2 * H]` bf16 (`cat([fuse_gate, mlp_gate, mlp_up], dim=0)`)
- `<pfx>.converter.fuse_gate_bias`: `[H]` f32
- `<pfx>.converter.mlp_down`: `[H, mid_dim]` bf16

### Adapted Backbone Tensors
Any tensor whose key does NOT start with `<pfx>.` overrides the matching weight in the base model's language backbone on load (e.g. `layers.6.self_attn.q_proj.weight`, norms, routers).

### Standalone Runtime LoRA (`bf16` or `int8_rowwise`)
Transposed `B` matrices are stored row-major along output dimension `H` for coalesced GPU loads:
- MoE linear `w2` path: `<pfx>.moe_lora.<L>.a2` (`[E, r, I]`), `<pfx>.moe_lora.<L>.b2_t` (`[E, r, H]`)
- MoE nonlinear `SiLU` path: `<pfx>.moe_lora.<L>.ax` (`[E, r, H]`), `<pfx>.moe_lora.<L>.bx_t` (`[E, r, H]`)
- Dense linear path: `<pfx>.dense_lora.<L>.a` (`[r, I]`), `<pfx>.dense_lora.<L>.b_t` (`[r, H]`)

When `lora_quant == "int8_rowwise"`, each tensor `K` is emitted as `K.q` (`int8`, symmetric per-row `round(w / scale)`) and `K.scale` (`float32`, `amax / 127.0` along the last dimension).

## 3. Causality & Streaming Contract for Inference Engines
1. Maintain `seen_tokens`, `seen_chunks`, a per-session Prelude ring buffer holding `0..C-1` pending hidden states (`pending_pre_h`), and `last_z_h` (initialized to `bos_h`).
2. Whenever `pending_len + step_tokens >= C`, form `n_new = (pending_len + step_tokens) // C` complete chunks, run `ContextChunker` + `Core` layers against the separate `T / C`-paged `core_cache`, update `last_z_h`, and retain the remaining `(pending_len + step_tokens) % C` Prelude states.
3. For every token at absolute position `pos`, `ContextConverter` reads the coarse output of chunk `(pos // C) - 1` (`bos_h` when `pos < C`) at slot offset `r = pos % C`, fused with zero-lag `pre_h[pos]`.
4. For speculative decoding, checkpoint `(seen_tokens, seen_chunks, pending_pre_h, last_z_h)` alongside KV lengths and rewind on draft rejection for 100% lossless verification.
