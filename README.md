# photon-forge

Model-agnostic PyTorch toolkit for retrofitting **strictly causal hierarchical PHOTON** (coarse-rate Core compression + zero-lag Prelude skip + quantization-safe runtime LoRA) onto pretrained Transformer and Mixture-of-Experts language models.

## Why?

Running the middle 60–75% of a deep or looped Transformer at coarse chunk resolution `T / C` (`C = 2` or `C = 4`) cuts both compute and **lossless BF16 KV cache** by `1.5×–2.0×` without quantizing KV or pretraining from scratch:

```
Tokens (rate T)
  └─► Prelude (first ~15–20% layers, rate T) ───────────┐  zero-lag Prelude skip
        │                                                │  (preserves exact needle/syntax copy)
        ▼                                                ▼
   ContextChunker (C -> 1, causal)              ContextConverter (1 -> C, causal)
        │                                                ▲
        ▼                                                │
   Core (middle ~60–75% layers, rate T / C) ─────────────┘  shifted by 1 chunk (bos for t < C)
        │  (separate T/C paged KV cache!)
        └─► Coda (last ~15–20% layers, rate T) ─► LM Head
```

## Key Components

- **Model Adapters (`photon_forge/adapters/`):**
  - `HFTransformerAdapter`: wraps standard HuggingFace decoders (`Llama`, `Qwen2/3`, `Mistral`, `Gemma`, `DeepSeek`) out of the box.
  - `Inkling2LoopAdapter`: wraps looped-core AttnRes MoE architectures (`Inkling-2-Mini`).
  - `verify_adapter_exactness()`: mandatory 4-way gate verifying (1) exact forward causality, (2) zero autograd future gradients, (3) full == chunked prefill, and (4) full == 1-token streaming decode + speculative rollback.
- **Quantization-Safe Runtime LoRA (`photon_forge/lora.py`):**
  - Standalone `GroupedMoERuntimeAdapter` (`a2/b2` + nonlinear `SiLU` `ax/bx`) and `DenseLinearRuntimeAdapter` avoid 4-bit block requantization loss.
  - Built-in symmetric per-row `INT8` quantization (`cos > 0.9999`, `2×` less HBM traffic), frozen-backbone SWA checkpoint soup (`soup`), and 2-tier Core/Coda scaling (`--core-mul` / `--coda-mul`).
- **Distillation & On-Policy Data (`photon_forge/data/`, `photon_forge/train/`):**
  - Memory-chunked full-vocab `KL + hidden cosine + completion CE` distillation (`--freeze-backbone` locks bridges/attention while polishing reasoning/code).
  - Self-contained on-policy execution-verified Python trajectory generator (`152` strictly eval-disjoint algorithm/DS specs) and teacher tapper (`tap3.bf16` + exact assistant `loss_mask.u8`).
- **Engine-Agnostic Export & Offline BF16 Merge (`photon_forge/export/`):**
  - `photon-forge export`: emits verified `photon_config.json` + `photon_overlay.safetensors` (`OVERLAY_SPEC.md`) with SHA-256 checksums.
  - `photon-forge merge-bf16`: folds adapted backbone + linear LoRA (`W + (B @ A) * scale`) into a clean HuggingFace BF16 checkpoint ready for offline re-quantization (`FITQ`, `FP8`, `GGUF`).
- **Verification (`photon_forge/eval/`):**
  - `photon-forge eval`: 34-test live OpenAI-compatible evaluation suite (6 math, 4 sandboxed Python, 3 tool JSON, 18 single-needle `4K–232K`, 3 multi-needle `16K–128K`).

## Quickstart

```bash
pip install -e ".[dev]"
pytest

# 1. Generate execution-verified on-policy Python traces from a stock teacher server
photon-forge gen-code --urls http://127.0.0.1:8000 --model my-model --out raw_code.jsonl

# 2. Average frozen-backbone LoRA checkpoints + apply 2-tier Core/Coda scaling
photon-forge soup --ckpts step_0100.pt step_0150.pt step_0200.pt \
  --core-mul 0.90 --coda-mul 0.55 --coda-start 18 --out final.pt

# 3. Export verified engine-agnostic overlay (BF16 or per-row INT8 LoRA)
photon-forge export --ckpt final.pt --out-dir ./overlay --lora-quant int8_rowwise

# 4. Or fold linear LoRA + backbone into a clean HF BF16 model for FITQ/FP8 re-quantization
photon-forge merge-bf16 --base-model /path/to/bf16 --ckpt final.pt \
  --out-hf-dir ./merged_bf16 --companion-overlay-dir ./slim_overlay

# 5. Live 34-test eval against any OpenAI-compatible serving endpoint
photon-forge eval --url http://127.0.0.1:8000 --model my-model --tag run1 --out eval.json
```
