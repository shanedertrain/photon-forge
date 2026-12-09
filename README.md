<h1 align="center">photon-forge</h1>

<p align="center">
  <sub><b>Causal Hierarchical PHOTON Retrofit Toolkit</b> — compress the middle 60–75% Core of pretrained Transformer &amp; MoE models to coarse rate <code>T / C</code> while preserving exact long-context retrieval</sub>
  <br><br>
  <a href="OVERLAY_SPEC.md"><img src="https://img.shields.io/badge/Overlay%20Spec-photon__v1-D97706?style=for-the-badge" alt="Overlay Spec photon_v1" height="26" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563EB?style=for-the-badge" alt="Apache-2.0" height="26" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge" alt="Python 3.10+" height="26" />
</p>

<p align="center">
  <img src=".github/photon-forge-hero.jpg" alt="photon-forge — Causal Hierarchical PHOTON Retrofit Toolkit" width="100%" />
</p>

Model-agnostic PyTorch toolkit for retrofitting **strictly causal hierarchical PHOTON** (coarse-rate Core compression + zero-lag Prelude skip + quantization-safe runtime LoRA) onto pretrained Transformer and Mixture-of-Experts language models.

## Architecture

Running the middle 60–75% of a deep or looped Transformer at coarse chunk resolution `T / C` (`C = 2` or `C = 4`) cuts both compute and **lossless BF16 KV cache** by `1.5×–2.0×` without quantizing KV or pretraining from scratch. Adding an **exact zero-lag Prelude skip** (`pre_h[t]`) around the coarse Core preserves exact token-level copying (needles, JSON keys, code syntax) out to `232K+` tokens:

<p align="center">
  <img src=".github/photon-architecture.png" alt="Causal Hierarchical PHOTON Architecture" width="100%" />
</p>

## End-to-End Retrofit Pipeline

<p align="center">
  <img src=".github/photon-pipeline.png" alt="photon-forge Retrofit Pipeline" width="100%" />
</p>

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

## Credits & Acknowledgments

`photon-forge` builds directly on research papers, architectures, and open-source engineering from the following authors and organizations:

- **Fujitsu Research — PHOTON** ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)): Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, and Akira Sakai, *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation."* The hierarchical coarse-rate Core (`ContextChunker` / `ContextConverter`) design in `photon-forge` is directly inspired by PHOTON, adapted here for post-training retrofitting with an exact zero-lag Prelude skip and standalone quantization-safe runtime LoRA.
- **Thinking Machines Lab** ([Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)): Looped-core MoE architecture, Attention Residuals (AttnRes), native NVFP4/MXFP8 release, and DSpark speculative decoding work that motivated the `Inkling2LoopAdapter`.
- **Inco AI** ([Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)): DFlash2 parallel speculative drafter architecture and lossless verification ecosystem.
- **Morrowmake** ([`fitq`](https://github.com/Morrowmake/fitq), [`TensorFold`](https://github.com/Morrowmake/TensorFold), [`vllm-cmp170hx`](https://github.com/Morrowmake/vllm-cmp170hx)): FITQ open trellis quantization format and converter, on-policy self-calibration conventions, and open Ampere (`sm_80`) inference tooling.
- **Mia's AI Lab (`@MiaAI_lab`)** ([MiaAI-Lab](https://github.com/MiaAI-Lab)): Multi-concurrency decode/prefill evaluation methodology and benchmark conventions.
- **Foundational Methods:**
  - **LoRA:** Edward J. Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models"* ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685))
  - **Speculative Decoding:** Yaniv Leviathan, Matan Kalman, Yossi Matias ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) and Charlie Chen et al. ([arXiv:2302.01318](https://arxiv.org/abs/2302.01318))
  - **SWA & Model Soups:** Pavel Izmailov et al. ([arXiv:1803.05407](https://arxiv.org/abs/1803.05407)) and Mitchell Wortsman et al. ([arXiv:2203.05482](https://arxiv.org/abs/2203.05482))
- **Ecosystem:** PyTorch, Hugging Face `transformers`, and `safetensors`.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

