<h1 align="center">photon-forge</h1>

<p align="center">
  <sub><b>Lossless Speculative Drafter Distillation (PHOTON-C8 &amp; DFlash2 B=16 + WiSE-FT) &amp; Causal Hierarchical Core Retrofit Toolkit</b></sub>
  <br><br>
  <a href="OVERLAY_SPEC.md"><img src="https://img.shields.io/badge/Overlay%20Spec-photon__v1-D97706?style=for-the-badge" alt="Overlay Spec photon_v1" height="26" /></a>
  <a href="recipes/dflash2_wise_ft/README.md"><img src="https://img.shields.io/badge/Production-WiSE70%20B%3D16%20Lossless-2EA44F?style=for-the-badge" alt="WiSE70 B=16 Lossless Recipe" height="26" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563EB?style=for-the-badge" alt="Apache-2.0" height="26" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge" alt="Python 3.10+" height="26" />
</p>

<p align="center">
  <img src=".github/photon-forge-hero.jpg" alt="photon-forge: Lossless Drafter Distillation and Causal Hierarchical PHOTON Retrofit Toolkit" width="100%" />
</p>

Model-agnostic PyTorch toolkit for two complementary acceleration tracks on pretrained Transformer and Mixture-of-Experts language models:

- **Track A (Production, 100% Lossless):** Target-Anchored PHOTON drafter KV compression (`8x` smaller global KV in [`inkling-cmp-engine`](https://github.com/shanedertrain/inkling-cmp-engine)) and 4-tap on-policy `DFlash2` `B=16` distillation + `WiSE-FT` weight-space ensembling (`photon-forge wise-blend`, see [`recipes/dflash2_wise_ft/README.md`](recipes/dflash2_wise_ft/README.md)). Target weights and output distributions stay untouched.
- **Track B (Research, Lossy Core Retrofit):** Strictly causal hierarchical PHOTON (coarse-rate Core compression at `T / C` + zero-lag Prelude skip + quantization-safe runtime LoRA + offline BF16 merge) for exploring compute/KV compression beyond speculative decoding.

## Empirical Findings: Production vs. Research

We evaluated both tracks end-to-end on Thinking Machines Lab's `Inkling-2-Mini` on NVIDIA CMP 170HX (`sm_80`, `180 W`) using both micro-evals (34-test math/code/tool/4K-232K needle) and multi-turn tool-using coding-agent suites (`Easy-54` and `CORE6`, following [`lotar/inkling-2-mini-rtx`](https://github.com/lotar/inkling-2-mini-rtx)):

| Track / Configuration | Quality (`Easy-54` / `CORE6` / Parity) | Speed & Memory (Solo CMP 170HX, `180 W`) | Status |
|---|---|---|---|
| **Track A1:** Target-Anchored `PHOTON C=8` drafter in [`inkling-cmp-engine`](https://github.com/shanedertrain/inkling-cmp-engine) | `0 / 9,600` greedy diffs (100% lossless) | `8x` smaller drafter global KV (`2.03 -> 0.254 GiB`); `+10.5%` at `10x256K` (`3.21x` faster draft); unlocks `12x256K` (`546.1 tok/s`) | **Production** |
| **Track A2:** [`WiSE70-BF16`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16) (`5L B=16`) + [`FITQ v1.0.3-selfcalib`](https://huggingface.co/cambash23/Inkling-2-Mini-FITQ-4.70bpw-v103-selfcalib) + [`Morrowmake#4`](https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold/pull/4) | **`54 / 54`** `Easy-54` (`100%`), **`5 / 6`** `CORE6` (`37/38`), `8/8` contract gates | `c=16` (`16x128K`) **`1,785.1`** (`1,875.2` pk) `/ 954.5 / 1,066.3 tok/s`; `Easy-54` in **`89.5 s`** (`36.19/min`, `+19.4%`); `1M` ctx `100%` needle PASS | **Production** |
| **Track B:** Causal Hierarchical Core Retrofit (`C=2 v2` on `Inkling-2-Mini`) | `32/34` micro-evals (`18/18` single-needle `4K-232K`, `3/3` multi-needle), **but** `41/54` `Easy-54` and `0/6` `CORE6` | `~1.5x` Core FLOP/KV reduction | **Research only** |

> **Key lesson for agents and practitioners:** Micro-benchmarks (single-turn math, JSON schema, and 4K-232K needle retrieval) do **not** catch multi-turn coding and long-horizon reasoning degradation from coarse-rate Core compression. Always gate any Track B Core retrofit on a multi-turn tool-using coding benchmark (`Easy-54` / `CORE6`) before shipping, and prefer Track A lossless drafters + `WiSE-FT` when coding accuracy cannot be traded away.

## Architecture

Running the middle 60–75% of a deep or looped Transformer at coarse chunk resolution `T / C` (`C = 2` or `C = 4`) cuts both compute and **lossless BF16 KV cache** by `1.5×–2.0×` without quantizing KV or pretraining from scratch. Adding an **exact zero-lag Prelude skip** (`pre_h[t]`) around the coarse Core preserves exact token-level copying (needles, JSON keys, code syntax) out to `232K+` tokens:

<p align="center">
  <img src=".github/photon-architecture.png" alt="Causal Hierarchical PHOTON Architecture" width="100%" />
</p>

## Dual-Track Pipeline

<p align="center">
  <img src=".github/photon-pipeline.png" alt="photon-forge Dual-Track Pipeline: Track A Lossless Drafters and Track B Research Core Retrofit" width="100%" />
</p>

## Key Components

- **Lossless Drafter WiSE-FT (`photon_forge/wise_ft.py`, `recipes/dflash2_wise_ft/`):**
  - `wise_blend_safetensors()` / `photon-forge wise-blend`: blends a fine-tuned `B=16` drafter with its pretrained base in FP32 (`alpha * finetuned + (1 - alpha) * base`, default `0.70`) with key/shape/finite checks, `dflash_config.block_size` update, and SHA-256 reporting.
  - Full 4-tap on-policy `DFlash2 5L B=16` + `70/30` `WiSE-FT` recipe documented in [`recipes/dflash2_wise_ft/README.md`](recipes/dflash2_wise_ft/README.md), producing [`cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16).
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

# 1. Track A (Lossless): WiSE-FT 70/30 blend of a fine-tuned B=16 DFlash2 drafter with its pretrained base
photon-forge wise-blend \
  --base-dir /path/to/Inkling-2-Mini-DFlash2 \
  --finetuned-dir /path/to/d3_5l_b16_step600 \
  --out-dir ./Inkling-2-Mini-DFlash2-WiSE70-BF16 \
  --alpha 0.70 --block-size 16

# 2. Track B (Research): Generate execution-verified on-policy Python traces from a stock teacher server
photon-forge gen-code --urls http://127.0.0.1:8000 --model my-model --out raw_code.jsonl

# 3. Average frozen-backbone LoRA checkpoints + apply 2-tier Core/Coda scaling
photon-forge soup --ckpts step_0100.pt step_0150.pt step_0200.pt \
  --core-mul 0.90 --coda-mul 0.55 --coda-start 18 --out final.pt

# 4. Export verified engine-agnostic overlay (BF16 or per-row INT8 LoRA)
photon-forge export --ckpt final.pt --out-dir ./overlay --lora-quant int8_rowwise

# 5. Or fold linear LoRA + backbone into a clean HF BF16 model for FITQ/FP8 re-quantization
photon-forge merge-bf16 --base-model /path/to/bf16 --ckpt final.pt \
  --out-hf-dir ./merged_bf16 --companion-overlay-dir ./slim_overlay

# 6. Live 34-test micro-eval against any OpenAI-compatible serving endpoint
photon-forge eval --url http://127.0.0.1:8000 --model my-model --tag run1 --out eval.json
```

## Companion Repositories & Published Weights

- **Inference engine (Rust + CUDA `sm_80`):** [`shanedertrain/inkling-cmp-engine`](https://github.com/shanedertrain/inkling-cmp-engine) (implements `--drafter-arch photon` Target-Anchored `PHOTON C=8` + native NVFP4/MXFP8 serving)
- **TensorFold + FITQ CMP 170HX serving PR:** [`Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold#4`](https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold/pull/4) and upstream [`ashhart/TensorFold#7633`](https://github.com/ashhart/TensorFold/pull/7633), [`#7634`](https://github.com/ashhart/TensorFold/pull/7634), [`#7643`](https://github.com/ashhart/TensorFold/pull/7643)
- **Published Apache-2.0 Checkpoints:**
  - [`cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16) (`5L`, `block_size=16`, `945 MiB`, lossless)
  - [`cambash23/Inkling-2-Mini-FITQ-4.70bpw-v103-selfcalib`](https://huggingface.co/cambash23/Inkling-2-Mini-FITQ-4.70bpw-v103-selfcalib) (`4.70 bpw`, `15.907 GB`, built with `Morrowmake/fitq v1.0.3`)
  - [`cambash23/Inkling-2-Mini-DFlash2-Global-L13`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-Global-L13) (`s3_l13` hybrid global drafter)

## Credits & Acknowledgments

`photon-forge` builds directly on research papers, architectures, evaluation suites, and open-source engineering from the following authors and organizations:

- **Fujitsu Research (PHOTON)** ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)): Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, and Akira Sakai, *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation."* Both the Target-Anchored PHOTON drafter (`C=8`/`C=16`) and the hierarchical coarse-rate Core (`ContextChunker` / `ContextConverter`) retrofit are inspired by PHOTON.
- **Thinking Machines Lab** ([Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)): Looped-core MoE architecture, Attention Residuals (AttnRes), native NVFP4/MXFP8 release, and DSpark speculative decoding work that motivated `Inkling2LoopAdapter`.
- **Inco AI** ([Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)): 5-layer parallel `DFlash2` speculative drafter architecture and pretrained base weights used for our `B=16` distillation and `WiSE70-BF16` blend.
- **Morrowmake** ([`fitq`](https://github.com/Morrowmake/fitq), [`Inkling-2-Mini-CMP-170HX-TensorFold`](https://github.com/Morrowmake/Inkling-2-Mini-CMP-170HX-TensorFold), [`vllm-cmp170hx`](https://github.com/Morrowmake/vllm-cmp170hx)): FITQ open trellis quantization format and `v1.0.3` self-calibration converter, CMP 170HX TensorFold serving patches, and `sm_80` optimization work.
- **Ash Hart (`ashhart`) & TensorFold contributors** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)): Native Zig + CUDA inference engine, FITQ kernel integration, and `DFlash2` CUDA/Metal runtime.
- **lotar** ([`lotar/inkling-2-mini-rtx`](https://github.com/lotar/inkling-2-mini-rtx)): Multi-turn tool-using coding-agent benchmark methodology (`Easy-54` and `CORE6`) that caught Track B Core-retrofit regressions and qualified our lossless production stack.
- **Mia's AI Lab (`@MiaAI_lab`)** ([MiaAI-Lab](https://github.com/MiaAI-Lab)): Multi-concurrency decode/prefill evaluation protocol (`structured / code / prose`), `sparkDash`, and serving recipe conventions.
- **0xSero & Sybil Solutions** ([`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)): Ceiling-first roofline analysis, noise-controlled A/B hill-climbing ledger, and qualification discipline.
- **Open-Source Inference & CMP 170HX Unlock Community:** `satellitedown` (`ingine`, `fngine`, `Cinference`), `Neroued` (`NInfer`), `alesha-pro` (`maya-inkling-mini`), `snailbrainx` (`inkling-2-mini-sm80`), and the CMP 170HX bring-up/unlock contributors (`amoghmunikote`, `kate-land`, `scrameta`, `it-still-boots`).
- **Foundational Research Methods:**
  - **WiSE-FT & Model Soups:** Mitchell Wortsman, Gabriel Ilharco, et al., *"Robust fine-tuning of zero-shot models"* ([arXiv:2109.01903](https://arxiv.org/abs/2109.01903)) and *"Model soups"* ([arXiv:2203.05482](https://arxiv.org/abs/2203.05482))
  - **SWA:** Pavel Izmailov et al. ([arXiv:1803.05407](https://arxiv.org/abs/1803.05407))
  - **LoRA:** Edward J. Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models"* ([arXiv:2106.09685](https://arxiv.org/abs/2106.09685))
  - **Speculative Decoding:** Yaniv Leviathan, Matan Kalman, Yossi Matias ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) and Charlie Chen et al. ([arXiv:2302.01318](https://arxiv.org/abs/2302.01318))
  - **Recurloop & 2DSD (ablated during scouting):** Recurloop ([arXiv:2612.03907](https://arxiv.org/abs/2612.03907)) and SqueezeAILab / `minseo25` ([2DSD](https://github.com/SqueezeAILab/2DSD))
- **Ecosystem:** PyTorch, Hugging Face `transformers`, and `safetensors`.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

