# photon-forge — Agent Instructions

`photon-forge` retrofits strictly causal hierarchical **PHOTON** (`Prelude @ T -> ContextChunker -> Coarse Core @ T/C -> ContextConverter -> Coda @ T`) onto pretrained Transformer and MoE models, producing frozen overlays (`OVERLAY_SPEC.md`) or offline-merged BF16 Hugging Face checkpoints. `CLAUDE.md` is a symlink to this file.

## Repository Map

| Path | Role |
|---|---|
| `photon_forge/bridge.py` | Causal `ContextChunker`, `ContextConverter` (with zero-lag Prelude skip), `RMSNormFP32` |
| `photon_forge/lora.py` | Standalone `GroupedMoERuntimeAdapter` (`a2/b2`, `ax/bx`), `DenseLinearRuntimeAdapter`, per-row `INT8` quantizer, SWA soup, 2-tier Core/Coda scaling |
| `photon_forge/adapters/` | `ModelAdapter` ABC, `verify_adapter_exactness()` gate, `HFTransformerAdapter`, `Inkling2LoopAdapter` |
| `photon_forge/data/` | `code_gen.py` (152 eval-disjoint sandbox-verified Python specs), `tap_dataset.py` (teacher tapper + memmap datasets) |
| `photon_forge/train/` | `losses.py` (memory-chunked full-vocab KL + hidden cosine + CE), `distill.py` (DDP trainer with `--freeze-backbone`) |
| `photon_forge/export/` | `overlay.py` (BF16 / `int8_rowwise` exporter + SHA-256 verifier), `merge_bf16.py` (offline BF16 merger for FITQ/FP8/GGUF) |
| `photon_forge/eval/` | `live_suite.py` (34-test OpenAI live eval), `parity.py` (PyTorch vs engine step-0 top-k logprob checker) |
| `photon_forge/wise_ft.py` | FP32 `WiSE-FT` weight-space ensembling (`wise_blend_safetensors` / `photon-forge wise-blend`) for lossless `DFlash2` / PHOTON drafters |
| `recipes/dflash2_wise_ft/` | Production 4-tap on-policy `DFlash2 5L B=16` + `70/30 WiSE-FT` recipe (`WiSE70-BF16`) |
| `OVERLAY_SPEC.md` | Frozen binary/JSON contract between `photon-forge` and any serving engine |
| `tests/` | Unit + end-to-end `pytest` suite (`18` tests, CPU-runnable in ~6 s) |

## Track Selection Rule (Read First)

- **Production coding / reasoning workloads (lossless required):** Choose **Track A** (`Target-Anchored PHOTON C=8` drafter KV compression in `inkling-cmp-engine`, and/or 4-tap on-policy `DFlash2 B=16` + `photon-forge wise-blend --alpha 0.70`). Target weights are never modified and coding accuracy stays 100% lossless (`Easy-54` `54/54`, `CORE6` `5/6`).
- **Research Core compression (lossy `C=2` / `C=4` Core retrofit):** Choose **Track B** below. Empirical testing on `Inkling-2-Mini` (`C=2 v2`) showed that passing `32/34` micro-tests (`18/18` single-needle `4K-232K`, `3/3` multi-needle, `6/6` math) did **not** prevent multi-turn coding regression (`41/54` `Easy-54`, `0/6` `CORE6`). **Always gate Track B retrofits on a multi-turn tool-using coding benchmark (`Easy-54` / `CORE6`) before recommending for production.**

## Standard Workflow (Pointing `photon-forge` at a New Model & Engine)

1. **Wrap the model & pass the 4-way gate FIRST (mandatory before any training):**
   - Standard HF decoders (`Llama`, `Qwen2/3`, `Mistral`, `Gemma`, `DeepSeek`): use `HFTransformerAdapter(model, prelude_end=..., coda_start=...)` (default heuristic: ~20% Prelude / ~60% Core / ~20% Coda).
   - Novel architectures (looped depth, AttnRes, custom routing): subclass `ModelAdapter` (~60–100 LOC).
   - Always run `verify_adapter_exactness(adapter, chunker, converter)` with perturbed bridge weights. **Never start training until all 4 checks pass** (`fwd_leak == 0`, `grad_future == 0.0`, `chunked_min_cos > 0.999`, `stream1_min_cos > 0.999` with speculative rollback).
2. **Choose chunk factor `C`:**
   - **`C = 2`**: near-lossless daily driver (`~1.5×` speed + `~1.5×` lossless BF16 KV capacity).
   - **`C = 4`**: maximum throughput & KV (`~2.0×` speed/KV, ideal for long-context RAG/retrieval/summarization; expects modest multi-step math/code trade-off).
3. **Collect clean teacher data:**
   - Pre-tap long-context multi-domain sequences (`tap3.bf16` + exact assistant `loss_mask.u8`) from the **unquantized** stock teacher model.
   - Generate concise, sandbox-verified on-policy coding trajectories via `photon-forge gen-code` (strictly eval-disjoint — never add `LRUCache`, `Dijkstra`, `MergeIntervals`, or `eval_rpn`).
4. **Distill in stages:**
   - **Stage 1 (Structure + Long Context):** Unfreeze `chunker + converter + attention + norms + routers` on mixed long-context taps + synthetic buried-needle sequences (`4K–16K`). Keep MoE/dense FFN weights frozen.
   - **Stage 2/3 (Reasoning & Code Polish):** Attach standalone runtime LoRA (`rank = 16` for `C = 2`, `rank = 32` for `C = 4`) and pass **`--freeze-backbone`** so bridges and attention cannot drift away from `100%` long-context needle retrieval.
5. **Export or Merge:**
   - **Serving on quantized base weights (`NVFP4`, `MXFP4`, `INT4`):** `photon-forge export --lora-quant int8_rowwise` (never merge LoRA into block-16 FP4 directly — requantization destroys adapter signal).
   - **Offline re-quantization (`FITQ`, `FP8`, `GGUF`):** `photon-forge merge-bf16` folds adapted backbone + linear LoRA (`W + (B @ A) * scale`) into a clean BF16 HF directory (`quantization_config` stripped) plus a slim companion bridge overlay.
6. **Verify end-to-end on the target engine:**
   - `photon-forge verify-overlay <overlay_dir>` (SHA-256 + finite values).
   - `compare_pytorch_vs_server_logprobs(...)` (`top1_match == True`, `worst_top1_delta <= 0.05`).
   - `photon-forge eval --url <endpoint> --model <id> --tag <name> --out eval.json` (34-test math/code/tool/4K–232K single & multi-needle gate).
   - If using speculative decoding (`DFlash2` / `PHOTON-C8`), re-tap target hidden states from the serving engine with the overlay active and adapt the drafter on all training shards (`>= 2,000` steps) to recover full acceptance.

## Troubleshooting Playbook

| Symptom | Likely Root Cause | Fix |
|---|---|---|
| `Forward causality leak` or `Autograd causality leak` in `verify_adapter_exactness` | Core chunk `g` is visible to tokens `< (g + 1) * C`, or missing `bos_h` shift on `t < C` | Verify `N_prev = (T - 1) // C`, prepend `bos_h` at index `0` of `z_table`, index with `pos // C` (not `(pos // C) + 1`). |
| `Chunked != Full` or `1-token streaming != Full` (`cos < 0.995`) | Wrong `position_ids` / KV offset in Core cache, or `pending_pre_h` not prepended before chunking | Check `base_chunk_idx = state.seen_chunks` before updating `seen_chunks`, and verify `core_cache` uses coarse `pos_coarse = seen_chunks .. seen_chunks + n_new` while `full_cache` uses token `pos_full`. |
| Needle / multi-needle retrieval drops after Stage-2/3 math & code training | Backbone drifted or Coda LoRA amplitude overpowers Prelude skip | Re-run with `--freeze-backbone`, or sweep 2-tier Core/Coda scaling (`photon-forge soup --core-mul 0.90 --coda-mul 0.55 --coda-start <L>`) — restores multi-needle without retraining. |
| OOM at `12K–16K` sequence length during DDP training | Attention `O(T^2)` activations or unchunked MoE `torch._grouped_mm` | Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, lower `tok_chunk` (`1024`) and attention `q_blk` (`256`), use `grad_ckpt=True`, or enable `--freeze-backbone` (saves ~10–15 GiB). |
| Code or math evals return empty content / syntax errors at `max_tokens` | Model `<think>` trace exceeded eval token cap before emitting final answer / closing fence | Filter on-policy training traces with `--max-keep-tokens 1200` in `gen-code` so the model learns concise reasoning. |
| PyTorch vs engine logprob mismatch (`top1_delta > 0.05`) | Layout/dtype bug in engine consumer (transposed `b2_t`/`bx_t`, `rms_eps`, logit `softcap`, or double-applied routing weight `gamma`) | Run `verify-overlay`; check `OVERLAY_SPEC.md` tensor layouts (`b2_t` is `[E, r, H]`, `w_fuse_gu = cat([fuse_gate, mlp_gate, mlp_up])`, `rms_eps = 1e-4`), and verify `int8_rowwise` scale folding (`scale * s_a * s_b`). |
| Engine speculative greedy/sampled parity fails (`> 0` diffs) | Speculative draft rejection did not rewind PHOTON chunk state (`seen_tokens`, `seen_chunks`, `pending_pre_h`, `last_z_h`, `core_cache`) | Checkpoint all 5 chunk-state fields alongside KV lengths before verify and restore atomically on reject (tested in `verify_adapter_exactness`). |
| `merge-bf16` raises `ValueError` on nonlinear adapter | `ax/bx` uses `SiLU(x @ ax.T) @ bx.T` which cannot be algebraically folded into linear `W` | Keep `ax/bx` in `--companion-overlay-dir` (default), pass `--drop-nonlinear-x` to test quality without it, or train with `has_x=False` when targeting pure zero-overlay FITQ/FP8 merge. |
| `transformers` 5.x `FutureWarning` or `past_key_values` TypeError | Transformers 5.x transitioning decoder layers from `past_key_values` to `cache` | `HFTransformerAdapter._call_layer` inspects `layer.forward` signature automatically; mirror that pattern in custom adapters. |

## Verification Gate Before Opening a PR

```bash
pytest -v
python3 -m photon_forge.cli --help
```

Never commit credentials, model weights (`*.pt`, `*.safetensors`), raw JSONL datasets, or environment-specific hostnames/paths.
