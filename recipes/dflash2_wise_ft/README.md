# Recipe: Lossless 5-Layer `B=16` DFlash2 Drafter + WiSE-FT (`WiSE70-BF16`)

This recipe summarizes the exact lossless drafter training and ensembling workflow used to build [`cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16`](https://huggingface.co/cambash23/Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16) for `Inkling-2-Mini` (`FITQ v1.0.3-selfcalib` and native `NVFP4`/`MXFP8`).

Because the drafter is verified token-for-token by the target model under exact Leviathan rejection sampling (and greedy argmax verification), target output distribution and coding accuracy are **100% lossless** (`Easy-54`: `54/54`, `CORE6`: `5/6`).

## Why `5L B=16 + WiSE-FT 70/30` Beat Larger `8L` Drafters

1. **Same draft step latency as stock `5L B=8`, double the lookahead ceiling:** Extending a 5-layer `DFlash2` checkpoint from `block_size = 8` (`K <= 7`) to `block_size = 16` (`K <= 15`) changes **zero** tensor shapes in `model.safetensors`. At `1` user, `block_eff = 15` unlocks `5-7` accepted tokens per round on structured/code bursts without paying the `+60%` draft latency of an 8-layer model.
2. **4-tap on-policy target features (`[5, 23, 41, 48]`):** Training exclusively on teacher-forced corpora under-predicts long-horizon tokens on self-generated traces. Mixing `40%` on-policy coding/reasoning/general trajectories (generated from the target model itself and tapped at layers `[5, 23, 41, 48]`) with `60%` multi-domain shards lifted `Easy-54` coding acceptance strongly.
3. **Why `WiSE-FT 70/30` beat the raw fine-tune:** A pure `B=16` on-policy fine-tune (`D3`, `alpha = 1.0`) boosted agentic acceptance (`core6_ledger_c1` `+20.4%` to `520.6 tok/s`) but regressed `-4.2%` on `core6_cron_c8` (`646.9` vs `675.0 tok/s`) and softened unseen math/general prompts. Weight-space ensembling (`0.70 * D3 + 0.30 * Stock`, Wortsman et al.) set a new high on `onpolicy_general` (`B=8` `4.284`), recovered `core6_cron_c8` (`679.6 tok/s`, `+0.7%`), kept `98.7%` of the agentic `B=16` gain (`core6_ledger_c1` `510.0 tok/s`, `+18.0%`), and hit `54/54` on `Easy-54` (`89.5 s` with `v103-df16-kopt`).

## Reproduction Steps

### 1. Collect 4-Tap On-Policy Shards

Generate on-policy traces from your target server (`photon-forge gen-code` plus general/reasoning/structured prompts), then tap the target model's hidden states at layers `[5, 23, 41, 48]` (for `Inkling-2-Mini`, matching `dflash_config.target_layer_ids`) alongside exact token IDs.

### 2. Distill 5-Layer `DFlash2` at `B=16`

Starting from the pretrained 5-layer `Inco AI` `Inkling-2-Mini-DFlash2` checkpoint:

- **Horizon:** `block_size = 16` (`15` draft tokens per block), mixing `block_size = 8` batches every 3 steps (`mix_b8_every = 3`) so both `K <= 7` (batched shared rounds) and `K <= 15` (solo bursts) stay sharp.
- **Objective:** Position-decayed target cross-entropy (`pos_decay = 0.92`) plus rank-256 bilinear selector loss (`sel_weight = 0.75`), with L2 weight anchoring to the pretrained base (`anchor_wd = 0.002`, `back_anchor_wd = 0.02`).
- **Schedule:** `600` optimizer steps (`lr = 1.2e-4`, `lr_cb = 4.0e-5`, `blocks_per_seq = 32`), mixing `60%` multi-domain taps with `40%` on-policy code/general taps (`extra_mix = 0.40`).

### 3. Apply `70/30` WiSE-FT Blend

Blend the fine-tuned `5L B=16` weights with the pretrained `Inco AI` base in FP32 and emit BF16:

```bash
photon-forge wise-blend \
  --base-dir /path/to/Inkling-2-Mini-DFlash2 \
  --finetuned-dir /path/to/d3_5l_b16_step600 \
  --out-dir ./Inkling-2-Mini-DFlash2-v103-5L-B16-WiSE70-BF16 \
  --alpha 0.70 \
  --block-size 16
```

### 4. Serving Guidance

- **Solo / low concurrency (`1-2` streams):** Use the full `B=16` window (`K <= 15`, adaptive `block_eff` in `{7, 11, 15}`).
- **High concurrency (`c >= 8` shared rounds):** Cap shared-round draft length at `K = 7` (`TF_INKLING2_DFLASH2_SHARED_MAX_K=7` in TensorFold) so verification rows stay inside the compact `TOK=16` MoE sweet spot rather than overflowing into slower large-batch prefill tiles.

## Verified Results (`1x CMP 170HX`, `FITQ v1.0.3-selfcalib`, `v103-df16-kopt` at `180 W`)

| Setting (`TF_INKLING2_DFLASH2_SHARED_MAX_K=7`) | Card / Power | Structured / Code / Prose (`tok/s`) | Notes |
|---|---|---:|---|
| `1u` (`8x256K`, `c=1`) | `80 GiB` / `180 W` | `421.7 / 296.6 / 256.1` (`432.5 / 306.5 / 261.0` stream) | `core6_ledger_c1`: `510.0 tok/s` (`alpha=7.76`, `+18.0%`) |
| `8u` (`8x256K`, `c=8`) | `80 GiB` / `180 W` | `1,337.2 (pk 1,448.2) / 753.3 / 800.1` | `64 GiB`: `1,363.4 / 709.5 / 755.8` |
| `16u` (`16x128K`, `c=16`) | `80 GiB` / `180 W` | `1,785.1 (pk 1,875.2) / 954.5 / 1,066.3` | Beats pre-kopt `250 W` peak (`1,852`) at `180 W` |
| `16u` (`16x128K`, `c=16`, pre-kopt ref) | `80 GiB` / `250 W` | `1,830.2 (pk 1,852) / 1,090.1 / 1,140.3` | `524K` ctx decode: `170.6 tok/s` (`+34.3%`) |
| `Easy-54` (`c=8`, `low`, `lotar` protocol) | `80 GiB` / `180 W` | `54/54` in `89.5 s` (`36.19 tasks/min`) | `+19.4%` vs `106.9 s` (`df16-opt`), `CORE6` `5/6` (`37/38`) |
