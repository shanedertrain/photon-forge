"""open-diagram script: photon-forge dual-track pipeline (Lossless Drafters + Causal Core Retrofit)."""
from open_diagram import Diagram, Note, Panel, Tiles
from od_themes import dark


def build():
    d = Diagram(
        "photon-forge Dual-Track Pipeline",
        subtitle="Track A: Production 100% lossless drafters (PHOTON-C8 & DFlash2 B=16 + WiSE-FT)  |  Track B: Causal hierarchical Core retrofit research",
        note=Note(
            "Empirical Rule",
            "Always gate Track B Core retrofits on multi-turn tool-using coding suites (Easy-54 / CORE6), not only micro-needle tests. Use Track A when coding accuracy must stay 100% lossless.",
        ),
        theme=dark(),
    )

    (src, corp), (tr_a, tr_b), (art_a, art_b), (eng, gate) = d.columns(
        [
            [
                Panel(
                    "Target Model",
                    Tiles(["HFTransformerAdapter", "Inkling2LoopAdapter", "4-tap target features"], cols=1),
                    sub="Frozen base weights",
                    tone="neutral",
                ),
                Panel(
                    "On-Policy Corpus",
                    Tiles(["gen-code (152 specs)", "General + reasoning", "Buried-needle 4K-16K"], cols=1),
                    sub="Eval-disjoint traces",
                    tone="neutral",
                ),
            ],
            [
                Panel(
                    "Track A: Lossless Drafters",
                    Tiles(["Target-Anchored PHOTON C=8", "DFlash2 5L B=16 on-policy", "WiSE-FT 70/30 blend"], cols=1),
                    sub="Zero target weight change",
                    tone="accent",
                ),
                Panel(
                    "Track B: Core Retrofit",
                    Tiles(["4-way exactness gate", "Full-vocab KL + CE DDP", "Runtime LoRA + SWA soup"], cols=1),
                    sub="Research (C=2 / C=4 Core)",
                ),
            ],
            [
                Panel(
                    "Drafter Checkpoints",
                    Tiles(["WiSE70-BF16 (B=16, 945 MB)", "PHOTON-C8 (8x smaller KV)", "Verified SHA-256"], cols=1),
                    sub="Production-ready",
                    tone="accent",
                ),
                Panel(
                    "Overlay / BF16 Merge",
                    Tiles(["photon_overlay.safetensors", "merge-bf16 for FITQ/FP8", "OVERLAY_SPEC.md"], cols=1),
                    sub="Engine-agnostic contract",
                ),
            ],
            [
                Panel(
                    "Serving Engines",
                    Tiles(["inkling-cmp-engine (Rust)", "TensorFold + FITQ v1.0.3", "Exact Leviathan verify"], cols=1),
                    sub="Zero Python at serve time",
                    tone="neutral",
                ),
                Panel(
                    "Quality & Parity Gates",
                    Tiles(["Easy-54 & CORE6 coding", "4K-232K needle + logprob", "0/9,600 greedy diff"], cols=1),
                    sub="Mandatory before ship",
                    tone="neutral",
                ),
            ],
        ],
        gap=84,
        row_gap=104,
        valign="top",
    )

    d.group("Track A · Production Lossless", [tr_a, art_a], sub="54/54 Easy-54 · 5/6 CORE6")
    d.group("Track B · Research Core Retrofit", [tr_b, art_b], sub="OVERLAY_SPEC.md")

    d.link(src, tr_a)
    d.link(corp, tr_a)
    d.link(src, tr_b)
    d.link(corp, tr_b)
    d.link(tr_a, art_a)
    d.link(tr_b, art_b)
    d.link(art_a, eng)
    d.link(art_b, eng)
    d.link(eng, gate, start="bottom", end="top")
    return d
