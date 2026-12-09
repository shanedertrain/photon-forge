"""open-diagram script: Causal Hierarchical PHOTON Architecture for photon-forge README."""
from open_diagram import Diagram, Note, Panel, Tile, Tiles
from od_themes import dark


def build():
    d = Diagram(
        "Causal Hierarchical PHOTON Architecture",
        subtitle="Middle 60-75% Core runs at coarse rate T/C (1.5x-2.0x KV & speed); zero-lag Prelude skip preserves exact retrieval",
        note=Note(
            "Strict Causality",
            "Chunk g runs only once all C tokens exist and feeds positions >= (g+1)*C; t < C reads learned bos_h.",
        ),
        theme=dark(),
    )

    (tokens,), (prelude,), (chunker, core), (converter,), (coda,) = d.columns(
        [
            [
                Panel(
                    "Input Stream",
                    Tiles(["Token IDs", "Embeddings"], cols=1),
                    sub="Rate T",
                    tone="neutral",
                )
            ],
            [
                Panel(
                    "Prelude",
                    Tiles(["First 15-20% layers", "Full KV cache"], cols=1),
                    sub="Rate T (exact)",
                )
            ],
            [
                Panel(
                    "ContextChunker",
                    Tiles(["C -> 1 learned pool", "RMSNorm + SwiGLU"], cols=1),
                    sub="Causal boundary",
                    tone="accent",
                ),
                Panel(
                    "Coarse Core",
                    Tiles(["Middle 60-75% layers", "C x smaller KV cache", "Runtime INT8 LoRA"], cols=1),
                    sub="Rate T / C",
                ),
            ],
            [
                Panel(
                    "ContextConverter",
                    Tiles(["1 -> C slot expand", "Gated fusion + MLP"], cols=1),
                    sub="Causal (z[g-1])",
                    tone="accent",
                )
            ],
            [
                Panel(
                    "Coda + Head",
                    Tiles(["Last 15-20% layers", "Full KV cache", "LM Head"], cols=1),
                    sub="Rate T (output)",
                    tone="neutral",
                )
            ],
        ],
        gap=84,
        row_gap=44,
        valign="top",
    )

    d.group("Coarse-Rate Core (75% of Looped Visits)", [chunker, core], sub="Separate T/C paged KV")

    top_lane = min(p.y for p in d.placed) - 88
    d.link(tokens, prelude)
    d.link(prelude, chunker, label="C tokens")
    d.link(chunker, core, start="bottom", end="top", label="rate T/C")
    d.link(core, converter, label="z[g-1] shifted")
    d.link(
        prelude,
        converter,
        start="top",
        end="top",
        via_y=top_lane,
        label="zero-lag Prelude skip (pre_h[t])",
    )
    d.link(converter, coda, label="rate T")
    return d
