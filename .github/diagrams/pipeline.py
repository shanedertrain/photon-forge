"""open-diagram script: photon-forge end-to-end retrofit, export, and serving pipeline."""
from open_diagram import Diagram, Note, Panel, Tiles
from od_themes import dark


def build():
    d = Diagram(
        "photon-forge Retrofit Pipeline",
        subtitle="Model-agnostic distillation from frozen pretrained weights to verified engine overlays or FITQ/FP8 BF16 checkpoints",
        note=Note(
            "Clean Boundary",
            "photon-forge produces frozen artifacts (OVERLAY_SPEC.md); serving engines consume them with zero Python dependency.",
        ),
        theme=dark(),
    )

    (model, data), (gate, train), (overlay, merge), (serve, evalp) = d.columns(
        [
            [
                Panel(
                    "Pretrained Model",
                    Tiles(["HFTransformerAdapter", "Inkling2LoopAdapter"], cols=1),
                    sub="Frozen base weights",
                    tone="neutral",
                ),
                Panel(
                    "On-Policy Corpus",
                    Tiles(["gen-code (152 specs)", "Buried-needle 4K-16K", "Teacher tap3.bf16"], cols=1),
                    sub="Eval-disjoint",
                    tone="neutral",
                ),
            ],
            [
                Panel(
                    "4-Way Exactness Gate",
                    Tiles(["0 future grad check", "Full == Chunk == 1-tok", "Spec rollback parity"], cols=1),
                    sub="Mandatory pre-train",
                    tone="accent",
                ),
                Panel(
                    "DDP Distillation",
                    Tiles(["Full-vocab KL + CE", "--freeze-backbone", "SWA & 2-tier scale"], cols=1),
                    sub="Runtime MoE/dense LoRA",
                ),
            ],
            [
                Panel(
                    "Engine Overlay",
                    Tiles(["photon_overlay.safetensors", "BF16 or INT8 LoRA", "SHA-256 verified"], cols=1),
                    sub="No base weight edits",
                    tone="accent",
                ),
                Panel(
                    "Offline BF16 Merge",
                    Tiles(["W + (B @ A) * scale", "Zero LoRA runtime tax", "FITQ / FP8 / GGUF"], cols=1),
                    sub="Clean HF BF16 folder",
                ),
            ],
            [
                Panel(
                    "Inference Engines",
                    Tiles(["inkling-cmp-engine", "vLLM / SGLang plugin", "Lossless spec verify"], cols=1),
                    sub="CUDA / Rust runtime",
                    tone="neutral",
                ),
                Panel(
                    "Live Verification",
                    Tiles(["34-test OpenAI suite", "4K-232K needle check", "Logprob parity gate"], cols=1),
                    sub="Zero silent drift",
                    tone="neutral",
                ),
            ],
        ],
        gap=84,
        row_gap=44,
        valign="top",
    )

    d.group("Artifact Contract", [overlay, merge], sub="OVERLAY_SPEC.md")

    d.link(model, gate)
    d.link(data, train)
    d.link(gate, train, start="bottom", end="top")
    d.link(train, overlay)
    d.link(train, merge)
    d.link(overlay, serve)
    d.link(merge, serve)
    d.link(serve, evalp, start="bottom", end="top")
    return d
