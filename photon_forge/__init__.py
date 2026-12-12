"""photon-forge: Model-agnostic causal hierarchical PHOTON retrofit toolkit."""

from photon_forge.bridge import ContextChunker, ContextConverter, RMSNormFP32
from photon_forge.lora import (
    DenseLinearRuntimeAdapter,
    GroupedMoERuntimeAdapter,
    dequantize_rowwise_i8,
    quantize_rowwise_i8,
    scale_lora_tiers,
    soup_lora_checkpoints,
)
from photon_forge.wise_ft import wise_blend_safetensors

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "RMSNormFP32",
    "ContextChunker",
    "ContextConverter",
    "GroupedMoERuntimeAdapter",
    "DenseLinearRuntimeAdapter",
    "quantize_rowwise_i8",
    "dequantize_rowwise_i8",
    "scale_lora_tiers",
    "soup_lora_checkpoints",
    "wise_blend_safetensors",
]
