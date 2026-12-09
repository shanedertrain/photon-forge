"""On-policy data generation, teacher tapping, and memory-mapped distillation datasets."""
from photon_forge.data.tap_dataset import PrefixTapDataset, SingleTapDataset, tokenize_with_assistant_mask

__all__ = ["PrefixTapDataset", "SingleTapDataset", "tokenize_with_assistant_mask"]
