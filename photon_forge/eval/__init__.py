"""Live OpenAI-compatible evaluation suite and PyTorch-vs-engine logprob parity checker."""
from photon_forge.eval.parity import compare_pytorch_vs_server_logprobs

__all__ = ["compare_pytorch_vs_server_logprobs"]
