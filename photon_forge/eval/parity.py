"""Verify step-0 top-k logprob parity between a PyTorch PHOTON model and an OpenAI-compatible engine."""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Sequence

import torch

from photon_forge.adapters import ModelAdapter, run_photon_train_forward
from photon_forge.bridge import ContextChunker, ContextConverter


DEFAULT_PARITY_PROMPTS = [
    "The quick brown fox jumps over the lazy dog. Meanwhile, in a quiet laboratory, researchers computed 17 * 23 =",
    "def fib(n):\n    if n <= 1:\n        return n\n    return",
    "In computer architecture, a cache line is typically 64 bytes. When two threads modify adjacent variables",
]


def query_server_top_logprobs(
    base_url: str,
    model_name: str,
    prompts: Sequence[str] = DEFAULT_PARITY_PROMPTS,
    top_k: int = 5,
    max_tokens: int = 16,
) -> list[dict[str, Any]]:
    """Query `/v1/completions` at temperature 0.0 and collect step-0 top-k logprobs."""
    url = base_url.rstrip("/") + "/v1/completions"
    results: list[dict[str, Any]] = []
    for p in prompts:
        body = json.dumps({
            "model": model_name,
            "prompt": p,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": top_k,
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            d = json.loads(resp.read())
        ch = d["choices"][0]
        top_lp = ch["logprobs"]["top_logprobs"][0]
        results.append({"prompt": p, "text": ch["text"], "top_logprobs": top_lp})
    return results


@torch.no_grad()
def compare_pytorch_vs_server_logprobs(
    adapter: ModelAdapter,
    chunker: ContextChunker,
    converter: ContextConverter,
    tokenizer: Any,
    base_url: str,
    model_name: str,
    prompts: Sequence[str] = DEFAULT_PARITY_PROMPTS,
    top_k: int = 5,
    max_top1_delta: float = 0.05,
) -> dict[str, Any]:
    """Compare PyTorch PHOTON forward step-0 logprobs against a live OpenAI serving engine."""
    device = next(chunker.parameters()).device
    unembed = adapter.lm_head_weight().detach()
    softcap = adapter.logit_softcap
    srv = query_server_top_logprobs(base_url, model_name, prompts=prompts, top_k=top_k)

    rows: list[dict[str, Any]] = []
    worst_delta = 0.0
    all_top1_match = True
    for p, sr in zip(prompts, srv):
        ids = tokenizer.encode(p, add_special_tokens=False)
        inp = torch.tensor([ids], device=device, dtype=torch.long)
        h = run_photon_train_forward(adapter, chunker, converter, inp, grad_ckpt=False)
        logits = torch.nn.functional.linear(h[0, -1:].to(unembed.dtype), unembed)[0].float()
        if softcap is not None and softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        lp = torch.log_softmax(logits, dim=-1)
        vals, idxs = lp.topk(top_k)
        pt_top = {tokenizer.decode([int(ix)]): round(float(v), 4) for ix, v in zip(idxs, vals)}
        rs_top = {k: round(float(v), 4) for k, v in sr["top_logprobs"].items()}

        pt_t1_tok, pt_t1_val = next(iter(pt_top.items()))
        rs_t1_tok, rs_t1_val = next(iter(rs_top.items()))
        t1_match = pt_t1_tok == rs_t1_tok
        delta = abs(pt_t1_val - rs_t1_val)
        all_top1_match = all_top1_match and t1_match
        worst_delta = max(worst_delta, delta)
        rows.append({
            "prompt": p[:60],
            "top1_match": t1_match,
            "top1_delta": round(delta, 4),
            "pt_top": pt_top,
            "srv_top": rs_top,
        })
    passed = all_top1_match and worst_delta <= max_top1_delta
    return {"pass": passed, "worst_top1_delta": round(worst_delta, 4), "prompts": rows}
