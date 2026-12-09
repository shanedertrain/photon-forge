"""Memory-mapped teacher tap datasets (`tokens.i32`, `tap3.bf16`, `loss_mask.u8`) and assistant masker."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def tokenize_with_assistant_mask(tokenizer: Any, messages: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
    """Apply chat template and compute exact binary mask (`1` on assistant tokens, `0` on user/system).

    Works across any HuggingFace tokenizer with `apply_chat_template` (including reasoning/thinking tags)
    by incrementally matching prefix lengths before and after each assistant turn.
    """
    full_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if not isinstance(full_ids, list):
        full_ids = full_ids["input_ids"]
    mask = [0] * len(full_ids)

    for i, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        pref_before = tokenizer.apply_chat_template(messages[:i], tokenize=True, add_generation_prompt=True)
        if not isinstance(pref_before, list):
            pref_before = pref_before["input_ids"]
        pref_after = tokenizer.apply_chat_template(messages[: i + 1], tokenize=True, add_generation_prompt=False)
        if not isinstance(pref_after, list):
            pref_after = pref_after["input_ids"]
        s = 0
        while s < len(pref_before) and s < len(full_ids) and pref_before[s] == full_ids[s]:
            s += 1
        e = s
        while e < len(pref_after) and e < len(full_ids) and pref_after[e] == full_ids[e]:
            e += 1
        for pos in range(s, e):
            mask[pos] = 1
    return list(full_ids), mask


class SingleTapDataset:
    """Compact single-tap (`tap3.bf16`) dataset supporting comma-separated `shard_dir[:rep]` specs."""

    def __init__(self, shard_spec: str, hidden_size: int, split: str = "train", val_mod: int = 20):
        self.hidden_size = hidden_size
        self.shards: list[tuple[np.memmap, np.memmap, np.memmap | None]] = []
        self.items: list[tuple[int, int, int, str]] = []
        for spec in [x.strip() for x in shard_spec.split(",") if x.strip()]:
            if ":" in spec:
                path_s, rep_s = spec.rsplit(":", 1)
                rep = int(rep_s) if split == "train" else 1
            else:
                path_s, rep = spec, 1
            sd = Path(path_s)
            toks = np.memmap(sd / "tokens.i32", dtype=np.int32, mode="r")
            taps = np.memmap(sd / "tap3.bf16", dtype=np.uint16, mode="r", shape=(len(toks), hidden_size))
            mask_p = sd / "loss_mask.u8"
            mask = np.memmap(mask_p, dtype=np.uint8, mode="r") if mask_p.exists() else None
            s_idx = len(self.shards)
            self.shards.append((toks, taps, mask))
            with open(sd / "index.jsonl") as f:
                for i, line in enumerate(f):
                    is_val = (i % val_mod) == 0
                    if (split == "val" and not is_val) or (split == "train" and is_val):
                        continue
                    r = json.loads(line)
                    off, ln = int(r["offset"]), int(r["len"])
                    rid = str(r.get("id", f"{sd.name}_{i}"))
                    for _ in range(rep):
                        self.items.append((s_idx, off, ln, rid))

    def __len__(self) -> int:
        return len(self.items)

    def get(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        s_idx, off, ln, rid = self.items[idx]
        toks_mm, taps_mm, mask_mm = self.shards[s_idx]
        ids = torch.from_numpy(np.array(toks_mm[off : off + ln], copy=True)).long()
        tap3 = torch.from_numpy(np.array(taps_mm[off : off + ln], copy=True)).view(torch.bfloat16)
        if mask_mm is not None:
            lmask = torch.from_numpy(np.array(mask_mm[off : off + ln], copy=True)).float()
        else:
            lmask = torch.zeros(ln, dtype=torch.float32)
        return ids, tap3, lmask, rid


class PrefixTapDataset:
    """Multi-tap (`taps.bf16`, `num_taps * H`) prefix dataset for long-context distillation."""

    def __init__(
        self,
        taps_root: str | Path,
        shard_names: list[str],
        hidden_size: int,
        tap_slot: int = 3,
        num_taps: int = 4,
        max_seq_len: int = 16384,
        min_seq_len: int = 512,
    ):
        self.hidden_size = hidden_size
        self.tap_slot = tap_slot
        self.shards: list[tuple[np.memmap, np.memmap, np.memmap | None]] = []
        self.items: list[tuple[int, int, int, str]] = []
        root = Path(taps_root)
        for name in shard_names:
            sd = root / name
            toks = np.memmap(sd / "tokens.i32", dtype=np.int32, mode="r")
            taps = np.memmap(sd / "taps.bf16", dtype=np.uint16, mode="r", shape=(len(toks), num_taps * hidden_size))
            mask_p = sd / "loss_mask.u8"
            mask = np.memmap(mask_p, dtype=np.uint8, mode="r") if mask_p.exists() else None
            s_idx = len(self.shards)
            self.shards.append((toks, taps, mask))
            with open(sd / "index.jsonl") as f:
                for i, line in enumerate(f):
                    r = json.loads(line)
                    off, ln = int(r["offset"]), int(r["len"])
                    eff = min(ln, max_seq_len)
                    if eff >= min_seq_len:
                        self.items.append((s_idx, off, eff, str(r.get("id", f"{name}_{i}"))))

    def __len__(self) -> int:
        return len(self.items)

    def get(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        s_idx, off, eff, rid = self.items[idx]
        toks_mm, taps_mm, mask_mm = self.shards[s_idx]
        h0 = self.tap_slot * self.hidden_size
        h1 = h0 + self.hidden_size
        ids = torch.from_numpy(np.array(toks_mm[off : off + eff], copy=True)).long()
        tap = torch.from_numpy(np.array(taps_mm[off : off + eff, h0:h1], copy=True)).view(torch.bfloat16)
        if mask_mm is not None:
            lmask = torch.from_numpy(np.array(mask_mm[off : off + eff], copy=True)).float()
        else:
            lmask = torch.zeros(eff, dtype=torch.float32)
        return ids, tap, lmask, rid


@torch.no_grad()
def tap_jsonl_with_teacher(
    model: torch.nn.Module,
    tokenizer: Any,
    raw_paths: list[str | Path],
    out_dir: str | Path,
    max_len: int = 4096,
) -> dict[str, Any]:
    """Extract teacher final hidden states (`tap3.bf16`) + exact assistant `loss_mask.u8` from JSONL trajectories."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    base = getattr(getattr(model, "model", model), "language_model", getattr(model, "model", model))
    hidden_size = int(base.config.hidden_size)

    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    for rp in raw_paths:
        with open(rp) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if "messages" in r:
                    msgs = r["messages"]
                    if not msgs or msgs[-1].get("role") != "assistant" or not (msgs[-1].get("content") or "").strip():
                        continue
                    key = "\n---\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
                else:
                    if not (r.get("content") or "").strip():
                        continue
                    key = str(r["prompt"])
                    msgs = [
                        {"role": "user", "content": r["prompt"]},
                        {"role": "assistant", "content": r["content"]},
                    ]
                    if r.get("reasoning"):
                        msgs[-1]["reasoning_content"] = r["reasoning"]
                if key in seen:
                    continue
                seen.add(key)
                f_ids, f_mask = tokenize_with_assistant_mask(tokenizer, msgs)
                comp_len = sum(f_mask)
                if comp_len < 12 or len(f_ids) > max_len:
                    continue
                records.append({
                    "id": r.get("id", f"rec_{len(records):05d}"),
                    "cat": r.get("cat", "unknown"),
                    "ids": f_ids,
                    "mask": f_mask,
                    "prompt_len": len(f_ids) - comp_len,
                    "comp_len": comp_len,
                })

    n_tot = sum(len(x["ids"]) for x in records)
    toks_mm = np.memmap(out_p / "tokens.i32", dtype=np.int32, mode="w+", shape=(n_tot,))
    mask_mm = np.memmap(out_p / "loss_mask.u8", dtype=np.uint8, mode="w+", shape=(n_tot,))
    tap_mm = np.memmap(out_p / "tap3.bf16", dtype=np.uint16, mode="w+", shape=(n_tot, hidden_size))

    off = 0
    t0 = time.perf_counter()
    with open(out_p / "index.jsonl", "w") as fidx:
        for i, rec in enumerate(records):
            ids = rec["ids"]
            L = len(ids)
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            pos = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
            h = base(input_ids=inp, position_ids=pos, use_cache=False).last_hidden_state[0].to(torch.bfloat16)
            toks_mm[off : off + L] = np.asarray(ids, dtype=np.int32)
            mask_mm[off : off + L] = np.asarray(rec["mask"], dtype=np.uint8)
            tap_mm[off : off + L] = h.view(torch.uint16).cpu().numpy()
            fidx.write(json.dumps({
                "id": rec["id"],
                "cat": rec["cat"],
                "offset": off,
                "len": L,
                "prompt_len": rec["prompt_len"],
                "comp_len": rec["comp_len"],
            }) + "\n")
            off += L
    toks_mm.flush()
    mask_mm.flush()
    tap_mm.flush()
    return {"seqs": len(records), "tokens": n_tot, "elapsed_s": round(time.perf_counter() - t0, 2), "out_dir": str(out_p)}
