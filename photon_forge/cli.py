"""Unified `photon-forge` command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def _cmd_soup(args: argparse.Namespace) -> int:
    from photon_forge.lora import scale_lora_tiers, soup_lora_checkpoints

    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    weights = [float(x) for x in args.weights.split(",")] if args.weights else None
    out = soup_lora_checkpoints(ckpts, weights=weights, desc=args.desc) if len(ckpts) > 1 else dict(ckpts[0])
    if args.core_mul != 1.0 or args.coda_mul != 1.0:
        out = scale_lora_tiers(out, coda_start_layer=args.coda_start, core_mul=args.core_mul, coda_mul=args.coda_mul)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"[SOUP] Saved {args.out}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from photon_forge.export.overlay import export_photon_overlay, verify_overlay_dir

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    split = (args.prelude_end, args.coda_start) if (args.prelude_end is not None and args.coda_start is not None) else None
    export_photon_overlay(
        ckpt,
        args.out_dir,
        schema=args.schema,
        lora_quant=args.lora_quant,
        split_layers=split,
    )
    rep = verify_overlay_dir(args.out_dir)
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_verify_overlay(args: argparse.Namespace) -> int:
    from photon_forge.export.overlay import verify_overlay_dir

    rep = verify_overlay_dir(args.overlay_dir)
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_merge_bf16(args: argparse.Namespace) -> int:
    from transformers import AutoModelForCausalLM
    from photon_forge.export.merge_bf16 import merge_checkpoint_to_hf_bf16

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=args.trust_remote_code,
    )
    rep = merge_checkpoint_to_hf_bf16(
        model,
        ckpt,
        base_model_dir=args.base_model,
        out_hf_dir=args.out_hf_dir,
        companion_overlay_dir=args.companion_overlay_dir,
        keep_nonlinear_x=not args.drop_nonlinear_x,
    )
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from photon_forge.eval.live_suite import run_live_suite

    run_live_suite(
        url=args.url,
        model=args.model,
        tag=args.tag,
        needle_lens=[int(x) for x in args.needle_lens.split(",") if x.strip()],
        out_path=args.out,
    )
    return 0


def _cmd_gen_code(args: argparse.Namespace) -> int:
    from photon_forge.data.code_gen import run_code_generation

    run_code_generation(
        urls=[u.strip() for u in args.urls.split(",") if u.strip()],
        model=args.model,
        out_path=args.out,
        workers=args.workers,
        max_tokens=args.max_tokens,
        max_keep_tokens=args.max_keep_tokens,
        seed=args.seed,
        temperature=args.temp,
    )
    return 0


def _cmd_wise_blend(args: argparse.Namespace) -> int:
    from photon_forge.wise_ft import wise_blend_safetensors

    rep = wise_blend_safetensors(
        base_dir=args.base_dir,
        finetuned_dir=args.finetuned_dir,
        out_dir=args.out_dir,
        alpha=args.alpha,
        weights_name=args.weights_name,
        block_size=args.block_size,
        dtype=args.dtype,
    )
    print(json.dumps(rep, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="photon-forge", description="Causal hierarchical PHOTON retrofit toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_soup = sub.add_parser("soup", help="SWA average and/or 2-tier Core/Coda scale PHOTON LoRA checkpoints")
    p_soup.add_argument("--ckpts", nargs="+", required=True)
    p_soup.add_argument("--weights", default=None, help="Comma-separated weights (default uniform)")
    p_soup.add_argument("--core-mul", type=float, default=1.0)
    p_soup.add_argument("--coda-mul", type=float, default=1.0)
    p_soup.add_argument("--coda-start", type=int, default=18)
    p_soup.add_argument("--desc", default="swa_lora")
    p_soup.add_argument("--out", required=True)
    p_soup.set_defaults(func=_cmd_soup)

    p_exp = sub.add_parser("export", help="Export verified photon_overlay.safetensors + photon_config.json")
    p_exp.add_argument("--ckpt", required=True)
    p_exp.add_argument("--out-dir", required=True)
    p_exp.add_argument("--schema", choices=["photon_v1", "track2_looped_core_photon"], default="photon_v1")
    p_exp.add_argument("--lora-quant", choices=["bf16", "int8_rowwise"], default="bf16")
    p_exp.add_argument("--prelude-end", type=int, default=None)
    p_exp.add_argument("--coda-start", type=int, default=None)
    p_exp.set_defaults(func=_cmd_export)

    p_ver = sub.add_parser("verify-overlay", help="Verify SHA-256 and finite values of an exported overlay dir")
    p_ver.add_argument("overlay_dir")
    p_ver.set_defaults(func=_cmd_verify_overlay)

    p_mrg = sub.add_parser("merge-bf16", help="Merge adapted backbone + linear LoRA into a clean HF BF16 model for FITQ/FP8")
    p_mrg.add_argument("--base-model", required=True)
    p_mrg.add_argument("--ckpt", required=True)
    p_mrg.add_argument("--out-hf-dir", required=True)
    p_mrg.add_argument("--companion-overlay-dir", default=None)
    p_mrg.add_argument("--drop-nonlinear-x", action="store_true")
    p_mrg.add_argument("--trust-remote-code", action="store_true")
    p_mrg.set_defaults(func=_cmd_merge_bf16)

    p_ev = sub.add_parser("eval", help="Run 34-test live OpenAI-compatible eval suite (math/code/tool/4K-232K needle)")
    p_ev.add_argument("--url", required=True)
    p_ev.add_argument("--model", default="default")
    p_ev.add_argument("--tag", required=True)
    p_ev.add_argument("--needle-lens", default="4096,16384,32768,65536,131072,240000")
    p_ev.add_argument("--out", required=True)
    p_ev.set_defaults(func=_cmd_eval)

    p_gc = sub.add_parser("gen-code", help="Generate execution-verified strictly eval-disjoint Python trajectories")
    p_gc.add_argument("--urls", required=True)
    p_gc.add_argument("--model", default="default")
    p_gc.add_argument("--workers", type=int, default=24)
    p_gc.add_argument("--max-tokens", type=int, default=1600)
    p_gc.add_argument("--max-keep-tokens", type=int, default=1300)
    p_gc.add_argument("--seed", type=int, default=20261209)
    p_gc.add_argument("--temp", type=float, default=0.35)
    p_gc.add_argument("--out", required=True)
    p_gc.set_defaults(func=_cmd_gen_code)

    p_wb = sub.add_parser("wise-blend", help="WiSE-FT weight-space blend of two safetensors drafters (alpha*ft + (1-alpha)*base)")
    p_wb.add_argument("--base-dir", required=True)
    p_wb.add_argument("--finetuned-dir", required=True)
    p_wb.add_argument("--out-dir", required=True)
    p_wb.add_argument("--alpha", type=float, default=0.70)
    p_wb.add_argument("--weights-name", default="model.safetensors")
    p_wb.add_argument("--block-size", type=int, default=None)
    p_wb.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p_wb.set_defaults(func=_cmd_wise_blend)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
