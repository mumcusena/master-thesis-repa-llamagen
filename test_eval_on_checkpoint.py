"""
test_eval_on_checkpoint.py

Standalone sanity-check.  Loads a baseline checkpoint, generates an image
grid, and (optionally) computes tracking FID.  No training, no wandb.

Run this BEFORE touching train.py to confirm:
  1. The VQ decoder loads correctly.
  2. Sampling produces valid token grids (not all zeros, not NaN).
  3. The decoder turns those tokens into recognizable images.
  4. clean-fid runs end-to-end without errors.

Usage from the LlamaGen repo root:
    python test_eval_on_checkpoint.py \
        --ckpt checkpoints/baseline-bs32-100k/ckpt_00100000.pt \
        --vq-ckpt pretrained_models/vq_ds16_c2i.pt \
        --out-dir eval_outputs/sanity \
        --fid-samples 0          # skip FID for the first test
        # later, run again with --fid-samples 200 to test the FID path

If --fid-samples > 0, also computes FID using clean-fid's built-in
ImageNet statistics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

# These imports assume you put eval_during_training.py in the same directory
# as this script (or somewhere on PYTHONPATH).
from eval_during_training import (
    evaluate_samples,
    evaluate_fid_tracking,
    load_vq_model,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="Path to a model checkpoint .pt")
    p.add_argument("--vq-ckpt", required=True, help="Path to vq_ds16_c2i.pt")
    p.add_argument("--config", default="config.yaml",
                   help="Path to your training config (for model variant info)")
    p.add_argument("--out-dir", default="eval_outputs/sanity",
                   help="Where to write the grid and FID samples")
    p.add_argument("--cfg-scale", type=float, default=4.0,
                   help="Classifier-free guidance scale for sample grid")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fid-samples", type=int, default=0,
                   help="If > 0, also compute FID on this many samples. "
                        "Use 200 for a fast smoke test (~5 min), 1000 for "
                        "tracking-FID quality (~25 min on Pascal).")
    p.add_argument("--fid-cfg-scale", type=float, default=1.5,
                   help="CFG scale for FID samples.  Convention is to use a "
                        "lower value for FID (1.5-2.0) than for visual grids "
                        "(4.0) -- FID benefits from more diversity.")
    p.add_argument("--fid-stats-name", default="imagenet256_val10k",
                   help="Custom clean-fid stats name to compare against.  "
                        "Must be precomputed via precompute_fid_stats.py.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--classes", type=int, nargs="+",
                   default=[207, 360, 387, 933, 980, 250, 417, 33],
                   help="Class ids for the sample grid. Defaults: golden "
                        "retriever, lemur, lesser panda, cheeseburger, "
                        "volcano, husky, balloon, loggerhead turtle.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    # ------------------------------------------------------------------
    # Load training config for model variant / vocab / seq_len
    # ------------------------------------------------------------------
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    variant = cfg["model"]["variant"]              # "GPT-B"
    vocab_size = cfg["model"]["vocab_size"]         # 16384
    num_classes = cfg["model"]["num_classes"]       # 1000
    seq_len = cfg["data"]["seq_len"]                # 256

    # ------------------------------------------------------------------
    # Load LlamaGen GPT model
    # ------------------------------------------------------------------
    print(f"[test] loading {variant} from {args.ckpt}")
    from autoregressive.models.gpt import GPT_models
    model = GPT_models[variant](
        vocab_size=vocab_size,
        block_size=seq_len,
        num_classes=num_classes,
        cls_token_num=cfg["model"]["cls_token_num"],
        model_type="c2i",
    )
    state = torch.load(args.ckpt, map_location="cpu")
    # train.py saves {"model": state_dict, "optimizer": ..., "step": ...}
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    # Strip "module." prefix in case the checkpoint was saved from DDP.
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[test] WARN: {len(missing)} missing keys, e.g. {missing[:3]}")
    if unexpected:
        print(f"[test] WARN: {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
    model = model.to(device)
    model.eval()
    print(f"[test] model on {device}, {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

    # ------------------------------------------------------------------
    # Load VQ decoder
    # ------------------------------------------------------------------
    print(f"[test] loading VQ decoder from {args.vq_ckpt}")
    vq = load_vq_model(args.vq_ckpt, device=device)
    print("[test] VQ decoder loaded")

    # ------------------------------------------------------------------
    # Sample grid
    # ------------------------------------------------------------------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[test] generating sample grid for classes {args.classes}")
    grid_path = evaluate_samples(
        model, vq,
        step=0,
        class_ids=args.classes,
        out_dir=out_dir,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
        device=device,
        wandb_run=None,
    )
    print(f"[test] wrote {grid_path}")

    # ------------------------------------------------------------------
    # Tracking FID (optional)
    # ------------------------------------------------------------------
    if args.fid_samples > 0:
        print(f"[test] computing tracking FID on {args.fid_samples} samples "
              f"(this takes ~{args.fid_samples * 1.5 / 60:.0f} min on Pascal)")
        fid_score = evaluate_fid_tracking(
            model, vq,
            step=0,
            n_samples=args.fid_samples,
            ref_npz_path=None,  # not used in current impl
            out_dir=out_dir,
            cfg_scale=args.fid_cfg_scale,
            seed=args.seed + 1,
            device=device,
            num_classes=num_classes,
            wandb_run=None,
            custom_stats_name=args.fid_stats_name,
        )
        if fid_score is not None:
            print(f"[test] FID-{args.fid_samples}: {fid_score:.3f}")
        else:
            print("[test] FID computation failed (see warning above)")
    else:
        print("[test] skipping FID (use --fid-samples N to enable)")


if __name__ == "__main__":
    main()