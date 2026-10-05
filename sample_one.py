"""
sample_one.py

Generate a single 256x256 image from one checkpoint for one ImageNet class.
No labels, no borders, no composition — just the plain image.

Usage (in the `repa` env, one free GPU):
    CUDA_VISIBLE_DEVICES=0 python sample_one.py \
        --ckpt /export/scratch/ra94len/llamagen_checkpoints/baseline-bs32-200k/ckpt_00200000.pt \
        --vq-ckpt pretrained_models/vq_ds16_c2i.pt \
        --config config.yaml \
        --class-id 207 \
        --out /export/scratch/ra94len/samples/baseline_207.png \
        --cfg-scale 4.0 --seed 0

Use the same --seed and --class-id across checkpoints so the images are
directly comparable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from PIL import Image

from eval_during_training import decode_tokens_to_images, load_vq_model
from sample_tokens_cached import sample_tokens_cached
from autoregressive.models.gpt import GPT_models


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True,
                   help="Path to the GPT checkpoint to sample from.")
    p.add_argument("--vq-ckpt", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--class-id", type=int, required=True,
                   help="ImageNet class index (0-999).")
    p.add_argument("--out", required=True,
                   help="Output PNG path.")
    p.add_argument("--cfg-scale", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_gpt(ckpt_path, cfg, device):
    mcfg = cfg["model"]
    model = GPT_models[mcfg["variant"]](
        vocab_size=mcfg["vocab_size"],
        block_size=cfg["data"]["seq_len"],
        num_classes=mcfg["num_classes"],
        cls_token_num=mcfg["cls_token_num"],
        model_type="c2i",
    )
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def main():
    args = parse_args()
    device = torch.device(args.device)

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        raise SystemExit(f"[sample] checkpoint not found: {ckpt}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["data"]["seq_len"]

    vq = load_vq_model(args.vq_ckpt, device=device)
    model = load_gpt(ckpt, cfg, device)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cls_tensor = torch.tensor([args.class_id], dtype=torch.long, device=device)
    tokens = sample_tokens_cached(
        model, cls_tensor,
        seq_len=seq_len,
        cfg_scale=args.cfg_scale,
        cfg_interval=-1, temperature=1.0, top_k=0, top_p=1.0,
        device=device,
    )

    imgs = decode_tokens_to_images(vq, tokens, device=device)   # (1,3,256,256) in [0,1]
    arr = (imgs[0].clamp(0, 1) * 255).round().to(torch.uint8)
    arr = arr.permute(1, 2, 0).cpu().numpy()                    # (256,256,3)

    Image.fromarray(arr).save(out_path)
    print(f"[sample] wrote {out_path}  "
          f"(class {args.class_id}, seed {args.seed}, cfg {args.cfg_scale})")


if __name__ == "__main__":
    main()