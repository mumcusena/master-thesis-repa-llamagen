"""
make_pair_grid.py

Small qualitative comparison: generate N images of a single ImageNet class
from two checkpoints and lay them out side by side.

Layout: rows = runs, columns = samples. Same seed for both runs, so the two
rows are directly comparable.

Usage (in the `repa` env, one free GPU):
    CUDA_VISIBLE_DEVICES=0 python make_pair_grid.py \
        --vq-ckpt pretrained_models/vq_ds16_c2i.pt \
        --config config.yaml \
        --class-id 207 --class-name "golden retriever" \
        --n 2 \
        --out /export/scratch/ra94len/samples/pair_207.png \
        --cfg-scale 4.0 --seed 0
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from eval_during_training import decode_tokens_to_images, load_vq_model
from sample_tokens_cached import sample_tokens_cached
from autoregressive.models.gpt import GPT_models


CK = "/export/scratch/ra94len/llamagen_checkpoints"
RUNS = {
    "baseline":       f"{CK}/baseline-bs32-200k/ckpt_00200000.pt",
    "diagonal \u03bb2": f"{CK}/repa-diagonal-l8-lam2.0-bs32-200k/ckpt_00200000.pt",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vq-ckpt", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--class-id", type=int, required=True,
                   help="ImageNet class index (0-999).")
    p.add_argument("--class-name", default=None,
                   help="Human-readable class name, used in the figure title.")
    p.add_argument("--n", type=int, default=2,
                   help="Number of samples per run.")
    p.add_argument("--cfg-scale", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cell", type=int, default=256)
    p.add_argument("--font-scale", type=float, default=1.6)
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


def load_fonts(font_px):
    candidates = [
        ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for reg, bold in candidates:
        try:
            return (ImageFont.truetype(reg, font_px),
                    ImageFont.truetype(bold, font_px))
        except Exception:
            continue
    print("[pair] WARNING: no TrueType font found; bitmap fallback ignores size.")
    f = ImageFont.load_default()
    return f, f


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["data"]["seq_len"]

    runs = {k: v for k, v in RUNS.items() if os.path.exists(v)}
    missing = [k for k in RUNS if k not in runs]
    if missing:
        raise SystemExit(f"[pair] missing checkpoints: {missing}")
    print(f"[pair] runs: {list(runs)}")

    vq = load_vq_model(args.vq_ckpt, device=device)

    # same class repeated n times; identical seed per run
    class_ids = [args.class_id] * args.n

    images = {}
    for label, ckpt in runs.items():
        print(f"[pair] generating for run: {label}")
        model = load_gpt(ckpt, cfg, device)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        cls_tensor = torch.tensor(class_ids, dtype=torch.long, device=device)
        tokens = sample_tokens_cached(
            model, cls_tensor,
            seq_len=seq_len,
            cfg_scale=args.cfg_scale,
            cfg_interval=-1, temperature=1.0, top_k=0, top_p=1.0,
            device=device,
        )
        imgs = decode_tokens_to_images(vq, tokens, device=device)
        imgs = (imgs.clamp(0, 1) * 255).round().to(torch.uint8)
        images[label] = imgs.permute(0, 2, 3, 1).cpu().numpy()
        del model
        torch.cuda.empty_cache()

    # ---- compose ----
    cell = args.cell
    font_px = max(11, int(round(cell * 0.115 * args.font_scale)))
    row_label_w = int(font_px * 9.5)
    pad = max(4, cell // 40)
    n_rows, n_cols = len(runs), args.n

    grid_w = row_label_w + n_cols * (cell + pad) + pad
    grid_h = n_rows * (cell + pad) + pad
    canvas = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font, font_b = load_fonts(font_px)
    print(f"[pair] cell={cell}px, font={font_px}px")

    for i, label in enumerate(runs):
        y = i * (cell + pad) + pad
        draw.text((4, y + cell // 2 - font_px // 2), label,
                  fill=(20, 20, 20), font=font_b)
        for j in range(n_cols):
            x = row_label_w + j * (cell + pad) + pad
            im = Image.fromarray(images[label][j])
            if cell != im.size[0]:
                im = im.resize((cell, cell), Image.LANCZOS)
            canvas.paste(im, (x, y))

    canvas.save(out_path)
    name = args.class_name or f"class {args.class_id}"
    print(f"[pair] wrote {out_path}  ({name}, {n_rows} runs x {n_cols} samples)")


if __name__ == "__main__":
    main()