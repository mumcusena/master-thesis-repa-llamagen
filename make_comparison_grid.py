"""
make_comparison_grid.py

Qualitative comparison across training runs: generate the SAME fixed classes
with the SAME seed from each run's final checkpoint, using the validated
cached sampler, and arrange them into one labeled figure.

Layout: rows = classes, columns = runs. Scanning across a row shows how each
run renders the same class -> direct apples-to-apples visual comparison.

Usage (in the `repa` env, one free GPU):
    CUDA_VISIBLE_DEVICES=0 python make_comparison_grid.py \
        --vq-ckpt pretrained_models/vq_ds16_c2i.pt \
        --config config.yaml \
        --out /export/scratch/ra94len/samples/comparison_grid.png \
        --cfg-scale 4.0 --seed 0 --cell 256 --font-scale 1.6

Runs are listed in the RUNS dict below (label -> checkpoint path). Edit that
to add/remove runs. Only runs whose checkpoint exists are included, so you can
run this before every checkpoint is present.

Notes:
  - cfg=4.0 by default: sharper, more presentable images for visual inspection
    (FID uses 2.0 for diversity; visual grids look better at higher cfg).
  - Same seed + same classes for every run => differences are due to the model,
    not the sampling noise.
  - Label size scales with --cell and --font-scale, so labels stay legible
    after the figure is downscaled to the text width of the document.
  - One image per (class, run) cell. Bump --per-class for more columns per run
    if you want to see intra-class variety (keeps the same seed base).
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


# --------------------------------------------------------------------------
# Runs to compare: label -> final checkpoint path.
# Edit freely. Missing checkpoints are skipped with a warning.
# --------------------------------------------------------------------------
CK = "/export/scratch/ra94len/llamagen_checkpoints"
RUNS = {
    "baseline":        f"{CK}/baseline-bs32-200k/ckpt_00200000.pt",
    "diagonal \u03bb2":     f"{CK}/repa-diagonal-l8-lam2.0-bs32-200k/ckpt_00200000.pt",
    "diagonal \u03bb4":     f"{CK}/repa-diagonal-l8-lam4.0-bs32-200k/ckpt_00200000.pt",
    "prefix \u03bb0.5":     f"{CK}/repa-prefix-l8-lam0.5-bs32-200k/ckpt_00200000.pt",
    "prefix \u03bb2":       f"{CK}/repa-prefix-l8-lam2.0-bs32-200k/ckpt_00200000.pt",
    "prefix \u03bb2 s1":    f"{CK}/repa-prefix-l8-lam2.0-bs32-200k-seed1/ckpt_00200000.pt",
    "full \u03bb0.5":       f"{CK}/repa-full-l8-lam0.5-bs32-200k/ckpt_00200000.pt",
    "full \u03bb2":         f"{CK}/repa-full-l8-lam2.0-bs32-200k/ckpt_00200000.pt",
    "full \u03bb4":         f"{CK}/repa-full-l8-lam4.0-bs32-200k/ckpt_00200000.pt",
}

# Fixed ImageNet class ids (a varied, recognizable spread) + human labels.
CLASSES = [
    (207, "golden retriever"),
    (933, "cheeseburger"),
    (980, "volcano"),
    (388, "giant panda"),
    (417, "balloon"),
    (279, "Arctic fox"),
    (985, "daisy"),
    (992, "agaric"),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vq-ckpt", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--cfg-scale", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cell", type=int, default=192,
                   help="Rendered pixel size of each image cell (images are "
                        "256x256; use 256 to avoid downscaling them).")
    p.add_argument("--font-scale", type=float, default=1.0,
                   help="Multiplier on label font size. Raise if labels are "
                        "hard to read once the figure is scaled into the "
                        "document.")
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
    """Return (regular, bold) fonts at font_px, or the bitmap fallback."""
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
    print("[grid] WARNING: no TrueType font found; falling back to the bitmap "
          "font, whose size is FIXED and will ignore --font-scale.")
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

    # keep only runs whose checkpoint exists
    runs = {k: v for k, v in RUNS.items() if os.path.exists(v)}
    missing = [k for k in RUNS if k not in runs]
    if missing:
        print(f"[grid] skipping missing checkpoints: {missing}")
    if not runs:
        raise SystemExit("[grid] no checkpoints found — check RUNS paths")
    print(f"[grid] including {len(runs)} runs: {list(runs)}")

    vq = load_vq_model(args.vq_ckpt, device=device)

    class_ids = [c for c, _ in CLASSES]
    n_rows = len(CLASSES)      # classes
    n_cols = len(runs)         # runs

    # Generate: for each run, sample all classes at once (same seed each time).
    # images[run_label] -> uint8 array (n_rows, 256, 256, 3)
    images = {}
    for label, ckpt in runs.items():
        print(f"[grid] generating for run: {label}")
        model = load_gpt(ckpt, cfg, device)
        # reseed identically before each run so class c gets the same noise draw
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
        imgs = decode_tokens_to_images(vq, tokens, device=device)  # (n,3,256,256) in [0,1]
        imgs = (imgs.clamp(0, 1) * 255).round().to(torch.uint8)
        imgs = imgs.permute(0, 2, 3, 1).cpu().numpy()              # (n,256,256,3)
        images[label] = imgs
        del model
        torch.cuda.empty_cache()

    # ---- compose the labeled grid with PIL ----
    cell = args.cell
    # Fonts scale with the cell so labels stay legible when the whole figure
    # is downscaled to the text width of the document.
    font_px = max(11, int(round(cell * 0.115 * args.font_scale)))
    label_h = int(font_px * 2.2)          # column header height
    row_label_w = int(font_px * 9.5)      # row label (class name) width
    pad = max(4, cell // 40)
    print(f"[grid] cell={cell}px, font={font_px}px")

    grid_w = row_label_w + n_cols * (cell + pad) + pad
    grid_h = label_h + n_rows * (cell + pad) + pad
    canvas = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    font, font_b = load_fonts(font_px)

    # column headers (run labels), centred over each column
    for j, label in enumerate(runs):
        x = row_label_w + j * (cell + pad) + pad
        try:
            w = draw.textlength(label, font=font_b)
        except Exception:
            w = 0
        draw.text((x + max(0, (cell - w) / 2), (label_h - font_px) / 2 - 2),
                  label, fill=(20, 20, 20), font=font_b)

    # rows
    run_labels = list(runs)
    for i, (cid, cname) in enumerate(CLASSES):
        y = label_h + i * (cell + pad) + pad
        # row label (class name), vertically centered
        draw.text((4, y + cell // 2 - font_px // 2), cname,
                  fill=(40, 40, 40), font=font)
        for j, label in enumerate(run_labels):
            x = row_label_w + j * (cell + pad) + pad
            arr = images[label][i]                 # (256,256,3) uint8
            im = Image.fromarray(arr)
            if cell != im.size[0]:
                im = im.resize((cell, cell), Image.LANCZOS)
            canvas.paste(im, (x, y))

    canvas.save(out_path)
    print(f"[grid] wrote {out_path}  ({grid_w}x{grid_h}, "
          f"{n_rows} classes x {n_cols} runs)")


if __name__ == "__main__":
    main()