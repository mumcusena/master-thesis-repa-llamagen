"""
generate_50k_samples.py

Generate a large batch of class-conditional samples from a trained LlamaGen
checkpoint and save them as a single .npz file in the format expected by
OpenAI's ADM evaluator (evaluations/c2i/evaluator.py).

This is for the THESIS-HEADLINE FID number. Unlike the in-training tracking
FID (1000 samples, clean-fid), this produces 50,000 samples and is meant to
be scored with the ADM evaluator against VIRTUAL_imagenet256_labeled.npz, so
the number is directly comparable to the LlamaGen / DiT / REPA papers.

The ADM evaluator expects an .npz with:
    - key "arr_0": uint8 array of shape (N, H, W, 3), pixel values 0-255
    - (optionally key "label_arr" / "arr_1" for labels; not required for FID)

Usage (in the `repa` env, on a free GPU, inside tmux):
    CUDA_VISIBLE_DEVICES=0 python generate_50k_samples.py \
        --ckpt checkpoints/baseline-bs32-100k/ckpt_00100000.pt \
        --vq-ckpt pretrained_models/vq_ds16_c2i.pt \
        --config config.yaml \
        --out samples/baseline_100k_cfg2.0_50k.npz \
        --num-samples 50000 \
        --cfg-scale 2.0 \
        --batch-size 8 \
        --seed 0

NOTE on runtime: at ~1.5 s/sample (no KV-cache, Pascal), 50k samples is
~20-25 h. Run it in tmux. Progress is checkpointed every --save-every
samples so a crash doesn't lose everything (see resume logic).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from eval_during_training import (
    decode_tokens_to_images,
    load_vq_model,
)
from sample_tokens_cached import sample_tokens_cached


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="Path to GPT checkpoint .pt")
    p.add_argument("--vq-ckpt", required=True, help="Path to vq_ds16_c2i.pt")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", required=True, help="Output .npz path")
    p.add_argument("--num-samples", type=int, default=50000)
    p.add_argument("--cfg-scale", type=float, default=2.0,
                   help="LlamaGen GPT-B documented default is 2.0")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-classes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=2000,
                   help="Checkpoint partial progress every N samples so a "
                        "crash doesn't lose the whole run.")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Per-sample class labels: 50 per class for 50k over 1000 classes, evenly.
    # We tile [0,1,...,999] ceil(N/1000) times then truncate to N. This gives
    # a balanced label distribution matching the reference set.
    labels = np.tile(np.arange(args.num_classes),
                     int(np.ceil(args.num_samples / args.num_classes)))
    labels = labels[: args.num_samples].astype(np.int64)
    # Deterministic shuffle so batches mix classes (keeps per-batch CFG stable).
    rng = np.random.RandomState(args.seed)
    rng.shuffle(labels)

    # ---- resume support -------------------------------------------------
    # If a partial .npy buffer exists, resume from where we left off.
    buffer_path = out_path.with_suffix(".partial.npy")
    start = 0
    images_buffer = np.zeros((args.num_samples, 256, 256, 3), dtype=np.uint8)
    if buffer_path.exists():
        prev = np.load(buffer_path, allow_pickle=True).item()
        start = prev["count"]
        images_buffer[:start] = prev["images"][:start]
        print(f"[gen] resuming from sample {start}")

    # ---- load models ----------------------------------------------------
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    mcfg = cfg["model"]

    from autoregressive.models.gpt import GPT_models
    model = GPT_models[mcfg["variant"]](
        vocab_size=mcfg["vocab_size"],
        block_size=cfg["data"]["seq_len"],
        num_classes=mcfg["num_classes"],
        cls_token_num=mcfg["cls_token_num"],
        model_type="c2i",
    )
    state = torch.load(args.ckpt, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    print(f"[gen] loaded GPT from {args.ckpt}")

    vq = load_vq_model(args.vq_ckpt, device=device)
    print(f"[gen] loaded VQ decoder")

    # ---- generation loop ------------------------------------------------
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    n = args.num_samples
    bs = args.batch_size
    last_save = start
    for i in range(start, n, bs):
        chunk = labels[i : i + bs]
        class_ids = torch.tensor(chunk, dtype=torch.long, device=device)
        tokens = sample_tokens_cached(
            model, class_ids,
            seq_len=cfg["data"]["seq_len"],
            cfg_scale=args.cfg_scale,
            cfg_interval=-1,            # CFG every step, matches paper
            temperature=1.0,
            top_k=0,                   # no truncation (paper default)
            top_p=1.0,
            device=device,
        )
        imgs = decode_tokens_to_images(vq, tokens, device=device)  # (b,3,256,256) in [0,1]
        imgs = (imgs.clamp(0, 1) * 255).round().to(torch.uint8)
        imgs = imgs.permute(0, 2, 3, 1).cpu().numpy()  # (b,256,256,3) HWC
        images_buffer[i : i + imgs.shape[0]] = imgs

        done = min(i + bs, n)
        if done - last_save >= args.save_every or done == n:
            np.save(buffer_path, {"images": images_buffer, "count": done},
                    allow_pickle=True)
            last_save = done
            pct = 100.0 * done / n
            print(f"[gen] {done}/{n}  ({pct:.1f}%)  saved partial", flush=True)

    # ---- write final npz in ADM format ----------------------------------
    # ADM evaluator reads arr_0 as the image array.
    np.savez(out_path, arr_0=images_buffer, label_arr=labels)
    print(f"[gen] wrote {out_path}  shape={images_buffer.shape} dtype=uint8")

    # Clean up the partial buffer.
    if buffer_path.exists():
        buffer_path.unlink()
        print(f"[gen] removed partial buffer")


if __name__ == "__main__":
    main()