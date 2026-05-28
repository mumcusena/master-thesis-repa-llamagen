"""
eval_during_training.py

Periodic in-training evaluation for the REPA-on-LlamaGen project.

Two things happen here:

1.  Sample-grid generation.  Given a fixed list of class IDs and a fixed seed,
    generate one image per class, decode through the VQ tokenizer, and save
    a grid image to disk + log to wandb.  Cheap (seconds), runs frequently.

2.  Tracking FID.  Generate N samples spread across all 1000 ImageNet classes,
    decode them, and compute clean-fid against a reference statistics file.
    Expensive (~25 min for N=1000 on TITAN X Pascal), runs less frequently.

Both functions are pure: they take a model + decoder + config and return
metrics / paths.  No globals, no monkey-patching of train.py state.

Designed to be importable from train.py and also runnable standalone on
existing checkpoints (see test_eval_on_checkpoint.py).
"""

from __future__ import annotations

import os
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------


@torch.no_grad()
def sample_tokens(
    model: torch.nn.Module,
    class_ids: torch.Tensor,
    *,
    seq_len: int = 256,
    cfg_scale: float = 4.0,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    device: torch.device | str = "cuda",
    null_class_id: int = 1000,
) -> torch.Tensor:
    """Generate token sequences autoregressively from a LlamaGen GPT model.

    Implements classifier-free guidance by duplicating each prompt: the first
    half conditions on the true class, the second half on the null class
    (id = num_classes, here 1000).  At each step we mix the logits:
        logits = uncond + cfg_scale * (cond - uncond)

    Args:
        model: a LlamaGen GPT-* in eval mode.  Must expose forward signature
            `model(cond_idx, idx, input_pos=None)` matching gpt.py.
        class_ids: 1D long tensor of class ids, shape (B,).  These are the
            "true" conditioning classes.
        seq_len: number of image tokens to generate.  256 for 16x16 grids.
        cfg_scale: classifier-free guidance scale.  1.0 = no guidance,
            paper-recommended ~2.0-4.0 for LlamaGen-B.
        temperature: softmax temperature for sampling.
        top_k: if > 0, restrict sampling to the top_k logits.
        top_p: if < 1.0, nucleus sampling threshold (applied after top_k).
        device: where to allocate the working tensors.
        null_class_id: the id used as the unconditional class.  LlamaGen uses
            `num_classes` (i.e. 1000) as the null embedding index because
            LabelEmbedder allocates num_classes + 1 embeddings.

    Returns:
        Long tensor of shape (B, seq_len) containing the generated token ids.
    """
    # NOTE on model.train() vs model.eval():
    # LlamaGen's gpt.py has two forward branches for inference (one with KV-cache
    # via setup_caches(), one without) and a separate training-mode path.  The
    # cache-free inference branch still uses `self.freqs_cis[input_pos]`, which
    # crashes when input_pos is None.  The cleanest workaround is to use the
    # training-mode path -- it doesn't need input_pos OR setup_caches().
    #
    # But training mode also enables class dropout (10% of samples get the null
    # class embedding), which would corrupt CFG sampling.  So we save the
    # dropout prob, set it to 0 during sampling, and restore it after.
    was_training = model.training
    model.train()
    saved_dropout = None
    if hasattr(model, "cls_embedding") and hasattr(model.cls_embedding, "dropout_prob"):
        saved_dropout = model.cls_embedding.dropout_prob
        model.cls_embedding.dropout_prob = 0.0

    B = class_ids.shape[0]
    device = torch.device(device)

    # For CFG we double the batch: rows [0:B] are conditional, rows [B:2B]
    # are unconditional.  Same generation loop, just different cond_idx.
    cond_idx = torch.cat(
        [class_ids.to(device), torch.full_like(class_ids, null_class_id).to(device)],
        dim=0,
    )  # (2B,)

    # We build the generated sequence one token at a time.  No KV-cache here:
    # the implementation is simple and slow but correct, which is what we want
    # for a thesis.  ~256 forward passes per image at seq_len=256.  At B=8 on
    # Pascal this is ~15 sec total -- fine for periodic eval.
    #
    # IMPORTANT: we always pass `idx` as a tensor (possibly with seq_len=0).
    # LlamaGen's gpt.py routes to a cache-using inference path when idx is
    # None and cond_idx is set.  We avoid that path because it needs
    # `self.causal_mask` from `setup_caches()`, which we never call.  By
    # always passing a real tensor for idx we stay on the "training or naive
    # inference" branch which works without caches.
    generated = torch.zeros(2 * B, 0, dtype=torch.long, device=device)

    try:
        for step in range(seq_len):
            logits = model(cond_idx=cond_idx, idx=generated, targets=None)
            # gpt.py returns (logits, loss).  In eval mode (no targets) loss is None.
            if isinstance(logits, tuple):
                logits = logits[0]
            # logits shape: (2B, T, vocab).  We want the prediction for the next
            # position only.
            logits = logits[:, -1, :] / max(temperature, 1e-5)  # (2B, vocab)

            # Split conditional / unconditional and mix.
            cond_logits = logits[:B]
            uncond_logits = logits[B:]
            mixed = uncond_logits + cfg_scale * (cond_logits - uncond_logits)

            # Optional top-k / top-p filtering.
            if top_k > 0:
                v, _ = torch.topk(mixed, top_k)
                mixed[mixed < v[:, -1:]] = -float("inf")
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(mixed, descending=True, dim=-1)
                probs = torch.softmax(sorted_logits, dim=-1)
                cumprobs = torch.cumsum(probs, dim=-1)
                remove = cumprobs > top_p
                # Always keep at least one token.
                remove[:, 0] = False
                sorted_logits[remove] = -float("inf")
                mixed = torch.gather(
                    sorted_logits, 1, sorted_idx.argsort(dim=-1)
                )

            probs = torch.softmax(mixed, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append same token to both conditional and unconditional rows so the
            # next forward sees consistent context for both branches.
            next_tokens_2B = torch.cat([next_token, next_token], dim=0)
            generated = torch.cat([generated, next_tokens_2B], dim=1)
    finally:
        # Restore model state we mutated above.
        if saved_dropout is not None:
            model.cls_embedding.dropout_prob = saved_dropout
        if not was_training:
            model.eval()

    return generated[:B]  # (B, seq_len) -- discard unconditional half


# ----------------------------------------------------------------------------
# Decoding tokens -> images
# ----------------------------------------------------------------------------


@torch.no_grad()
def decode_tokens_to_images(
    vq_model: torch.nn.Module,
    tokens: torch.Tensor,
    *,
    grid_size: int = 16,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Convert (B, seq_len) integer tokens into (B, 3, H, W) images in [0, 1].

    LlamaGen's VQ model exposes a `decode_code(indices, shape)` method that
    looks up codebook entries and runs the decoder.  Output is in [-1, 1];
    we rescale to [0, 1] for saving / FID.
    """
    B = tokens.shape[0]
    assert tokens.shape[1] == grid_size * grid_size, (
        f"expected {grid_size**2} tokens, got {tokens.shape[1]}"
    )
    # decode_code wants the latent shape so it knows how to reshape:
    # (B, codebook_dim, H, W).  For ds16 c2i: codebook_dim=8, H=W=16.
    # We don't hardcode codebook_dim here; the LlamaGen vq_model knows.
    codebook_dim = vq_model.quantize.e_dim if hasattr(vq_model.quantize, "e_dim") else 8
    target_shape = (B, codebook_dim, grid_size, grid_size)
    images = vq_model.decode_code(tokens.to(device), shape=target_shape)
    # images: (B, 3, H_img, W_img) in [-1, 1]
    images = (images.clamp(-1, 1) + 1) / 2  # -> [0, 1]
    return images


# ----------------------------------------------------------------------------
# Saving a grid
# ----------------------------------------------------------------------------


def save_image_grid(
    images: torch.Tensor,
    path: str | Path,
    *,
    nrow: int | None = None,
) -> str:
    """Write a grid of images to disk as PNG.  Returns the path written."""
    B = images.shape[0]
    if nrow is None:
        nrow = int(math.ceil(math.sqrt(B)))
    ncol = int(math.ceil(B / nrow))

    # Pad so we have nrow*ncol slots.
    if B < nrow * ncol:
        pad = torch.zeros(nrow * ncol - B, *images.shape[1:], device=images.device)
        images = torch.cat([images, pad], dim=0)

    # (nrow*ncol, C, H, W) -> (C, nrow*H, ncol*W).  Use einops-free reshape.
    _, C, H, W = images.shape
    grid = images.view(nrow, ncol, C, H, W)
    grid = grid.permute(2, 0, 3, 1, 4).contiguous()
    grid = grid.view(C, nrow * H, ncol * W)
    arr = (grid.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    arr = arr.transpose(1, 2, 0)  # HWC for PIL
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return str(path)


# ----------------------------------------------------------------------------
# The main entry point for periodic sample-grid eval
# ----------------------------------------------------------------------------


@torch.no_grad()
def evaluate_samples(
    model: torch.nn.Module,
    vq_model: torch.nn.Module,
    *,
    step: int,
    class_ids: Iterable[int],
    out_dir: str | Path,
    cfg_scale: float = 4.0,
    seed: int = 0,
    device: torch.device | str = "cuda",
    wandb_run=None,
) -> str:
    """Generate one image per class id and save a grid.  Returns grid path.

    If `wandb_run` is provided (an active wandb.Run), logs the grid as an
    image to wandb under key `samples`.
    """
    was_training = model.training
    model.eval()

    # Fixed seed: the same class_ids should produce comparable images across
    # checkpoints, modulo the model's own progress.  We seed only the local
    # torch.Generator-equivalent global state for the duration of sampling
    # and restore it after.
    prev_state = torch.get_rng_state()
    prev_cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        class_ids_t = torch.tensor(list(class_ids), dtype=torch.long, device=device)
        tokens = sample_tokens(
            model, class_ids_t, cfg_scale=cfg_scale, device=device
        )
        images = decode_tokens_to_images(vq_model, tokens, device=device)
        grid_path = Path(out_dir) / f"samples_step{step:06d}.png"
        save_image_grid(images, grid_path)
    finally:
        torch.set_rng_state(prev_state)
        if prev_cuda_state is not None:
            torch.cuda.set_rng_state(prev_cuda_state)
        if was_training:
            model.train()

    if wandb_run is not None:
        try:
            import wandb
            wandb_run.log({"samples": wandb.Image(str(grid_path))}, step=step)
        except Exception as e:
            print(f"[eval] wandb log failed (continuing): {e}")

    return str(grid_path)


# ----------------------------------------------------------------------------
# Tracking FID
# ----------------------------------------------------------------------------


@torch.no_grad()
def evaluate_fid_tracking(
    model: torch.nn.Module,
    vq_model: torch.nn.Module,
    *,
    step: int,
    n_samples: int,
    ref_npz_path: str | Path | None = None,  # kept for back-compat; unused
    out_dir: str | Path,
    batch_size: int = 4,
    cfg_scale: float = 1.5,
    seed: int = 1,
    device: torch.device | str = "cuda",
    num_classes: int = 1000,
    wandb_run=None,
    delete_samples_after: bool = True,
    custom_stats_name: str = "imagenet256_val10k",
) -> float | None:
    """Generate n_samples images, compute FID against custom precomputed stats.

    Assumes you've already registered a clean-fid custom stats file via
    `precompute_fid_stats.py`.  By default looks for stats name
    "imagenet256_val10k".

    Returns the FID as a Python float, or None on failure (e.g. clean-fid
    not installed, or stats not registered).  Failures do not raise so
    training never aborts on eval.
    """
    try:
        from cleanfid import fid
    except ImportError:
        print("[eval] clean-fid not installed; skipping FID computation")
        return None

    if not fid.test_stats_exists(custom_stats_name, mode="clean"):
        print(f"[eval] FID stats '{custom_stats_name}' not registered. "
              f"Run precompute_fid_stats.py first.  Skipping FID.")
        return None

    was_training = model.training
    model.eval()
    out_dir = Path(out_dir) / f"fid_samples_step{step:06d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed for reproducibility across runs at the same step.
    prev_state = torch.get_rng_state()
    prev_cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        # Spread class ids uniformly so the generated distribution roughly
        # matches the reference (which is balanced over 1000 classes).
        all_class_ids = np.tile(np.arange(num_classes), int(np.ceil(n_samples / num_classes)))[:n_samples]
        np.random.RandomState(seed).shuffle(all_class_ids)

        idx = 0
        for start in range(0, n_samples, batch_size):
            chunk = all_class_ids[start : start + batch_size]
            class_ids_t = torch.tensor(chunk, dtype=torch.long, device=device)
            tokens = sample_tokens(
                model, class_ids_t, cfg_scale=cfg_scale, device=device
            )
            images = decode_tokens_to_images(vq_model, tokens, device=device)
            # clean-fid expects per-image PNGs in a directory.
            for i in range(images.shape[0]):
                arr = (images[i].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                arr = arr.transpose(1, 2, 0)
                Image.fromarray(arr).save(out_dir / f"{idx:06d}.png")
                idx += 1

        # Compute FID against the registered custom stats.
        score = fid.compute_fid(
            str(out_dir),
            dataset_name=custom_stats_name,
            mode="clean",
            dataset_split="custom",
        )
        score = float(score)
    except Exception as e:
        print(f"[eval] FID computation failed: {e}")
        score = None
    finally:
        torch.set_rng_state(prev_state)
        if prev_cuda_state is not None:
            torch.cuda.set_rng_state(prev_cuda_state)
        if was_training:
            model.train()
        if delete_samples_after and out_dir.exists():
            for p in out_dir.glob("*.png"):
                p.unlink()
            try:
                out_dir.rmdir()
            except OSError:
                pass

    if score is not None and wandb_run is not None:
        try:
            wandb_run.log({f"fid_{n_samples}": score}, step=step)
        except Exception as e:
            print(f"[eval] wandb log failed (continuing): {e}")

    return score


# ----------------------------------------------------------------------------
# VQ model loader
# ----------------------------------------------------------------------------


def load_vq_model(ckpt_path: str | Path, device: torch.device | str = "cuda"):
    """Load LlamaGen's ds16 VQ tokenizer for c2i decoding.

    Imports from LlamaGen's repo layout.  Caller's working directory or
    PYTHONPATH must include the LlamaGen root so that
    `tokenizer.tokenizer_image.vq_model` is importable.
    """
    from tokenizer.tokenizer_image.vq_model import VQ_models
    vq_model = VQ_models["VQ-16"](codebook_size=16384, codebook_embed_dim=8)
    vq_model.eval()
    state = torch.load(ckpt_path, map_location="cpu")
    if "model" in state:
        state = state["model"]
    vq_model.load_state_dict(state)
    vq_model = vq_model.to(device)
    return vq_model