"""Memory probe: find the largest batch size that fits ON ONE GPU with REPA active.
 
Why REPA active: REPA is the memory-heavier setting. If batch=B fits with REPA,
it'll fit without REPA too. So we use the same B for the baseline run, ensuring
a fair comparison.
 
Why one GPU: with DDP across 4 GPUs the per-GPU batch is what matters for memory.
Each rank holds one slice of the batch. So we probe a single GPU and the answer
is the per-GPU batch we'll use in the real runs.
 
What's tested: ONE training step (forward + alignment hook + backward + optimizer
step). That's where peak memory hits. We try increasing batch sizes; the first
one that OOMs tells us the limit.
 
Usage:
    cd /path/to/LlamaGen
    python memory_probe.py
    # prints the largest batch size that fit
"""
from __future__ import annotations
 
import gc
import sys
import torch
import torch.nn.functional as F
 
# Project imports — this script lives next to inspect_model.py and data.py
from autoregressive.models.gpt import GPT_models
from repa_loss import MaskedRepaLoss
 
 
# Per-GPU batch sizes to try. Start small, work up. We stop at the first OOM.
BATCH_SIZES_TO_TRY = [4, 8, 12, 16, 20, 24, 32]
 
ALIGN_LAYER = 8           # layer to hook (matches what we'll use in training)
D_DINO = 1024             # DINOv2-Large feature dim
SEQ_LEN = 256             # number of image tokens (16x16 grid)
 
 
def try_batch_size(B: int, device: torch.device) -> tuple[bool, str]:
    """Run one full training step at batch size B. Return (success, info_str)."""
 
    # ----- Build model fresh each time so memory doesn't leak across attempts -----
    model = GPT_models["GPT-B"](
        vocab_size=16384,
        block_size=SEQ_LEN,
        num_classes=1000,
        cls_token_num=1,
        model_type="c2i",
    ).to(device)
    model.train()
 
    # Hook layer 8 to capture intermediate hidden states
    captured = {}
    def hook(module, inputs, output):
        captured["h"] = output
    handle = model.layers[ALIGN_LAYER].register_forward_hook(hook)
 
    # REPA loss module on GPU
    repa = MaskedRepaLoss(
        d_ar=model.config.dim,
        d_dino=D_DINO,
        mask="prefix",
        reduce="per_position",
    ).to(device)
 
    # Optimizer — same one we'll use for real (AdamW state is the second-largest
    # memory consumer after activations, so we MUST include it in the probe).
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(repa.parameters()),
        lr=1e-4, betas=(0.9, 0.95), weight_decay=0.05,
    )
 
    # ----- Synthetic batch matching real shapes -----
    # Real shapes (per data loader):
    #   ar_latent  (B, 256) int64
    #   dino_latent (B, 256, 1024) fp16
    #   cls (B,) int64
    z_indices = torch.randint(0, 16384, (B, SEQ_LEN), dtype=torch.long, device=device)
    cls = torch.randint(0, 1000, (B,), dtype=torch.long, device=device)
    y_dino = torch.randn(B, SEQ_LEN, D_DINO, dtype=torch.float16, device=device)
 
    # ----- One training step -----
    try:
        opt.zero_grad(set_to_none=True)
 
        # LlamaGen's training convention: idx = z[:, :-1], targets = z
        _, lm_loss = model(
            cond_idx=cls,
            idx=z_indices[:, :-1],
            targets=z_indices,
        )
 
        # Captured hidden state: (B, 256, 768) = (B, cls_token_num + (N-1), dim)
        h = captured["h"]
        # Drop the cls slot to get image-only positions: (B, 255, 768)
        h_img = h[:, model.cls_token_num:, :]
        # Align against the first 255 DINO patches (raster order); cast to fp32
        # for stable cosine similarity
        y_target = y_dino[:, :h_img.shape[1], :].float()
 
        align_loss = repa(h_img, y_target)
        total = lm_loss + 2.0 * align_loss     # lambda = 2.0
 
        total.backward()
        opt.step()
 
        # Synchronize so we actually see if anything OOMed during async GPU ops
        torch.cuda.synchronize()
 
        peak = torch.cuda.max_memory_allocated(device) / (1024**3)
        info = f"peak GPU memory = {peak:.2f} GB"
        success = True
 
    except torch.cuda.OutOfMemoryError as e:
        info = f"OOM ({type(e).__name__})"
        success = False
    except RuntimeError as e:
        # Older PyTorch versions raise generic RuntimeError instead of OutOfMemoryError
        if "out of memory" in str(e).lower():
            info = f"OOM ({type(e).__name__})"
            success = False
        else:
            raise
 
    # ----- Clean up before next attempt -----
    handle.remove()
    del model, repa, opt, captured
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
 
    return success, info
 
 
def main():
    if not torch.cuda.is_available():
        print("ERROR: no CUDA device available")
        sys.exit(1)
 
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    total_gb = props.total_memory / (1024**3)
 
    print("=" * 60)
    print(f"Memory probe on {props.name} ({total_gb:.1f} GB)")
    print(f"Testing batch sizes (per GPU) with REPA active.")
    print("=" * 60)
 
    largest_ok = None
    for B in BATCH_SIZES_TO_TRY:
        print(f"  batch={B:3d}  ... ", end="", flush=True)
        ok, info = try_batch_size(B, device)
        print(f"{'OK ' if ok else 'FAIL'}  {info}")
        if ok:
            largest_ok = B
        else:
            break  # OOMs only get worse from here
 
    print()
    if largest_ok is None:
        print("FAILED: even the smallest batch size OOMed. Something else is wrong.")
        sys.exit(1)
 
    # Be a little conservative — leave headroom for variation across batches
    # (longer sequences mid-training, etc.). Use 75% of the max as the
    # "safe" recommendation.
    safe = max(1, int(largest_ok * 0.75))
    safe = (safe // 4) * 4  # round down to multiple of 4 for clean DDP scaling
 
    print(f"Largest batch that fit:  {largest_ok}")
    print(f"Recommended (with headroom): {safe} per GPU")
    print()
    print(f"With 4 GPUs in DDP, total effective batch size will be {safe * 4}.")
    print(f"Set this in config.yaml as `per_gpu_batch_size: {safe}`")
 
 
if __name__ == "__main__":
    main()