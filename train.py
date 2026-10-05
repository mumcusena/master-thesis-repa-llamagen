"""Training loop for LlamaGen +/- REPA. Single script, one config flag.

Usage (single GPU first, before scaling to 4):
    cd /path/to/LlamaGen
    python train.py --config config.yaml

Toggle baseline vs. REPA by editing config.yaml's `use_repa: false/true`.
Everything else stays the same between the two runs — that's the point of
having one config and one script.

When ready to scale to 4 GPUs:
    torchrun --nproc_per_node=4 train.py --config config.yaml
The script auto-detects whether it's running under torchrun and switches to DDP.
Don't change the config — DDP will share the same per_gpu_batch_size.

In-training eval (sample grids + tracking FID) is controlled by the `eval:`
section of config.yaml.  Only rank 0 runs eval to avoid redundant work.

Learning-rate schedule is selected by optim.schedule:
    'constant' -> warmup to peak, then hold (LlamaGen recipe)
    'cosine'   -> warmup, then cosine decay to cosine_decay_to * peak

Alignment loss (REPA) is `1 - cosine_similarity` in [0, 2], so the total
loss (lm + lambda*align) is always >= the LM loss. The raw cosine similarity
is logged separately as metrics/cos_sim (in [-1, 1], higher = more aligned).
"""
from __future__ import annotations

import argparse
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

# Project imports — these files live next to train.py
from autoregressive.models.gpt import GPT_models
from data import make_dataloader
from repa_loss import MaskedRepaLoss
from eval_during_training import (
    evaluate_samples,
    evaluate_fid_tracking,
    load_vq_model,
)


# --------------------------------------------------------------- DDP helpers

def setup_distributed() -> tuple[int, int, torch.device]:
    """Detect torchrun-style env vars and init DDP if present.

    Returns (rank, world_size, device).
    On a single-GPU run with no torchrun: rank=0, world_size=1.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return rank, world_size, device


def is_main(rank: int) -> bool:
    return rank == 0


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# --------------------------------------------------------------- LR schedule

def lr_at_step(step: int, cfg: dict) -> float:
    """Learning rate at a given step.

    Two schedules, selected by cfg['optim']['schedule']:

      'constant' (LlamaGen recipe):
          linear warmup from 0 -> peak over warmup_steps, then HOLD at peak
          for the rest of training. No decay.

      'cosine' (previous behavior):
          linear warmup, then cosine decay from peak down to
          cosine_decay_to * peak by max_steps.

    Defaults to 'cosine' if the key is absent, so older configs still work.
    """
    peak = cfg["optim"]["lr"]
    warmup = cfg["optim"]["warmup_steps"]
    total = cfg["optim"]["max_steps"]
    schedule = cfg["optim"].get("schedule", "cosine")

    # Warmup is shared by both schedules.
    if step < warmup:
        return peak * (step + 1) / warmup

    if schedule == "constant":
        # Hold at peak after warmup — matches LlamaGen.
        return peak

    # Cosine decay (unchanged from before).
    floor = cfg["optim"]["cosine_decay_to"]
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return peak * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


# ----------------------------------------------------- run-name construction

def build_run_name(cfg: dict, world_size: int) -> str:
    """Make a descriptive run name so wandb runs are easy to compare.

    A non-zero training seed is appended as `-seed<N>` so that seed-repeat
    runs do not collide with the seed-0 run (same checkpoint dir / wandb name).
    """
    eff_bs = cfg["optim"]["per_gpu_batch_size"] * world_size
    steps_k = cfg["optim"]["max_steps"] // 1000
    seed = cfg["train"].get("seed", 0)
    seed_suffix = f"-seed{seed}" if seed != 0 else ""
    if cfg["use_repa"]:
        r = cfg["repa"]
        return (f"repa-{r['mask']}-l{r['align_layer']}-lam{r['lambda_align']}"
                f"-bs{eff_bs}-{steps_k}k{seed_suffix}")
    return f"baseline-bs{eff_bs}-{steps_k}k{seed_suffix}"


# --------------------------------------------------------------- eval helper

def maybe_run_eval(
    *,
    model,
    vq_model,
    eval_cfg: dict,
    cfg: dict,
    eval_dir: Path,
    current_step: int,
    world_size: int,
    device,
    use_wandb: bool,
):
    """Run sample-grid and/or FID eval if the step matches the configured cadence.

    Designed to never raise: any eval failure is caught and printed so that a
    bad eval doesn't take down a 24-hour training run.
    """
    if not eval_cfg.get("enabled", False) or vq_model is None:
        return
    # Unwrap DDP for sampling.
    gen_model = model.module if world_size > 1 else model

    sample_every = eval_cfg["sample_every"]
    fid_every = eval_cfg["fid_every"]
    do_samples = (sample_every > 0 and current_step % sample_every == 0)
    do_fid = (fid_every > 0 and current_step % fid_every == 0)

    if do_samples:
        try:
            grid_path = evaluate_samples(
                gen_model, vq_model,
                step=current_step,
                class_ids=eval_cfg["sample_classes"],
                out_dir=eval_dir,
                cfg_scale=eval_cfg["cfg_scale_samples"],
                seed=eval_cfg["sample_seed"],
                device=device,
                wandb_run=(__import__("wandb").run if use_wandb else None),
            )
            print(f"[rank 0] eval grid @ {current_step} -> {grid_path}")
        except Exception as e:
            print(f"[rank 0] sample-grid eval failed @ {current_step}: {e}")

    if do_fid:
        try:
            fid_score = evaluate_fid_tracking(
                gen_model, vq_model,
                step=current_step,
                n_samples=eval_cfg["fid_samples"],
                out_dir=eval_dir,
                batch_size=eval_cfg["fid_batch_size"],
                cfg_scale=eval_cfg["cfg_scale_fid"],
                seed=eval_cfg["fid_seed"],
                device=device,
                num_classes=cfg["model"]["num_classes"],
                wandb_run=(__import__("wandb").run if use_wandb else None),
                custom_stats_name=eval_cfg["fid_stats_name"],
            )
            if fid_score is not None:
                print(f"[rank 0] tracking FID @ {current_step}: {fid_score:.3f}")
        except Exception as e:
            print(f"[rank 0] FID eval failed @ {current_step}: {e}")


# --------------------------------------------------------------- main loop

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", default=None,
                        help="Path to a checkpoint .pt to resume from "
                             "(restores model, optimizer, step). If omitted, "
                             "train from scratch.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    rank, world_size, device = setup_distributed()
    torch.manual_seed(cfg["train"]["seed"] + rank)

    # ----- model -----
    model_cfg = cfg["model"]
    model = GPT_models[model_cfg["variant"]](
        vocab_size=model_cfg["vocab_size"],
        block_size=cfg["data"]["seq_len"],
        num_classes=model_cfg["num_classes"],
        cls_token_num=model_cfg["cls_token_num"],
        class_dropout_prob=model_cfg["class_dropout_prob"],
        model_type="c2i",
    ).to(device)

    # ----- REPA loss + hook (only if enabled) -----
    repa_loss_module = None
    captured: dict[str, torch.Tensor] = {}
    if cfg["use_repa"]:
        repa_loss_module = MaskedRepaLoss(
            d_ar=model.config.dim,
            d_dino=cfg["data"]["d_dino"],
            mask=cfg["repa"]["mask"],
            reduce=cfg["repa"]["reduce"],
        ).to(device)

        def hook(_module, _inputs, output):
            captured["h"] = output

        # Register hook BEFORE wrapping in DDP — DDP wraps the module, so we
        # want the hook on the underlying layers list directly.
        model.layers[cfg["repa"]["align_layer"]].register_forward_hook(hook)

    # ----- DDP wrapping -----
    if world_size > 1:
        model = DDP(model, device_ids=[device.index], find_unused_parameters=False)
        # When wrapped in DDP, model.layers is no longer accessible directly;
        # use model.module.layers if you need to. The hook we registered above
        # is on the underlying module so it still fires correctly.

    # ----- optimizer -----
    params = list(model.parameters())
    if repa_loss_module is not None:
        params += list(repa_loss_module.parameters())
    opt = torch.optim.AdamW(
        params,
        lr=cfg["optim"]["lr"],
        weight_decay=cfg["optim"]["weight_decay"],
        betas=tuple(cfg["optim"]["betas"]),
    )

    # ----- resume from checkpoint (optional) -----
    # Restores model weights, optimizer state, REPA projector (if present),
    # and the step counter, so a crashed run continues where it left off.
    start_step = 0
    if args.resume is not None:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"--resume path not found: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        (model.module if world_size > 1 else model).load_state_dict(ckpt["model"])
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if repa_loss_module is not None and "repa" in ckpt:
            repa_loss_module.load_state_dict(ckpt["repa"])
        start_step = int(ckpt.get("step", 0))
        if is_main(rank):
            print(f"[rank 0] RESUMED from {args.resume} at step {start_step}")

    # ----- data -----
    loader = make_dataloader(
        shards_root=cfg["data"]["shards_root"],
        batch_size=cfg["optim"]["per_gpu_batch_size"],
        num_workers=cfg["data"]["num_workers"],
        shuffle_buffer=cfg["data"]["shuffle_buffer"],
    )

    # ----- wandb (only on rank 0) -----
    use_wandb = is_main(rank)
    if use_wandb:
        import wandb
        run_name = build_run_name(cfg, world_size)
        wandb.init(
            project=cfg["wandb"]["project"],
            entity=cfg["wandb"]["entity"],
            name=run_name,
            config=cfg,
        )
        # Log a tag indicating the run type — easy filtering in the wandb UI
        wandb.run.tags = ("repa",) if cfg["use_repa"] else ("baseline",)

    # ----- bookkeeping -----
    if is_main(rank):
        ckpt_dir = Path(cfg["train"]["ckpt_dir"]) / build_run_name(cfg, world_size)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[rank 0] run name: {build_run_name(cfg, world_size)}")
        print(f"[rank 0] world_size: {world_size}")
        print(f"[rank 0] effective batch: {cfg['optim']['per_gpu_batch_size'] * world_size}")
        print(f"[rank 0] use_repa: {cfg['use_repa']}")
        print(f"[rank 0] lr schedule: {cfg['optim'].get('schedule', 'cosine')} "
              f"(peak {cfg['optim']['lr']:.1e}, warmup {cfg['optim']['warmup_steps']})")

    # ----- Eval setup (rank 0 only) -----
    eval_cfg = cfg.get("eval", {"enabled": False})
    vq_model = None
    eval_dir = None
    if eval_cfg.get("enabled", False) and is_main(rank):
        print(f"[rank 0] loading VQ decoder from {eval_cfg['vq_ckpt']}")
        vq_model = load_vq_model(eval_cfg["vq_ckpt"], device=device)
        eval_dir = Path(eval_cfg["eval_dir"]) / build_run_name(cfg, world_size)
        eval_dir.mkdir(parents=True, exist_ok=True)
        print(f"[rank 0] eval outputs will go to {eval_dir}")
        print(f"[rank 0] eval: sample_every={eval_cfg['sample_every']} "
              f"fid_every={eval_cfg['fid_every']} "
              f"fid_samples={eval_cfg['fid_samples']}")

    # ----- Optional step-0 eval ("before" picture) -----
    # Skip entirely on resume — the "before" picture only makes sense from scratch.
    if (start_step == 0
            and eval_cfg.get("enabled", False)
            and is_main(rank)
            and vq_model is not None
            and eval_cfg.get("sample_at_step_zero", False)):
        try:
            gen_model = model.module if world_size > 1 else model
            grid_path = evaluate_samples(
                gen_model, vq_model,
                step=0,
                class_ids=eval_cfg["sample_classes"],
                out_dir=eval_dir,
                cfg_scale=eval_cfg["cfg_scale_samples"],
                seed=eval_cfg["sample_seed"],
                device=device,
                wandb_run=(wandb.run if use_wandb else None),
            )
            print(f"[rank 0] step-0 sample grid -> {grid_path}")
        except Exception as e:
            print(f"[rank 0] step-0 eval failed: {e}")
    if (start_step == 0
            and eval_cfg.get("enabled", False)
            and is_main(rank)
            and vq_model is not None
            and eval_cfg.get("fid_at_step_zero", False)):
        try:
            gen_model = model.module if world_size > 1 else model
            fid_score = evaluate_fid_tracking(
                gen_model, vq_model,
                step=0,
                n_samples=eval_cfg["fid_samples"],
                out_dir=eval_dir,
                batch_size=eval_cfg["fid_batch_size"],
                cfg_scale=eval_cfg["cfg_scale_fid"],
                seed=eval_cfg["fid_seed"],
                device=device,
                num_classes=cfg["model"]["num_classes"],
                wandb_run=(wandb.run if use_wandb else None),
                custom_stats_name=eval_cfg["fid_stats_name"],
            )
            if fid_score is not None:
                print(f"[rank 0] step-0 FID: {fid_score:.3f}")
        except Exception as e:
            print(f"[rank 0] step-0 FID failed: {e}")

    # ----- training loop -----
    model.train()
    if repa_loss_module is not None:
        repa_loss_module.train()
    step = start_step
    t0 = time.time()
    running = {"lm": 0.0, "align": 0.0, "total": 0.0, "cos_sim": 0.0, "n": 0}
    max_steps = cfg["optim"]["max_steps"]
    log_every = cfg["train"]["log_every"]
    ckpt_every = cfg["train"]["ckpt_every"]
    grad_clip = cfg["optim"]["grad_clip"]

    for batch in loader:
        if step >= max_steps:
            break

        # update lr
        lr = lr_at_step(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr

        # move to device
        z_indices = batch["ar_latent"].to(device, non_blocking=True)         # (B, 256) long
        cls_idx = batch["cls"].to(device, non_blocking=True)                 # (B,) long
        y_dino = None
        if cfg["use_repa"]:
            y_dino = batch["dino_latent"].to(device, non_blocking=True)      # (B, 256, 1024) fp16

        opt.zero_grad(set_to_none=True)

        # forward — LlamaGen training convention
        # Input is z_indices[:, :-1] (length 255). Targets are full z_indices.
        _, lm_loss = model(
            cond_idx=cls_idx,
            idx=z_indices[:, :-1],
            targets=z_indices,
        )

        if cfg["use_repa"]:
            # Captured hidden state has shape (B, 256, dim) = (B, cls_token_num + (N-1), dim)
            h = captured["h"]
            # Strip cls slot -> (B, 255, dim) image-only positions
            h_img = h[:, model_cfg["cls_token_num"]:, :]
            # Align against the first 255 DINO patches; fp32 for stable cosine
            n_img = h_img.shape[1]
            y_target = y_dino[:, :n_img, :].float()
            # align_loss is in [0, 2] (1 - cos); align_cos_sim is in [-1, 1].
            align_loss, align_cos_sim = repa_loss_module(h_img, y_target)
            total = lm_loss + cfg["repa"]["lambda_align"] * align_loss
        else:
            align_loss = torch.tensor(0.0, device=device)
            align_cos_sim = torch.tensor(0.0, device=device)
            total = lm_loss

        total.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()

        running["lm"] += lm_loss.item()
        running["align"] += align_loss.item()
        running["total"] += total.item()
        running["cos_sim"] += align_cos_sim.item()
        running["n"] += 1

        if (step + 1) % log_every == 0 and is_main(rank):
            n = running["n"]
            dt = time.time() - t0
            ips = (n * cfg["optim"]["per_gpu_batch_size"] * world_size) / dt
            metrics = {
                "step": step + 1,
                "loss/lm": running["lm"] / n,
                "loss/align": running["align"] / n,        # [0, 2], lower = aligned
                "loss/total": running["total"] / n,        # always >= loss/lm
                "metrics/cos_sim": running["cos_sim"] / n,  # [-1, 1], higher = aligned
                "lr": lr,
                "throughput/imgs_per_sec": ips,
            }
            print(f"step {step+1:>7d} | "
                  f"lm {metrics['loss/lm']:.4f} | "
                  f"align {metrics['loss/align']:.4f} | "
                  f"cos {metrics['metrics/cos_sim']:+.4f} | "
                  f"total {metrics['loss/total']:.4f} | "
                  f"lr {lr:.2e} | "
                  f"{ips:.0f} img/s")
            if use_wandb:
                wandb.log(metrics, step=step + 1)
            running = {"lm": 0.0, "align": 0.0, "total": 0.0, "cos_sim": 0.0, "n": 0}
            t0 = time.time()

        if (step + 1) % ckpt_every == 0 and is_main(rank):
            path = ckpt_dir / f"ckpt_{step+1:08d}.pt"
            state_dict = (model.module if world_size > 1 else model).state_dict()
            payload = {
                "step": step + 1,
                "model": state_dict,
                "opt": opt.state_dict(),
                "config": cfg,
            }
            if repa_loss_module is not None:
                payload["repa"] = repa_loss_module.state_dict()
            torch.save(payload, path)
            print(f"[rank 0] saved {path}")

        # ----- periodic eval (rank 0 only) -----
        if is_main(rank):
            maybe_run_eval(
                model=model,
                vq_model=vq_model,
                eval_cfg=eval_cfg,
                cfg=cfg,
                eval_dir=eval_dir,
                current_step=step + 1,
                world_size=world_size,
                device=device,
                use_wandb=use_wandb,
            )

        # Eval may have left the model in train() (we toggle internally),
        # but re-assert here for safety.
        model.train()
        if repa_loss_module is not None:
            repa_loss_module.train()

        # Reset throughput timer if eval ran — eval time shouldn't count
        # against training throughput.
        if is_main(rank) and eval_cfg.get("enabled", False):
            sample_hit = (eval_cfg["sample_every"] > 0
                          and (step + 1) % eval_cfg["sample_every"] == 0)
            fid_hit = (eval_cfg["fid_every"] > 0
                       and (step + 1) % eval_cfg["fid_every"] == 0)
            if sample_hit or fid_hit:
                t0 = time.time()
                running = {"lm": 0.0, "align": 0.0, "total": 0.0, "cos_sim": 0.0, "n": 0}

        step += 1

    if is_main(rank):
        print(f"Training complete after {step} steps.")
        if use_wandb:
            wandb.finish()

    cleanup_distributed()


if __name__ == "__main__":
    main()