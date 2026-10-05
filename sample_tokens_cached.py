"""
sample_tokens_cached.py

Fast, paper-faithful sampling that wraps LlamaGen's OWN `generate()` function
(autoregressive/models/generate.py) instead of the cache-free `model.train()`
workaround in eval_during_training.py.

Why this exists:
  - The original `sample_tokens` routes through the TRAINING forward path
    (model.train(), no KV-cache). Correct but O(L^2) and ~2-3 FID worse than
    the paper's sampler.
  - LlamaGen's native `generate()` uses setup_caches() + prefill + decode loop
    (O(L), KV-cached) and is the exact code used to produce their reported
    numbers. Calling it directly avoids re-implementing the error-prone cache
    indexing and reproduces the official checkpoint to ~5.46 FID.

Drop-in: `sample_tokens_cached(model, class_ids, cfg_scale=...)` returns a
(B, seq_len) LongTensor of image tokens, same contract as `sample_tokens`.

Key facts encoded here (verified against the LlamaGen source):
  - generate(model, cond, max_new_tokens, cfg_scale, cfg_interval, **kw)
      * `cond` is the class-label LongTensor of shape (B,). generate() builds
        the null-class batch internally (ones * model.num_classes), so DO NOT
        pre-double the batch.
      * returns seq[:, T:] == the (B, max_new_tokens) image tokens.
  - The model MUST be in .eval() mode: the cached forward path is gated on
    `self.training == False` (uses self.freqs_cis[input_pos] and the kv_cache).
  - Paper sampling config: cfg_scale=2.0, top_k=0, top_p=1.0, temperature=1.0.
    With top_k=0 and top_p=1.0, generate() applies no truncation (matches paper).
  - setup_caches allocates KV-cache buffers on the model. They persist after
    generate() returns; we tear them down afterwards so they don't leak memory
    or interfere with a subsequent training forward pass.
"""

from __future__ import annotations

import torch


def _teardown_caches(model) -> None:
    """Remove KV-cache buffers and reset cache bookkeeping after sampling.

    LlamaGen's setup_caches() attaches a KVCache to every attention layer and
    sets self.causal_mask / self.max_seq_length. If we leave those in place,
    (a) they hold GPU memory, and (b) a later training-mode forward would still
    see kv_cache != None. Clearing them returns the model to a clean state.
    """
    for block in model.layers:
        block.attention.kv_cache = None
    model.max_batch_size = -1
    model.max_seq_length = -1
    # causal_mask is only used by the cached path; drop it so the attribute
    # doesn't linger (the training path doesn't reference it).
    if hasattr(model, "causal_mask"):
        del model.causal_mask


@torch.no_grad()
def sample_tokens_cached(
    model: torch.nn.Module,
    class_ids: torch.Tensor,
    *,
    seq_len: int = 256,
    cfg_scale: float = 2.0,
    cfg_interval: int = -1,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Generate (B, seq_len) image tokens using LlamaGen's native cached sampler.

    Args:
        model: a LlamaGen GPT-* (c2i). Will be switched to eval() for sampling.
        class_ids: 1D LongTensor (B,) of true class labels.
        seq_len: number of image tokens to generate (256 for 16x16).
        cfg_scale: classifier-free guidance scale. Paper default 2.0 for GPT-B.
        cfg_interval: -1 = apply CFG at every step (standard). If >=0, CFG is
            switched off after that many decode steps (an optimization; leave -1
            to match the paper).
        temperature, top_k, top_p: sampling config. Paper defaults: 1.0, 0, 1.0
            (i.e. no truncation).
        device: where the class_ids / generation live.

    Returns:
        LongTensor (B, seq_len) of generated image-token ids.
    """
    # Import here so this module is importable even if the LlamaGen package
    # path isn't set up until runtime (same pattern as load_vq_model).
    from autoregressive.models.generate import generate

    device = torch.device(device)
    was_training = model.training
    model.eval()  # REQUIRED: cached path is gated on self.training == False

    try:
        cond = class_ids.to(device).long()  # (B,) — generate() doubles internally
        sampling_kwargs = {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
        }
        tokens = generate(
            model,
            cond,
            seq_len,                 # max_new_tokens
            cfg_scale=cfg_scale,
            cfg_interval=cfg_interval,
            **sampling_kwargs,
        )  # returns (B, seq_len), dtype int
        tokens = tokens.long()
    finally:
        # Always tear down caches and restore the prior train/eval state, even
        # if generation raised — otherwise a later training step sees stale
        # kv_cache buffers.
        _teardown_caches(model)
        if was_training:
            model.train()

    return tokens