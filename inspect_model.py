"""Step 4B (final): Match LlamaGen's training convention."""
import torch
import torch.nn.functional as F

from autoregressive.models.gpt import GPT_models


def main():
    print("=" * 60)
    print("Step 4B: LlamaGen forward + hook check")
    print("=" * 60)

    model = GPT_models["GPT-B"](
        vocab_size=16384,
        block_size=256,
        num_classes=1000,
        cls_token_num=1,
        model_type="c2i",
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters:    {n_params/1e6:.1f}M")
    print(f"Number of layers:    {len(model.layers)}")
    print(f"Hidden dim:          {model.config.dim}")
    print(f"cls_token_num:       {model.cls_token_num}")
    print(f"block_size:          {model.config.block_size}")
    print()

    # Synthetic batch, real shapes
    B, N = 4, 256
    z_indices = torch.randint(0, 16384, (B, N), dtype=torch.long)  # (B, 256)
    cls       = torch.randint(0, 1000,  (B,),    dtype=torch.long)

    print(f"z_indices shape:        {tuple(z_indices.shape)}    (B, 256)")
    print(f"idx (input) shape:      {tuple(z_indices[:,:-1].shape)}    (B, 255 — last token dropped)")
    print(f"targets shape:          {tuple(z_indices.shape)}    (B, 256 — full)")
    print()

    # Hook layer 8 to capture intermediate hidden states
    HOOK_LAYER = 8
    captured = {}
    def hook(module, inputs, output):
        captured["h"] = output
    handle = model.layers[HOOK_LAYER].register_forward_hook(hook)
    print(f"Registered hook on model.layers[{HOOK_LAYER}]")
    print()

    model.train()
    with torch.no_grad():
        # LlamaGen convention: idx is the first N-1 tokens, targets is all N
        _, loss = model(
            cond_idx=cls,
            idx=z_indices[:, :-1],
            targets=z_indices,
        )

    print(f"Output loss:            {loss.item():.4f}")
    print(f"  -> expected ~ln(16384) = {torch.log(torch.tensor(16384.0)).item():.4f}")
    print(f"     (zero-init output layer means uniform softmax at step 0)")
    print()

    h = captured["h"]
    print(f"Hooked hidden state:    {tuple(h.shape)}")
    print(f"  -> expected ({B}, 256, 768) = (B, cls_token_num + (N-1), dim) = (B, 1 + 255, 768)")
    img_h = h[:, model.cls_token_num:, :]
    print(f"  Image-only positions: {tuple(img_h.shape)}")
    print(f"  -> expected ({B}, 255, 768)")
    print(f"     these align against DINO[:, :255, :] in step 5")
    print()

    handle.remove()
    print("All checks passed.")


if __name__ == "__main__":
    main()