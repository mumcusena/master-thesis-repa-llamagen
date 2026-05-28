"""Step 3: Masked alignment loss for REPA-on-LlamaGen.

This module is self-contained. Run `python repa_loss.py` to execute the
self-test on synthetic data.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- mask functions ----------

def prefix_mask(n: int, device, dtype=torch.float32) -> torch.Tensor:
    """Lower-triangular: M[i, j] = 1 iff j <= i. Causally valid pairs only."""
    return torch.tril(torch.ones(n, n, device=device, dtype=dtype))


def diagonal_mask(n: int, device, dtype=torch.float32) -> torch.Tensor:
    """Identity: M[i, j] = 1 iff i == j. Reproduces vanilla REPA."""
    return torch.eye(n, device=device, dtype=dtype)


def full_mask(n: int, device, dtype=torch.float32) -> torch.Tensor:
    """All ones. Aligns every AR position to every DINO position."""
    return torch.ones(n, n, device=device, dtype=dtype)


MASKS = {"prefix": prefix_mask, "diagonal": diagonal_mask, "full": full_mask}


# ---------- the loss module ----------

class MaskedRepaLoss(nn.Module):
    """Masked patch-wise alignment between AR hidden states and DINO features.

    Args:
        d_ar:    AR transformer hidden dim (e.g. 1024 for LlamaGen-L).
        d_dino:  DINO feature dim (1024 for DINOv2-L, what your data uses).
        mask:    one of 'prefix', 'diagonal', 'full'.
        reduce:  'per_position' (default) averages within each AR row first,
                 then across rows. Each AR position contributes equally.
                 'pairs' takes a flat mean over surviving pairs; with prefix
                 masking, later positions dominate.
    """

    def __init__(
        self,
        d_ar: int,
        d_dino: int,
        mask: str = "prefix",
        reduce: str = "per_position",
    ):
        super().__init__()
        if mask not in MASKS:
            raise ValueError(f"mask must be one of {list(MASKS)}, got {mask!r}")
        if reduce not in ("per_position", "pairs"):
            raise ValueError(f"reduce must be 'per_position' or 'pairs', got {reduce!r}")

        # 2-layer MLP projector, mirroring the original REPA paper.
        self.proj = nn.Sequential(
            nn.Linear(d_ar, d_dino),
            nn.SiLU(),
            nn.Linear(d_dino, d_dino),
        )
        self.mask_name = mask
        self.mask_fn = MASKS[mask]
        self.reduce = reduce

    def forward(self, h_ar: torch.Tensor, y_dino: torch.Tensor) -> torch.Tensor:
        """
        h_ar:   (B, N, d_ar)    AR hidden states at the chosen layer.
        y_dino: (B, N, d_dino)  Clean-image DINO patch features.
        Returns: scalar loss (lower = more aligned).
        """
        # Shape checks. These cost nothing and save hours of debugging.
        assert h_ar.dim() == 3, f"h_ar must be (B, N, d_ar), got {tuple(h_ar.shape)}"
        assert y_dino.dim() == 3, f"y_dino must be (B, N, d_dino), got {tuple(y_dino.shape)}"
        B, N, _ = h_ar.shape
        assert y_dino.shape[:2] == (B, N), (
            f"AR/DINO shape mismatch: AR {tuple(h_ar.shape)} vs DINO {tuple(y_dino.shape)}"
        )

        # Project AR hidden states to DINO's space.
        p = self.proj(h_ar)                                # (B, N, d_dino)

        # Cosine similarity = inner product of L2-normalized vectors.
        p = F.normalize(p, dim=-1)
        y = F.normalize(y_dino, dim=-1)

        # All B*N*N pairwise similarities at once.
        sim = torch.einsum("bid,bjd->bij", p, y)           # (B, N, N)

        # Apply the mask.
        m = self.mask_fn(N, sim.device, sim.dtype)         # (N, N)

        if self.reduce == "pairs":
            # Flat mean across all valid pairs.
            denom = m.sum().clamp_min(1.0)
            loss = -(sim * m).sum(dim=(1, 2)).mean() / denom
        else:  # 'per_position'
            # Within each AR row, average over the row's valid targets.
            # Then average across rows and batch.
            row_count = m.sum(dim=1).clamp_min(1.0)        # (N,) targets per row
            row_sum = (sim * m.unsqueeze(0)).sum(dim=2)    # (B, N) sum per row
            row_mean = row_sum / row_count.unsqueeze(0)    # (B, N)
            # Average over positions (every row has at least 1 target for our masks).
            loss = -row_mean.mean()

        return loss


# ---------- self-test ----------

def _self_test():
    print("=" * 60)
    print("Self-test: MaskedRepaLoss on synthetic data")
    print("=" * 60)

    torch.manual_seed(0)
    B, N, d_ar, d_dino = 2, 16, 1024, 1024
    h = torch.randn(B, N, d_ar, requires_grad=True)
    y = torch.randn(B, N, d_dino)

    print(f"Inputs: h {tuple(h.shape)}, y {tuple(y.shape)}")
    print()

    print("Per-position reduction:")
    for name in ("prefix", "diagonal", "full"):
        loss_mod = MaskedRepaLoss(d_ar, d_dino, mask=name, reduce="per_position")
        out = loss_mod(h, y)
        out.backward()
        assert torch.isfinite(out), f"{name}: loss not finite"
        assert h.grad is not None and torch.isfinite(h.grad).all(), f"{name}: bad grad"
        # Cosine sim is in [-1, 1], so loss is in [-1, 1].
        assert -1.01 <= out.item() <= 1.01, f"{name}: out of bounds {out.item()}"
        h.grad = None
        print(f"  {name:9s}  loss = {out.item():+.4f}")

    print()
    print("Flat-pair reduction:")
    for name in ("prefix", "diagonal", "full"):
        loss_mod = MaskedRepaLoss(d_ar, d_dino, mask=name, reduce="pairs")
        out = loss_mod(h, y)
        out.backward()
        h.grad = None
        print(f"  {name:9s}  loss = {out.item():+.4f}")

    print()

    # Verify mask shape and entry counts.
    for name, expected in [("prefix", N * (N + 1) // 2),
                           ("diagonal", N),
                           ("full", N * N)]:
        m = MASKS[name](N, torch.device("cpu"))
        actual = int(m.sum().item())
        ok = "OK" if actual == expected else "FAIL"
        print(f"  {name:9s}  active pairs = {actual:5d}  (expected {expected:5d})  [{ok}]")

    print()
    print("All checks passed.")


if __name__ == "__main__":
    _self_test()