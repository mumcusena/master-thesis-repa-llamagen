"""Step 4C: Data loader for the dual-latent shards.

Yields batches of dicts:
    'cls'         : (B,)        long, ImageNet class labels (0..999)
    'ar_latent'   : (B, 256)    long, LlamaGen VQ token indices, raster order
    'dino_latent' : (B, 256, D) float32, DINOv2 patch features (D=1024 for DINOv2-L)

Run `python data.py --shards /path/to/shards --batch-size 4` to test.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
import webdataset as wds


def decode_sample(sample: dict) -> dict:
    """Convert one raw webdataset sample (bytes) into tensors.

    Webdataset gives us a dict where keys are file extensions (everything
    after the first dot in the filename inside the tar). For each shard
    sample your supervisor saved:
        cls              -> b'844'        (raw 3-byte string)
        ar_latent.npy    -> 640-byte .npy (uint16 array of shape (16,16))
        dino_latent.npy  -> ~512KB .npy   (float16 array of shape (16,16,1024))
    """
    out = {}

    # Class label: ASCII bytes like b'844\n'. Decode and parse.
    cls_bytes = sample["cls"]
    if isinstance(cls_bytes, (bytes, bytearray)):
        out["cls"] = torch.tensor(int(cls_bytes.decode().strip()), dtype=torch.long)
    else:
        out["cls"] = torch.tensor(int(cls_bytes), dtype=torch.long)

    # AR latent: (16, 16) uint16. Flatten to (256,) and cast to long for nn.Embedding.
    ar = np.load(io.BytesIO(sample["ar_latent.npy"]))
    assert ar.shape == (16, 16), f"unexpected AR shape {ar.shape}; expected (16, 16)"
    out["ar_latent"] = torch.from_numpy(ar.astype(np.int64).reshape(-1).copy())  # (256,)

    # DINO latent: (16, 16, D) float16. Flatten to (256, D), keep float16 here.
    # We'll cast to float32/bfloat16 in the training loop right before the loss.
    dino = np.load(io.BytesIO(sample["dino_latent.npy"]))
    assert dino.ndim == 3 and dino.shape[:2] == (16, 16), \
        f"unexpected DINO shape {dino.shape}; expected (16, 16, D)"
    D = dino.shape[2]
    out["dino_latent"] = torch.from_numpy(dino.reshape(-1, D).copy())  # (256, D), still fp16

    return out


def collate(samples: list[dict]) -> dict:
    """Stack a list of decoded samples into a batched dict."""
    return {
        "cls":         torch.stack([s["cls"]         for s in samples], dim=0),
        "ar_latent":   torch.stack([s["ar_latent"]   for s in samples], dim=0),
        "dino_latent": torch.stack([s["dino_latent"] for s in samples], dim=0),
    }


def find_shards(root: str) -> list[str]:
    """Return a sorted list of shard .tar files under root."""
    p = Path(root)
    if p.is_dir():
        shards = sorted(str(x) for x in p.glob("*.tar"))
        if not shards:
            raise FileNotFoundError(f"No .tar shards found under {root}")
        return shards
    raise FileNotFoundError(f"{root} is not a directory")


def make_dataloader(
    shards_root: str,
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle_buffer: int = 1000,
):
    """Build a webdataset-backed iterable that yields batched dicts."""
    shards = find_shards(shards_root)

    pipeline = (
        wds.WebDataset(shards, shardshuffle=True, empty_check=False, resampled=True)
        .shuffle(shuffle_buffer)
        .map(decode_sample)
        .batched(batch_size, collation_fn=collate, partial=False)
    )

    loader = torch.utils.data.DataLoader(
        pipeline,
        batch_size=None,           # batching is done inside the pipeline
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader


# ---------- self-test ----------

def _self_test(shards_root: str, batch_size: int = 4):
    print("=" * 60)
    print("Step 4C: Data loader self-test")
    print("=" * 60)

    shards = find_shards(shards_root)
    print(f"Found {len(shards)} shards. First: {shards[0]}")
    print()

    loader = make_dataloader(shards_root, batch_size=batch_size, num_workers=0)
    batch = next(iter(loader))

    print("First batch:")
    for k, v in batch.items():
        shape_str = str(tuple(v.shape))
        dtype_str = str(v.dtype)
        print(f"  {k:13s}  shape={shape_str:20s}  dtype={dtype_str:14s}  "
              f"min={v.min().item():>10.4f}  max={v.max().item():>10.4f}")
    print()

    # Sanity assertions: shapes and ranges.
    assert batch["cls"].shape == (batch_size,)
    assert batch["ar_latent"].shape == (batch_size, 256)
    assert batch["ar_latent"].dtype == torch.long
    assert batch["dino_latent"].shape[:2] == (batch_size, 256)
    assert batch["cls"].max() < 1000, "ImageNet class > 999?"
    assert batch["ar_latent"].max() < 16384, "AR token >= vocab_size?"
    assert batch["ar_latent"].min() >= 0, "AR token < 0?"

    print("All assertions passed.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shards",
        default="/export/scratch/ra23mar/data/imagenet_dual_latents_wds_train",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    _self_test(args.shards, args.batch_size)