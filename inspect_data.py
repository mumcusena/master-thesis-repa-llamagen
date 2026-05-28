"""Step 1: Inspect one sample from the dual-latent shards."""
import io
import numpy as np
import webdataset as wds

SHARDS = "/export/scratch/ra23mar/data/imagenet_dual_latents_wds_train"

# Find one shard file
import glob, os
shard_files = sorted(glob.glob(os.path.join(SHARDS, "*.tar")))
print(f"Found {len(shard_files)} shard files")
print(f"First shard: {shard_files[0]}")
print()

# Open just one shard, no shuffling, take the first sample
ds = wds.WebDataset(shard_files[0], shardshuffle=False)
sample = next(iter(ds))

print("Keys in one sample:")
for k in sorted(sample.keys()):
    v = sample[k]
    size = len(v) if isinstance(v, (bytes, bytearray)) else "n/a"
    print(f"  {k:25s}  ({size} bytes)")
print()

# Decode the .npy arrays
ar = np.load(io.BytesIO(sample["ar_latent.npy"]))
dino = np.load(io.BytesIO(sample["dino_latent.npy"]))

print("AR latent:")
print(f"  shape:  {ar.shape}")
print(f"  dtype:  {ar.dtype}")
print(f"  min:    {ar.min()}")
print(f"  max:    {ar.max()}")
print()
print("DINO latent:")
print(f"  shape:  {dino.shape}")
print(f"  dtype:  {dino.dtype}")
print(f"  mean:   {dino.mean():.4f}")
print(f"  std:    {dino.std():.4f}")
print()

# Class label
cls_bytes = sample.get("cls", b"")
if isinstance(cls_bytes, (bytes, bytearray)):
    print(f"Class:  {cls_bytes.decode().strip()}")
else:
    print(f"Class:  {cls_bytes}")