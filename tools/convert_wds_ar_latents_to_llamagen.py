import argparse
import io
import tarfile
import time
from pathlib import Path

import numpy as np


DEFAULT_NUM_SAMPLES = 1_281_167


def iter_tar_samples(tar_path: Path, latent_field: str):
    suffix = f".{latent_field}"
    pending = {}

    # Stream through the tar file once instead of materializing the full member
    # list with `getnames()`. This is substantially faster on large shard sets.
    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            if not member.isfile():
                continue

            file_obj = tf.extractfile(member)
            if file_obj is None:
                continue

            name = member.name
            if name.endswith(suffix):
                prefix = name[:-len(suffix)]
                latent = np.load(io.BytesIO(file_obj.read()), allow_pickle=False)
                item = pending.setdefault(prefix, {})
                item["latent"] = latent
            elif name.endswith(".cls"):
                prefix = name[:-4]
                label = int(file_obj.read().decode("utf-8").strip())
                item = pending.setdefault(prefix, {})
                item["cls"] = label
            else:
                continue

            item = pending.get(prefix)
            if item is not None and "latent" in item and "cls" in item:
                yield prefix, item["latent"], item["cls"]
                del pending[prefix]

    if pending:
        first_missing = next(iter(pending))
        raise FileNotFoundError(f"Incomplete sample {first_missing} in {tar_path}")


def convert_dataset(source_dir: str, dest_dir: str, image_size: int, latent_field: str):
    source_path = Path(source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Source path does not exist: {source_dir}")

    tar_paths = sorted(source_path.glob("*.tar"))
    if not tar_paths:
        raise RuntimeError(f"No .tar files found in: {source_dir}")

    codes_dir = Path(dest_dir) / f"imagenet{image_size}_codes"
    labels_dir = Path(dest_dir) / f"imagenet{image_size}_labels"
    codes_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    start_time = time.time()
    for tar_idx, tar_path in enumerate(tar_paths):
        for _, latent, label in iter_tar_samples(tar_path, latent_field):
            latent = np.asarray(latent)
            if latent.ndim != 2:
                raise ValueError(
                    f"Expected 2D latent grid for sample {sample_idx}, got shape {latent.shape}"
                )

            # LlamaGen training ultimately feeds these values into an embedding layer,
            # so store them as int64 token ids. Add explicit batch/augmentation axes to
            # mirror the format written by `extract_codes_c2i.py`.
            token_ids = latent.astype(np.int64, copy=False).reshape(1, 1, -1)
            class_id = np.asarray([label], dtype=np.int64)

            np.save(codes_dir / f"{sample_idx}.npy", token_ids)
            np.save(labels_dir / f"{sample_idx}.npy", class_id)
            sample_idx += 1

        if (tar_idx + 1) % 50 == 0 or tar_idx + 1 == len(tar_paths):
            elapsed = max(time.time() - start_time, 1e-6)
            rate = sample_idx / elapsed
            print(
                f"Processed {tar_idx + 1}/{len(tar_paths)} shards, "
                f"{sample_idx} samples, {rate:.1f} samples/s"
            )

    print(f"Done. Wrote {sample_idx} samples to {dest_dir}")
    print(f"Codes:  {codes_dir}")
    print(f"Labels: {labels_dir}")

    if sample_idx != DEFAULT_NUM_SAMPLES:
        print(
            "Warning: LlamaGen's ImageNet loader assumes 1,281,167 samples. "
            f"You wrote {sample_idx}. If training fails, update dataset/imagenet.py accordingly."
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert WDS tar shards with .ar_latent.npy + .cls into LlamaGen c2i code folders"
    )
    parser.add_argument("--source-dir", type=str, required=True, help="Directory containing *.tar shards")
    parser.add_argument("--dest-dir", type=str, required=True, help="Output directory used as --code-path")
    parser.add_argument("--image-size", type=int, default=256, help="Target LlamaGen image size")
    parser.add_argument(
        "--latent-field",
        type=str,
        default="ar_latent.npy",
        help="Sample field containing discrete AR token ids inside each tar shard",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert_dataset(
        source_dir=args.source_dir,
        dest_dir=args.dest_dir,
        image_size=args.image_size,
        latent_field=args.latent_field,
    )
