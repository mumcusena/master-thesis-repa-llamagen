"""
precompute_fid_stats.py

One-time script.  Builds a custom clean-fid statistics file from a subset of
real ImageNet validation images.  After this runs once, every FID computation
during training uses this file as the reference distribution.

Usage:
    python precompute_fid_stats.py \
        --imagenet-val /export/group/datasets/ILSVRC/ILSVRC2012_validation \
        --num-images 10000 \
        --custom-name imagenet256_val10k \
        --seed 0

Time on Pascal: ~10-15 min for 10k images.  Output: clean-fid registers the
stats internally under `custom_name`; from then on you call
    fid.compute_fid(<your_samples_dir>, dataset_name=custom_name,
                    mode="clean", dataset_split="custom")
and it works.

The stats file is saved to
    ~/miniconda3/envs/repa/lib/python3.9/site-packages/cleanfid/stats/<custom_name>_clean_custom_na.npz
which we copy to a stable location under your user folder for safety.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from PIL import Image
from cleanfid import fid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--imagenet-val", required=True,
                   help="Path to a directory of ImageNet validation images. "
                        "Can be a flat directory of .JPEG files or a "
                        "directory of per-class subdirs.")
    p.add_argument("--num-images", type=int, default=10000,
                   help="How many images to sample for the reference set.  "
                        "5000-10000 is a reasonable tradeoff for tracking-FID; "
                        "the standard ADM headline FID uses 50000.")
    p.add_argument("--custom-name", default="imagenet256_val10k",
                   help="Name to register the stats under.  Use the same name "
                        "in eval_during_training.py.")
    p.add_argument("--image-size", type=int, default=256,
                   help="Resize images to this resolution before stats.")
    p.add_argument("--seed", type=int, default=0,
                   help="Random seed for image subsampling.")
    p.add_argument("--workdir", default="~/eval_assets/fid_ref_workdir",
                   help="Temporary directory for the resized image subset.  "
                        "Deleted after the stats are computed.")
    p.add_argument("--backup-dir", default="~/eval_assets/fid_stats_backup",
                   help="Where to also save a copy of the .npz stats file "
                        "(in case the env site-packages dir gets wiped).")
    p.add_argument("--keep-workdir", action="store_true",
                   help="Don't delete the resized image subset after stats. "
                        "Useful if you also want to compute folder-vs-folder "
                        "FID later.")
    return p.parse_args()


def collect_image_paths(root: Path) -> list[Path]:
    """Recursively gather all .JPEG/.jpg/.png files under root."""
    exts = {".jpeg", ".jpg", ".JPEG", ".JPG", ".png", ".PNG"}
    paths = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in exts:
            paths.append(p)
    return paths


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir).expanduser()
    backup_dir = Path(args.backup_dir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    backup_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Check if these stats already exist; if so, exit early.
    # ------------------------------------------------------------------
    if fid.test_stats_exists(args.custom_name, mode="clean"):
        print(f"[fid-precompute] Stats '{args.custom_name}' already exist.")
        print(f"[fid-precompute] If you want to recompute, run:")
        print(f"    python -c \"from cleanfid import fid; "
              f"fid.remove_custom_stats('{args.custom_name}', mode='clean')\"")
        print(f"[fid-precompute] Then re-run this script.")
        return

    # ------------------------------------------------------------------
    # Sample N image paths.
    # ------------------------------------------------------------------
    print(f"[fid-precompute] scanning {args.imagenet_val} for images...")
    all_paths = collect_image_paths(Path(args.imagenet_val))
    print(f"[fid-precompute] found {len(all_paths)} images total")
    if len(all_paths) < args.num_images:
        raise RuntimeError(
            f"Only {len(all_paths)} images found, need {args.num_images}"
        )
    rng = random.Random(args.seed)
    sampled = rng.sample(all_paths, args.num_images)
    print(f"[fid-precompute] sampled {len(sampled)} images with seed {args.seed}")

    # ------------------------------------------------------------------
    # Resize each to 256x256 (center-crop the short side first) and write
    # to the workdir.  clean-fid expects a folder of same-shape images.
    # ------------------------------------------------------------------
    print(f"[fid-precompute] resizing to {args.image_size}x{args.image_size} "
          f"and writing to {workdir} ...")
    for i, src in enumerate(sampled):
        try:
            img = Image.open(src).convert("RGB")
            # Center-crop to square, then resize.  Matches the ADM/LlamaGen
            # standard preprocessing of "resize-and-center-crop" at 256.
            w, h = img.size
            s = min(w, h)
            left = (w - s) // 2
            top = (h - s) // 2
            img = img.crop((left, top, left + s, top + s))
            img = img.resize(
                (args.image_size, args.image_size),
                Image.LANCZOS,
            )
            out_path = workdir / f"{i:06d}.png"
            img.save(out_path)
        except Exception as e:
            print(f"[fid-precompute] skipping {src}: {e}")
        if (i + 1) % 500 == 0:
            print(f"[fid-precompute]   {i + 1} / {len(sampled)} resized")

    # ------------------------------------------------------------------
    # Compute and register stats.
    # ------------------------------------------------------------------
    print(f"[fid-precompute] computing Inception stats over {workdir} ...")
    fid.make_custom_stats(args.custom_name, str(workdir), mode="clean")
    print(f"[fid-precompute] registered as '{args.custom_name}' (mode=clean)")

    # ------------------------------------------------------------------
    # Locate the stats file clean-fid wrote and copy it to backup_dir.
    # ------------------------------------------------------------------
    try:
        import cleanfid
        cleanfid_root = Path(cleanfid.__file__).parent
        stats_path = cleanfid_root / "stats" / f"{args.custom_name}_clean_custom_na.npz"
        if stats_path.exists():
            backup_path = backup_dir / stats_path.name
            shutil.copy2(stats_path, backup_path)
            print(f"[fid-precompute] backed up stats to {backup_path}")
        else:
            print(f"[fid-precompute] WARN: expected stats file at "
                  f"{stats_path} but didn't find it.  Stats are still "
                  f"registered in clean-fid; backup just skipped.")
    except Exception as e:
        print(f"[fid-precompute] backup failed (non-fatal): {e}")

    # ------------------------------------------------------------------
    # Cleanup unless told otherwise.
    # ------------------------------------------------------------------
    if args.keep_workdir:
        print(f"[fid-precompute] keeping resized images at {workdir}")
    else:
        print(f"[fid-precompute] removing {workdir} ...")
        shutil.rmtree(workdir, ignore_errors=True)

    print(f"[fid-precompute] done.  Use dataset_name='{args.custom_name}' "
          f"in compute_fid calls.")


if __name__ == "__main__":
    main()