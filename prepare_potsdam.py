#!/usr/bin/env python3
"""Prepare ISPRS Potsdam RGB images and labels from separate input folders.

Example for all 38 available labeled tiles:
    python prepare_potsdam.py --images-dir /path/to/RGB --labels-dir /path/to/Labels --expected-tiles 38

The script scans both input folders recursively. It matches each
``top_potsdam_X_Y_RGB.tif`` with ``top_potsdam_X_Y_label.tif`` (or
``..._label_noBoundary.tif``), then copies both into a *tile-level*
training / validation split. The default 20% validation split yields
30 training + 8 validation tiles if all 38 labeled tiles are available.

Both label variants are accepted; when both exist, the regular ``_label``
variant is preferred. The label pixels are preserved exactly. Output
mask filenames are normalized to ``*_label.tif`` for compatibility with
GeoSeg/tools/potsdam_patch_split.py (using --rgb-image, without --eroded).

GeoSeg calls the validation folders ``test_images`` and ``test_masks``;
these are **not** the official independent ISPRS benchmark test set.

For backward compatibility, --source can still replace both inputs
when images and labels are stored together in one folder.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

IMAGE_RE = re.compile(r"^(top_potsdam_\d+_\d+)_RGB\.(?:tif|tiff)$", re.IGNORECASE)
LABEL_RE = re.compile(
    r"^(top_potsdam_\d+_\d+)_label(_noBoundary)?\.(?:tif|tiff)$",
    re.IGNORECASE,
)


def collect_images(root: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        match = IMAGE_RE.fullmatch(path.name)
        if match:
            tile = match.group(1).lower()
            if tile in images:
                raise ValueError(f"Duplicate RGB tile {tile}:\n  {images[tile]}\n  {path}")
            images[tile] = path
    return images


def collect_labels(root: Path) -> dict[str, Path]:
    # Prefer full labels over noBoundary labels if both variants exist.
    labels: dict[str, tuple[Path, int]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        match = LABEL_RE.fullmatch(path.name)
        if match:
            tile = match.group(1).lower()
            priority = 0 if match.group(2) else 1
            previous = labels.get(tile)
            if previous is not None and previous[1] == priority:
                raise ValueError(f"Duplicate label variant for {tile}:\n  {previous[0]}\n  {path}")
            if previous is None or priority > previous[1]:
                labels[tile] = (path, priority)
    return {tile: entry[0] for tile, entry in labels.items()}


def format_missing(tiles: set[str]) -> str:
    names = sorted(tiles)
    return ", ".join(names[:12]) + (f" ... (+{len(names) - 12} more)" if len(names) > 12 else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images-dir", "--images", dest="images_dir", type=Path,
                        help="Folder containing RGB orthophotos (recursive scan)")
    parser.add_argument("--labels-dir", "--labels", dest="labels_dir", type=Path,
                        help="Folder containing corresponding masks (recursive scan)")
    parser.add_argument("--source", type=Path,
                        help="Legacy option: images and labels are both in this folder")
    parser.add_argument("--output", type=Path, default=Path("data/potsdam"),
                        help="Output folder for GeoSeg (default: data/potsdam)")
    parser.add_argument("--val-fraction", type=float, default=0.20,
                        help="Fraction of original tiles for validation (default: 0.20)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random split seed (default: 42)")
    parser.add_argument("--max-tiles", type=int, default=0,
                        help="Use only N matching tile pairs (0 means all; default: 0)")
    parser.add_argument("--expected-tiles", type=int, default=None,
                        help="Require exactly this many matched pairs, e.g. 38")
    parser.add_argument("--allow-unmatched", action="store_true",
                        help="Allow extra image or label files without a counterpart")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace previously copied original TIFFs and split manifest")
    args = parser.parse_args()

    if args.source is not None:
        if args.images_dir is not None or args.labels_dir is not None:
            parser.error("Use either --source or both --images-dir and --labels-dir, not both.")
        images_dir = labels_dir = args.source
    else:
        if args.images_dir is None or args.labels_dir is None:
            parser.error("Supply both --images-dir and --labels-dir (or use --source).")
        images_dir, labels_dir = args.images_dir, args.labels_dir

    for kind, folder in (("RGB image", images_dir), ("label", labels_dir)):
        if not folder.is_dir():
            parser.error(f"{kind} input folder does not exist: {folder}")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be strictly between 0 and 1.")
    if args.max_tiles < 0 or args.max_tiles == 1:
        parser.error("--max-tiles must be 0 or at least 2.")
    if args.expected_tiles is not None and args.expected_tiles < 2:
        parser.error("--expected-tiles must be at least 2.")

    try:
        images = collect_images(images_dir)
        labels = collect_labels(labels_dir)
    except ValueError as exc:
        parser.error(str(exc))

    only_images = set(images) - set(labels)
    only_labels = set(labels) - set(images)
    print(f"Found {len(images)} RGB tiles in: {images_dir}")
    print(f"Found {len(labels)} labeled tiles in: {labels_dir}")
    if only_images:
        print(f"Images without labels ({len(only_images)}): {format_missing(only_images)}")
    if only_labels:
        print(f"Labels without images ({len(only_labels)}): {format_missing(only_labels)}")
    if (only_images or only_labels) and not args.allow_unmatched:
        parser.error("Not every RGB tile has a label (or vice versa). Check filenames, "
                     "or use --allow-unmatched to process matched pairs only.")

    tiles = sorted(set(images) & set(labels))
    if args.max_tiles:
        tiles = tiles[:args.max_tiles]
    if len(tiles) < 2:
        parser.error("Fewer than 2 matched pairs found. Expected names like "
                     "top_potsdam_2_10_RGB.tif and top_potsdam_2_10_label.tif.")
    if args.expected_tiles is not None and len(tiles) != args.expected_tiles:
        parser.error(f"Expected {args.expected_tiles} matched pairs, found {len(tiles)}.")

    shuffled = tiles.copy()
    random.Random(args.seed).shuffle(shuffled)
    n_val = max(1, min(len(shuffled) - 1, round(len(shuffled) * args.val_fraction)))
    validation = set(shuffled[:n_val])

    output_dirs = {
        "train_images": args.output / "train_images",
        "train_masks": args.output / "train_masks",
        "test_images": args.output / "test_images",
        "test_masks": args.output / "test_masks",
    }
    previous_files = [
        file for folder in output_dirs.values() if folder.is_dir()
        for file in folder.glob("top_potsdam_*.tif") if file.is_file()
    ]
    manifest_path = args.output / "split_manifest.json"
    if (previous_files or manifest_path.exists()) and not args.overwrite:
        parser.error("Output already contains prepared TIFFs or a split_manifest.json. "
                     "Choose a fresh --output or add --overwrite. "
                     "If you already made image patches, regenerate them after changing the split.")

    if args.overwrite:
        for file in previous_files:
            # Only remove the original source copies created by this script.
            if IMAGE_RE.fullmatch(file.name) or LABEL_RE.fullmatch(file.name):
                file.unlink()

    for folder in output_dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    manifest = {
        "images_dir": str(images_dir.resolve()),
        "labels_dir": str(labels_dir.resolve()),
        "seed": args.seed,
        "validation_fraction": args.val_fraction,
        "total_tiles": len(tiles),
        "train": [],
        "validation": [],
        "note": "The 'test' folders are a custom tile-level validation holdout, not the official ISPRS benchmark test set.",
    }
    for tile in shuffled:
        split = "test" if tile in validation else "train"
        image_target = output_dirs[f"{split}_images"] / f"{tile}_RGB.tif"
        label_target = output_dirs[f"{split}_masks"] / f"{tile}_label.tif"
        shutil.copy2(images[tile], image_target)
        shutil.copy2(labels[tile], label_target)
        manifest["validation" if split == "test" else "train"].append({
            "tile": tile,
            "image": str(images[tile].resolve()),
            "label": str(labels[tile].resolve()),
        })

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Prepared {len(tiles)} matched tile pairs: {len(tiles) - n_val} training, {n_val} validation")
    print(f"Output folders: {args.output}")
    print(f"Split manifest: {manifest_path}")
    print("Labels were copied without pixel changes; only filenames were normalized.")
    print("Important: the 'test' folders are a local validation holdout, not the official benchmark test set.")
    if args.overwrite:
        print("If older image patches already exist, delete and regenerate those patch folders.")


if __name__ == "__main__":
    main()
