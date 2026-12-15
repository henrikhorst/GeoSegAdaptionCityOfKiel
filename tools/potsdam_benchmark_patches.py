#!/usr/bin/env python3
"""Make aligned GeoSeg-compatible patches for the fixed Potsdam benchmark.

Replicates the upstream layout and whole-tile horizontal/vertical training flips.
Unlike the upstream RGB padding, padding is explicitly the class-index ignore value 6.
Exact label colors are the default. Use --color-tolerance explicitly to repair
near-palette RGB values and --check-labels for a read-only preflight.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

# Import our preparation module regardless of the current working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_potsdam import PROTOCOL, SPLITS, tile_sort

PATCH_SIZE = 1024
IGNORE = 6
# ISPRS RGB annotation colors, in GeoSeg class order.
COLORS = (
    (255, 255, 255),
    (0, 0, 255),
    (0, 255, 255),
    (0, 255, 0),
    (255, 255, 0),
    (255, 0, 0),
    (0, 0, 0),
)
# GeoSeg visualization uses orange for cars; annotation TIFFs use yellow.
DISPLAY_COLORS = np.asarray(COLORS[:4] + ((255, 204, 0),) + COLORS[5:], dtype=np.uint8)


def rgb_to_indices(rgb, color_tolerance=0, stats=None):
    """Decode the seven binary RGB palette colors in bounded-memory chunks.

    With an explicit tolerance, each RGB channel must lie within that many
    levels of its unique nearest endpoint (0 or 255). The unused magenta
    corner is always rejected. Tolerance is limited to 127 so the allowed
    neighborhoods cannot overlap. No out-of-tolerance color is guessed.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB annotation, got {rgb.shape}, {rgb.dtype}")
    if not 0 <= color_tolerance <= 127:
        raise ValueError("Color tolerance must be between 0 and 127.")
    lookup = np.full(8, 255, dtype=np.uint8)
    for index, (r, g, b) in enumerate(COLORS):
        lookup[(r // 255) * 4 + (g // 255) * 2 + b // 255] = index
    result = np.empty(rgb.shape[:2], dtype=np.uint8)
    changed_count = 0
    max_deviation = 0
    changed_by_class = np.zeros(len(COLORS), dtype=np.int64)
    for y in range(0, rgb.shape[0], 256):
        block = rgb[y : y + 256]
        code = (
            (block[..., 0] >= 128).astype(np.uint8) * 4
            + (block[..., 1] >= 128).astype(np.uint8) * 2
            + (block[..., 2] >= 128).astype(np.uint8)
        )
        mapped = lookup[code]
        deviation = np.minimum(block, 255 - block).max(axis=2)
        invalid = (mapped == 255) | (deviation > color_tolerance)
        if np.any(invalid):
            examples = np.unique(block[invalid][:1000], axis=0)[:10]
            raise ValueError(
                f"Unknown annotation colors (first 10): {examples.tolist()}; "
                f"color tolerance={color_tolerance}. "
                "Colors outside the tolerance or near unused magenta are not assigned a class."
            )
        changed = deviation != 0
        n = int(np.count_nonzero(changed))
        changed_count += n
        if deviation.size:
            max_deviation = max(max_deviation, int(deviation.max()))
        if n:
            changed_by_class += np.bincount(mapped[changed], minlength=len(COLORS))
        result[y : y + 256] = mapped
    if stats is not None:
        stats.update(
            total_pixels=int(result.size),
            corrected_pixels=changed_count,
            corrected_fraction=changed_count / result.size if result.size else 0.0,
            max_channel_deviation=max_deviation,
            corrected_pixels_by_class=changed_by_class.tolist(),
        )
    return result


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode not in ("RGB", "RGBA", "P"):
            raise ValueError(f"Expected a color TIFF, got {image.mode}: {path}")
        return np.array(image.convert("RGB"))


def patch_at(array, y, x, size, fill):
    part = array[y : y + size, x : x + size]
    result = np.full((size, size) + array.shape[2:], fill, dtype=array.dtype)
    result[: part.shape[0], : part.shape[1]] = part
    return result


def read_label(path, color_tolerance, stats):
    try:
        indices = rgb_to_indices(read_rgb(path), color_tolerance, stats)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if stats["corrected_pixels"]:
        print(
            f"  {path.name}: corrected {stats['corrected_pixels']:,} / "
            f"{stats['total_pixels']:,} pixels ({stats['corrected_fraction']:.4%}), "
            f"max channel deviation={stats['max_channel_deviation']}, "
            f"corrected to ignore={stats['corrected_pixels_by_class'][IGNORE]:,}",
            flush=True,
        )
    return indices


def load_tile_masks(root, split, tile, color_tolerance):
    stem = f"top_potsdam_{tile}"
    stats = {"full": {}}
    full = read_label(
        root / f"{split}_masks" / f"{stem}_label.tif", color_tolerance, stats["full"]
    )
    eroded = None
    if split == "test":
        stats["eroded"] = {}
        eroded = read_label(
            root / "test_masks_eroded" / f"{stem}_label_noBoundary.tif",
            color_tolerance,
            stats["eroded"],
        )
        if eroded.shape != full.shape:
            raise ValueError(f"Full and eroded dimensions differ for {tile}")
        mismatch = (eroded != IGNORE) & (eroded != full)
        n = int(np.count_nonzero(mismatch))
        if n:
            raise ValueError(
                f"Eroded labels disagree with full labels away from ignored boundaries: "
                f"{tile}: {n:,} pixels. Inspect both source masks; no automatic overwrite."
            )
    return full, eroded, stats


def make_tile(root, stage, split, tile, size=PATCH_SIZE, color_tolerance=0):
    stem = f"top_potsdam_{tile}"
    full, eroded, stats = load_tile_masks(root, split, tile, color_tolerance)
    image = read_rgb(root / f"{split}_images" / f"{stem}_RGB.tif")
    if image.shape[:2] != full.shape:
        raise ValueError(f"Image and label dimensions differ for {tile}")
    h, w = full.shape
    variants = [(image, full)]
    if split == "train":
        variants.extend([(image[:, ::-1], full[:, ::-1]), (image[::-1], full[::-1])])
    count = 0
    for augmentation, (img, mask) in enumerate(variants):
        for k, (y, x) in enumerate(
            (y, x) for y in range(0, h, size) for x in range(0, w, size)
        ):
            name = f"{stem}_{augmentation}_{k}"
            img_patch = patch_at(img, y, x, size, 0)
            mask_patch = patch_at(mask, y, x, size, IGNORE)
            Image.fromarray(img_patch).save(stage / "images_1024" / f"{name}.tif")
            Image.fromarray(mask_patch).save(stage / "masks_1024" / f"{name}.png")
            if eroded is not None:
                eroded_patch = patch_at(eroded, y, x, size, IGNORE)
                Image.fromarray(eroded_patch).save(
                    stage / "masks_1024_eroded" / f"{name}.png"
                )
                Image.fromarray(DISPLAY_COLORS[mask_patch]).save(
                    stage / "masks_1024_rgb" / f"{name}.png"
                )
            count += 1
    return count, [h, w], stats


def validate_manifest(root):
    manifest = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError(
            "Expected the fixed benchmark split manifest. Run prepare_potsdam.py first."
        )
    for split, ids in SPLITS.items():
        entries = manifest["splits"][split]
        if len(entries) != len(ids) or {e["tile_id"] for e in entries} != ids:
            raise ValueError(f"Invalid manifest split: {split}")


def check_labels(root, color_tolerance=0):
    """Read and validate all labels, without producing or modifying files."""
    root = Path(root).resolve()
    validate_manifest(root)
    checked = 0
    corrected = 0
    total = 0
    for split, ids in SPLITS.items():
        for tile in sorted(ids, key=tile_sort):
            full, eroded, stats = load_tile_masks(root, split, tile, color_tolerance)
            path = root / f"{split}_images" / f"top_potsdam_{tile}_RGB.tif"
            with Image.open(path) as image:
                if image.size != (full.shape[1], full.shape[0]):
                    raise ValueError(f"Image and label dimensions differ for {tile}")
                if image.mode not in ("RGB", "RGBA", "P"):
                    raise ValueError(f"Expected a color TIFF, got {image.mode}: {path}")
            checked += len(stats)
            corrected += sum(item["corrected_pixels"] for item in stats.values())
            total += sum(item["total_pixels"] for item in stats.values())
            print(f"{split}: {tile}: labels OK", flush=True)
            del full, eroded
    print(
        f"Label check passed: {checked} masks, {corrected:,} / {total:,} "
        f"pixels need color correction. No files written.",
        flush=True,
    )
    return {"masks": checked, "corrected_pixels": corrected, "total_pixels": total}


def build(root, color_tolerance=0):
    root = Path(root).resolve()
    validate_manifest(root)
    if (root / "patch_manifest.json").exists() or any(
        (root / split).exists() for split in SPLITS
    ):
        raise ValueError(
            "Patch outputs already exist. Move the old train, val, test and patch_manifest.json aside first."
        )
    stage = Path(tempfile.mkdtemp(prefix=".benchmark-patches-", dir=root))
    summary = {
        "protocol": PROTOCOL,
        "patch_size": PATCH_SIZE,
        "stride": PATCH_SIZE,
        "ignore_index": IGNORE,
        "color_policy": {
            "method": "nearest_palette_per_channel",
            "tolerance": color_tolerance,
            "unmatched": "error",
        },
        "splits": {},
    }
    moved = []
    try:
        for split, ids in SPLITS.items():
            dest = stage / split
            folders = ["images_1024", "masks_1024"]
            if split == "test":
                folders += ["masks_1024_eroded", "masks_1024_rgb"]
            for folder in folders:
                (dest / folder).mkdir(parents=True)
            summary["splits"][split] = {}
            for tile in sorted(ids, key=tile_sort):
                count, dimensions, stats = make_tile(
                    root,
                    dest,
                    split,
                    tile,
                    size=PATCH_SIZE,
                    color_tolerance=color_tolerance,
                )
                summary["splits"][split][tile] = {
                    "patches": count,
                    "tile_shape": dimensions,
                    "label_color_stats": stats,
                }
                print(f"{split}: {tile}: {count} patches", flush=True)
        for split in SPLITS:
            if (root / split).exists():
                raise ValueError(
                    f"Output appeared during patch generation: {root / split}"
                )
            (stage / split).rename(root / split)
            moved.append(split)
        (stage / "patch_manifest.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "patch_manifest.json").rename(root / "patch_manifest.json")
    except BaseException:
        # Roll back only outputs created by this invocation.
        for split in moved:
            (root / split).rename(stage / split)
        raise
    finally:
        shutil.rmtree(stage)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/potsdam"))
    parser.add_argument(
        "--color-tolerance",
        type=int,
        default=0,
        help="Maximum per-channel distance to palette color (0-127; default: exact colors only)",
    )
    parser.add_argument(
        "--check-labels",
        action="store_true",
        help="Read and validate all annotations without generating patches",
    )
    args = parser.parse_args()
    if not 0 <= args.color_tolerance <= 127:
        parser.error("--color-tolerance must be between 0 and 127")
    try:
        if args.check_labels:
            check_labels(args.data_root, args.color_tolerance)
        else:
            build(args.data_root, args.color_tolerance)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
