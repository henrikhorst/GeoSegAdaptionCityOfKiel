#!/usr/bin/env python3
"""Prepare the fixed Potsdam split from the accepted UNetFormer manuscript.

No third-party packages are needed. Source files are copied, not modified.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

# Accepted UNetFormer manuscript, section 4.1.1; official ISPRS test tiles.
TEST_IDS = frozenset('2_13 2_14 3_13 3_14 4_13 4_14 4_15 5_13 5_14 5_15 6_13 6_14 6_15 7_13'.split())
VAL_IDS = frozenset({'2_10'})
EXCLUDED_IDS = frozenset({'7_10'})
TRAIN_IDS = frozenset('2_11 2_12 3_10 3_11 3_12 4_10 4_11 4_12 5_10 5_11 5_12 6_7 6_8 6_9 6_10 6_11 6_12 7_7 7_8 7_9 7_11 7_12'.split())
SPLITS = {'train': TRAIN_IDS, 'val': VAL_IDS, 'test': TEST_IDS}
ALL_IDS = TRAIN_IDS | VAL_IDS | TEST_IDS | EXCLUDED_IDS
IMAGE_RE = re.compile(r'^top_potsdam_(\d+_\d+)_RGB\.tiff?$', re.I)
MASK_RE = re.compile(r'^top_potsdam_(\d+_\d+)_label(_noBoundary)?\.tiff?$', re.I)
PROTOCOL = 'unetformer_accepted_22_1_14'


def tile_sort(tile):
    return tuple(map(int, tile.split('_')))


def scan(root, images=False):
    if not root.is_dir():
        raise ValueError(f'Input directory does not exist: {root}')
    found = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        m = (IMAGE_RE if images else MASK_RE).fullmatch(path.name)
        if m is None:
            continue
        tile = m.group(1)
        if tile not in ALL_IDS:
            raise ValueError(f'Unexpected Potsdam tile ID {tile}: {path}')
        if tile in EXCLUDED_IDS:
            continue
        variant = 'rgb' if images else ('eroded' if m.group(2) else 'full')
        key = (tile, variant)
        if key in found:
            raise ValueError(f'Duplicate {variant} tile {tile}: {found[key]} and {path}')
        found[key] = path
    return found


def prepare(images_dir, labels_dir, output, dry_run=False):
    images_dir, labels_dir, output = (Path(p).resolve() for p in (images_dir, labels_dir, output))
    for src in (images_dir, labels_dir):
        if output == src or output in src.parents or src in output.parents:
            raise ValueError('Output and source directories must be disjoint.')
    if output.exists():
        raise ValueError(f'Output already exists: {output}. Move it aside first (including old patches).')
    images = scan(images_dir, images=True)
    labels = scan(labels_dir)
    manifest = {'protocol': PROTOCOL, 'excluded_tiles': sorted(EXCLUDED_IDS),
                'splits': {}, 'label_policy': 'full required for all used tiles; official noBoundary required for test'}
    plan, missing = [], []
    for split, ids in SPLITS.items():
        entries = []
        for tile in sorted(ids, key=tile_sort):
            files = {'rgb': images.get((tile, 'rgb')), 'full': labels.get((tile, 'full'))}
            if split == 'test':
                files['eroded'] = labels.get((tile, 'eroded'))
            entry = {'tile_id': tile, 'files': {}}
            for variant, source in files.items():
                folder, suffix = {'rgb': (f'{split}_images', '_RGB.tif'),
                                  'full': (f'{split}_masks', '_label.tif'),
                                  'eroded': ('test_masks_eroded', '_label_noBoundary.tif')}[variant]
                dest = Path(folder) / f'top_potsdam_{tile}{suffix}'
                if source is None:
                    missing.append(f'{tile}: {variant}')
                else:
                    plan.append((source, dest))
                    entry['files'][variant] = {'source': str(source), 'output': dest.as_posix()}
            entries.append(entry)
        manifest['splits'][split] = entries
    if missing:
        raise ValueError('Missing required source files:\n  ' + '\n  '.join(missing))
    print('Benchmark split: 22 train, 1 val, 14 test; excluded 7_10.')
    print(f'{len(plan)} files to copy to {output}')
    if dry_run:
        return manifest
    # Stage in a sibling directory, so an interrupted copy cannot be mistaken for a complete split.
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}-prepare-', dir=output.parent))
    try:
        for source, dest in plan:
            target = stage / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        (stage / 'split_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        if output.exists():
            raise ValueError(f'Output appeared during preparation: {output}')
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Common directory containing extracted RGB and label TIFFs')
    parser.add_argument('--images-dir', type=Path)
    parser.add_argument('--labels-dir', type=Path, help='Directory containing full and eroded labels, recursively')
    parser.add_argument('--output', type=Path, default=Path('data/potsdam'))
    parser.add_argument('--dry-run', action='store_true', help='Validate IDs and filenames without copying')
    args = parser.parse_args()
    if args.source is not None:
        if args.images_dir is not None or args.labels_dir is not None:
            parser.error('Use --source OR both --images-dir and --labels-dir.')
        images = labels = args.source
    elif args.images_dir is not None and args.labels_dir is not None:
        images, labels = args.images_dir, args.labels_dir
    else:
        parser.error('Use --source OR both --images-dir and --labels-dir.')
    try:
        prepare(images, labels, args.output, args.dry_run)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
