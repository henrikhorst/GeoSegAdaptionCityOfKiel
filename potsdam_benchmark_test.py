#!/usr/bin/env python3
"""Evaluate one Potsdam checkpoint on full and eroded masks in a single pass.

Uses GeoSeg's model loading, dataset, normalization and TTA conventions. Scores
are fractions (0-1). The five foreground classes enter macro F1/mIoU, while OA
uses all six regular classes, matching the upstream potsdam_test.py convention.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

from prepare_potsdam import PROTOCOL, TEST_IDS
from tools.potsdam_benchmark_patches import DISPLAY_COLORS, IGNORE

CLASSES = ('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter')
NUM_CLASSES = len(CLASSES)


def confusion(prediction, truth):
    pred, gt = np.asarray(prediction), np.asarray(truth)
    if pred.shape != gt.shape:
        raise ValueError(f'Prediction and mask dimensions differ: {pred.shape}, {gt.shape}')
    if not np.issubdtype(pred.dtype, np.integer) or not np.issubdtype(gt.dtype, np.integer):
        raise ValueError('Predictions and ground truth must contain integer class indices.')
    if np.any((gt < 0) | (gt > IGNORE)) or np.any((pred < 0) | (pred >= NUM_CLASSES)):
        raise ValueError('Invalid class index in prediction or mask.')
    keep = gt != IGNORE
    encoded = NUM_CLASSES * gt[keep].astype(np.int64) + pred[keep].astype(np.int64)
    return np.bincount(encoded, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def scores(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.shape != (NUM_CLASSES, NUM_CLASSES) or np.any(matrix < 0):
        raise ValueError('Invalid confusion matrix.')
    total = int(matrix.sum())
    if total == 0:
        raise ValueError('No valid ground-truth pixels to evaluate.')
    tp = np.diag(matrix).astype(float)
    true_count = matrix.sum(axis=1)
    pred_count = matrix.sum(axis=0)
    union = true_count + pred_count - tp
    denominator = true_count + pred_count
    iou = np.divide(tp, union, out=np.full(NUM_CLASSES, np.nan), where=union != 0)
    f1 = np.divide(2 * tp, denominator, out=np.full(NUM_CLASSES, np.nan), where=denominator != 0)
    def nullable(number):
        return float(number) if np.isfinite(number) else None
    def foreground_mean(values):
        valid = values[:-1][np.isfinite(values[:-1])]
        return float(valid.mean()) if valid.size else None
    return {'F1': foreground_mean(f1), 'mIoU': foreground_mean(iou),
            'OA': float(tp.sum() / total), 'valid_pixels': total,
            'per_class': {name: {'F1': nullable(f1[i]), 'IoU': nullable(iou[i]),
                                 'ground_truth_pixels': int(true_count[i])}
                          for i, name in enumerate(CLASSES)},
            'confusion_matrix': matrix.tolist()}


def read_indices(path):
    with Image.open(path) as mask:
        if mask.mode != 'L':
            raise ValueError(f'Expected class-index grayscale PNG, not {mask.mode}: {path}')
        return np.array(mask)


def validate_test_dataset(dataset):
    test_root = Path(dataset.data_root).resolve()
    if test_root.name != 'test' or dataset.mask_dir != 'masks_1024' or dataset.img_dir != 'images_1024':
        raise ValueError('Use the patched config: test_dataset must use test/images_1024 and test/masks_1024.')
    manifest = json.loads((test_root.parent / 'patch_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('protocol') != PROTOCOL or manifest.get('ignore_index') != IGNORE:
        raise ValueError('This is not the prepared 22/1/14 benchmark patch dataset.')
    tiles = manifest['splits']['test']
    if set(tiles) != TEST_IDS:
        raise ValueError('Unexpected test tiles in patch manifest.')
    expected = {f'top_potsdam_{tile}_0_{i}' for tile, info in tiles.items() for i in range(info['patches'])}
    ids = list(dataset.img_ids)
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError('Test dataset has missing, duplicated or stale patches.')
    for folder, suffix in [('images_1024', '.tif'), ('masks_1024', '.png'), ('masks_1024_eroded', '.png')]:
        files = {p.name for p in (test_root / folder).iterdir()}
        if files != {f'{name}{suffix}' for name in expected}:
            raise ValueError(f'Patch names do not match benchmark manifest in {folder}.')
    return test_root, expected


def evaluate(args):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from train_supervision import Supervision_Train, py2cfg

    if args.batch_size < 1 or args.workers < 0:
        raise ValueError('Batch size must be positive and workers nonnegative.')
    output = args.output_path.resolve()
    if output.exists():
        raise ValueError(f'Output directory already exists: {output}. Use a new directory.')
    torch.manual_seed(42)
    np.random.seed(42)
    config = py2cfg(args.config_path)
    if tuple(config.classes) != CLASSES or config.num_classes != NUM_CLASSES:
        raise ValueError('Expected the original six Potsdam classes in GeoSeg order.')
    if Path(config.val_dataset.data_root).resolve() == Path(config.test_dataset.data_root).resolve():
        raise ValueError('Validation and test datasets must be separate. Apply the benchmark config update.')
    dataset = config.test_dataset
    test_root, expected = validate_test_dataset(dataset)
    checkpoint = (args.checkpoint if args.checkpoint else Path(config.weights_path) / f'{config.test_weights_name}.ckpt').resolve()
    if not checkpoint.is_file():
        raise ValueError(f'Checkpoint not found: {checkpoint}')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    model = Supervision_Train.load_from_checkpoint(str(checkpoint), config=config, map_location='cpu')
    model.to(device).eval()
    if args.tta:
        import ttach as tta
        operations = [tta.HorizontalFlip(), tta.VerticalFlip()]
        if args.tta == 'd4':
            operations.append(tta.Scale(scales=[0.75, 1.0, 1.25, 1.5], interpolation='bicubic', align_corners=False))
        model = tta.SegmentationTTAWrapper(model, tta.Compose(operations))
        model.eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        shuffle=False, drop_last=False, pin_memory=device.type == 'cuda')
    matrices = {kind: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for kind in ('full', 'eroded')}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}-eval-', dir=output.parent))
    seen = set()
    try:
        with torch.inference_mode():
            for batch in tqdm(loader, desc='Potsdam benchmark (same predictions, both masks)'):
                preds = model(batch['img'].to(device)).argmax(dim=1).cpu().numpy()
                full_masks = batch['gt_semantic_seg'].cpu().numpy()
                for name, pred, full in zip(batch['img_id'], preds, full_masks):
                    if name not in expected or name in seen:
                        raise ValueError(f'Unexpected or repeated patch: {name}')
                    seen.add(name)
                    eroded = read_indices(test_root / 'masks_1024_eroded' / f'{name}.png')
                    if eroded.shape != full.shape or np.any((eroded != IGNORE) & (eroded != full)):
                        raise ValueError(f'Full and eroded masks not aligned: {name}')
                    matrices['full'] += confusion(pred, full)
                    matrices['eroded'] += confusion(pred, eroded)
                    image = DISPLAY_COLORS[pred] if args.rgb else pred.astype(np.uint8)
                    Image.fromarray(image).save(stage / f'{name}.png')
        if seen != expected:
            raise ValueError('Evaluation did not cover all benchmark test patches.')
        report = {'protocol': PROTOCOL, 'checkpoint': str(checkpoint), 'tta': args.tta,
                  'units': 'fraction', 'macro_classes': list(CLASSES[:-1]), 'ignore_index': IGNORE,
                  'patches': len(seen), 'full': scores(matrices['full']), 'eroded': scores(matrices['eroded'])}
        (stage / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if output.exists():
            raise ValueError(f'Output appeared during evaluation: {output}')
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    for kind in ('full', 'eroded'):
        m = report[kind]
        formatted = ", ".join(f"{key}={m[key]:.6f}" if m[key] is not None else f"{key}=undefined" for key in ("F1", "mIoU", "OA"))
        print(f'{kind}: {formatted}, valid pixels={m["valid_pixels"]}')
    print(f'Metrics and predictions: {output}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config_path', required=True, type=Path)
    parser.add_argument('-o', '--output_path', required=True, type=Path)
    parser.add_argument('-t', '--tta', choices=['lr', 'd4'])
    parser.add_argument('--rgb', action='store_true', help='Save color-coded predictions for the overlay tool.')
    parser.add_argument('--checkpoint', type=Path, help='Override the checkpoint path from the config.')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda or cuda:N')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    evaluate(args)


if __name__ == '__main__':
    main()
