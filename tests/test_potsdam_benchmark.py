"""Synthetic, small-image tests. Run with python -m unittest discover -s tests."""
import json
import importlib.util
from types import SimpleNamespace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_potsdam import TRAIN_IDS, VAL_IDS, TEST_IDS, ALL_IDS, EXCLUDED_IDS, prepare
from tools import potsdam_benchmark_patches as patches
from potsdam_benchmark_test import confusion, scores, validate_test_dataset, evaluate


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'raw'
        self.output = self.root / 'prepared'
        for variant in ('RGB', 'labels', 'eroded'):
            (self.source / variant).mkdir(parents=True)
        # Non-square image, all six classes, and a known removed boundary.
        self.full = (np.arange(35).reshape(5, 7) % 6).astype(np.uint8)
        self.eroded = self.full.copy()
        self.eroded[:, 0] = 6
        self.image = np.arange(105, dtype=np.uint8).reshape(5, 7, 3)
        for tile in ALL_IDS:
            stem = f'top_potsdam_{tile}'
            Image.fromarray(self.image).save(self.source / 'RGB' / f'{stem}_RGB.tif')
            Image.fromarray(np.asarray(patches.COLORS, np.uint8)[self.full]).save(self.source / 'labels' / f'{stem}_label.tif')
            if tile in TEST_IDS:
                Image.fromarray(np.asarray(patches.COLORS, np.uint8)[self.eroded]).save(self.source / 'eroded' / f'{stem}_label_noBoundary.tif')

    def test_exact_split_and_manifest(self):
        self.assertEqual((len(TRAIN_IDS), len(VAL_IDS), len(TEST_IDS), len(ALL_IDS)), (22, 1, 14, 38))
        self.assertFalse(TRAIN_IDS & TEST_IDS or TRAIN_IDS & VAL_IDS or TEST_IDS & VAL_IDS)
        self.assertEqual(EXCLUDED_IDS, {'7_10'})
        self.assertEqual(VAL_IDS, {'2_10'})
        preview = prepare(self.source, self.source, self.output, dry_run=True)
        self.assertFalse(self.output.exists())
        manifest = prepare(self.source, self.source, self.output)
        self.assertEqual(preview, manifest)
        self.assertEqual(len(list(self.output.glob('*/*.tif'))), 88)
        self.assertEqual(len(list((self.output / 'test_masks_eroded').glob('*_label_noBoundary.tif'))), 14)
        self.assertEqual(len(list((self.output / 'val_images').glob('*.tif'))), 1)
        self.assertFalse(list(self.output.rglob('*7_10*')))
        self.assertEqual((self.output / 'test_masks' / 'top_potsdam_2_13_label.tif').read_bytes(), (self.source / 'labels' / 'top_potsdam_2_13_label.tif').read_bytes())
        with self.assertRaisesRegex(ValueError, 'already exists'):
            prepare(self.source, self.source, self.output)

    def test_missing_eroded_fails_without_writing(self):
        (self.source / 'eroded' / 'top_potsdam_2_13_label_noBoundary.tif').unlink()
        with self.assertRaisesRegex(ValueError, '2_13: eroded'):
            prepare(self.source, self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_duplicate_fails(self):
        duplicate = self.source / 'top_potsdam_2_13_RGB.tiff'
        duplicate.write_bytes((self.source / 'RGB' / 'top_potsdam_2_13_RGB.tif').read_bytes())
        with self.assertRaisesRegex(ValueError, 'Duplicate rgb'):
            prepare(self.source, self.source, self.output)

    def test_ignored_padding_and_aligned_patch_sets(self):
        prepare(self.source, self.source, self.output)
        with patch.object(patches, 'PATCH_SIZE', 4):
            manifest = patches.build(self.output)
        self.assertEqual(sum(v['patches'] for v in manifest['splits']['train'].values()), 22 * 12)
        self.assertEqual(sum(v['patches'] for v in manifest['splits']['val'].values()), 4)
        self.assertEqual(sum(v['patches'] for v in manifest['splits']['test'].values()), 14 * 4)
        test_root = self.output / 'test'
        with Image.open(test_root / 'masks_1024' / 'top_potsdam_2_13_0_3.png') as f:
            full = np.array(f)
        with Image.open(test_root / 'masks_1024_eroded' / 'top_potsdam_2_13_0_3.png') as f:
            eroded = np.array(f)
        self.assertTrue(np.all(full[1:] == 6))
        self.assertTrue(np.all(full[:, 3] == 6))
        self.assertTrue(np.array_equal(full, eroded))
        with Image.open(test_root / 'masks_1024_eroded' / 'top_potsdam_2_13_0_0.png') as f:
            first = np.array(f)
        self.assertTrue(np.all(first[:, 0] == 6))
        # A horizontal flip acts on the entire tile, before patch extraction.
        with Image.open(self.output / 'train' / 'masks_1024' / 'top_potsdam_2_11_1_0.png') as f:
            self.assertTrue(np.array_equal(np.array(f), self.full[:, ::-1][:4, :4]))
        class DatasetStub:
            data_root = str(test_root)
            mask_dir = 'masks_1024'
            img_dir = 'images_1024'
            img_ids = [p.stem for p in (test_root / mask_dir).glob('*.png')]
        _, expected = validate_test_dataset(DatasetStub())
        self.assertEqual(len(expected), 56)
        (test_root / 'masks_1024_eroded' / 'stale.png').touch()
        with self.assertRaisesRegex(ValueError, 'Patch names'):
            validate_test_dataset(DatasetStub())
        with self.assertRaisesRegex(ValueError, 'already exist'):
            patches.build(self.output)

    def test_mask_mismatch_fails_and_leaves_no_patch_dirs(self):
        corrupted = self.eroded.copy()
        corrupted[0, 1] = (self.full[0, 1] + 1) % 6
        Image.fromarray(np.asarray(patches.COLORS, np.uint8)[corrupted]).save(self.source / 'eroded' / 'top_potsdam_2_13_label_noBoundary.tif')
        prepare(self.source, self.source, self.output)
        with patch.object(patches, 'PATCH_SIZE', 4), self.assertRaisesRegex(ValueError, 'disagree'):
            patches.build(self.output)
        for split in ('train', 'val', 'test'):
            self.assertFalse((self.output / split).exists())

    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('tqdm'), 'optional PyTorch inference smoke test')
    def test_one_inference_pass_both_references(self):
        import torch
        prepare(self.source, self.source, self.output)
        with patch.object(patches, 'PATCH_SIZE', 4):
            patches.build(self.output)
        root = self.output / 'test'

        class DatasetStub(torch.utils.data.Dataset):
            data_root = str(root)
            mask_dir = 'masks_1024'
            img_dir = 'images_1024'
            img_ids = sorted(p.stem for p in (root / mask_dir).glob('*.png'))

            def __len__(self):
                return len(self.img_ids)

            def __getitem__(self, index):
                name = self.img_ids[index]
                with Image.open(root / self.img_dir / (name + '.tif')) as f:
                    img = torch.from_numpy(np.array(f)).permute(2, 0, 1).float()
                with Image.open(root / self.mask_dir / (name + '.png')) as f:
                    gt = torch.from_numpy(np.array(f)).long()
                return {'img': img, 'gt_semantic_seg': gt, 'img_id': name}

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.images_processed = 0

            def forward(self, image):
                self.images_processed += image.shape[0]
                logits = torch.zeros((image.shape[0], 6, *image.shape[2:]), device=image.device)
                logits[:, 0] = 1
                return logits

        fake_model = FakeModel()
        class LoaderStub:
            @classmethod
            def load_from_checkpoint(cls, *args, **kwargs):
                return fake_model

        cfg = SimpleNamespace(classes=('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter'),
                              num_classes=6, test_dataset=DatasetStub(),
                              val_dataset=SimpleNamespace(data_root=str(self.output / 'val')))
        checkpoint = self.root / 'fake.ckpt'
        checkpoint.touch()
        args = SimpleNamespace(config_path=self.root / 'fake.py', output_path=self.root / 'results',
                               checkpoint=checkpoint, batch_size=7, workers=0, device='cpu', tta=None, rgb=True)
        with patch.dict(sys.modules, {'train_supervision': SimpleNamespace(Supervision_Train=LoaderStub, py2cfg=lambda _: cfg)}):
            report = evaluate(args)
        self.assertEqual(fake_model.images_processed, 56)
        self.assertEqual(report['patches'], 56)
        self.assertEqual(report['full']['valid_pixels'], 14 * 35)
        self.assertEqual(report['eroded']['valid_pixels'], 14 * 30)
        self.assertEqual(len(list(args.output_path.glob('*.png'))), 56)
        self.assertEqual(json.loads((args.output_path / 'metrics.json').read_text()), report)

    def test_palette_and_metrics(self):
        rgb = np.asarray(patches.COLORS, np.uint8)[np.arange(7).reshape(1, 7)]
        self.assertTrue(np.array_equal(patches.rgb_to_indices(rgb), np.arange(7).reshape(1, 7)))
        with self.assertRaisesRegex(ValueError, 'Unknown annotation colors'):
            patches.rgb_to_indices(np.array([[[1, 2, 3]]], dtype=np.uint8))
        full = np.array([[0, 1, 1, 5, 6]], dtype=np.uint8)
        eroded = np.array([[0, 6, 1, 5, 6]], dtype=np.uint8)
        pred = np.array([[0, 0, 1, 5, 2]], dtype=np.uint8)
        fm, em = scores(confusion(pred, full)), scores(confusion(pred, eroded))
        self.assertEqual(fm['valid_pixels'], 4)
        self.assertEqual(em['valid_pixels'], 3)
        self.assertEqual(fm['OA'], .75)
        self.assertAlmostEqual(fm['F1'], 2 / 3)
        self.assertEqual(fm['mIoU'], .5)
        self.assertEqual(em['OA'], 1.0)
        self.assertEqual(em['F1'], 1.0)
        self.assertEqual(em['mIoU'], 1.0)
        json.dumps(em, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'Invalid class index'):
            confusion(np.array([6]), np.array([0]))


if __name__ == '__main__':
    unittest.main()
