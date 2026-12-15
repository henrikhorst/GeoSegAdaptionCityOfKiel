"""Runtime/stage regression tests; no GPU, dataset or ML libraries required.

From analysis/airs: python -m unittest discover -s geoseg/tests -p test_potsdam_runtime.py
"""
import contextlib
import io
import os
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import potsdam_runtime as runtime


class RuntimePolicyTests(unittest.TestCase):
    def test_all_platform_defaults(self):
        for system, workers in [('Windows', 0), ('Linux', 1), ('Darwin', 0)]:
            for cuda in (False, True):
                with self.subTest(system=system, cuda=cuda):
                    r = runtime.resolve_runtime(system, cuda, {})
                    self.assertEqual(r, dict(accelerator='cuda' if cuda else 'cpu', gpus=1,
                                             train_batch_size=8, val_batch_size=8,
                                             num_workers=workers, pin_memory=cuda,
                                             prefetch_factor=1, mosaic_ratio=0.25))

    def test_all_runtime_overrides(self):
        r = runtime.resolve_runtime('Linux', True, {
            'GEOSEG_DEVICE': 'cpu', 'GEOSEG_TRAIN_BATCH_SIZE': '4', 'GEOSEG_VAL_BATCH_SIZE': '2',
            'GEOSEG_NUM_WORKERS': '0', 'GEOSEG_PIN_MEMORY': '1', 'GEOSEG_PREFETCH_FACTOR': '3',
            'GEOSEG_MOSAIC_RATIO': '0.5',
        })
        self.assertEqual(r, dict(accelerator='cpu', gpus=1, train_batch_size=4, val_batch_size=2,
                                 num_workers=0, pin_memory=True, prefetch_factor=3, mosaic_ratio=0.5))
        self.assertFalse(runtime.resolve_runtime('Windows', True, {'GEOSEG_DEVICE': 'cpu'})['pin_memory'])
        self.assertEqual(runtime.resolve_runtime('Linux', True, {'GEOSEG_DEVICE': 'CUDA'})['accelerator'], 'cuda')

    def test_invalid_settings(self):
        for key, value in [('GEOSEG_DEVICE', 'gpu'), ('GEOSEG_TRAIN_BATCH_SIZE', '0'),
                           ('GEOSEG_TRAIN_BATCH_SIZE', 'eight'), ('GEOSEG_VAL_BATCH_SIZE', '-1'),
                           ('GEOSEG_NUM_WORKERS', '-1'), ('GEOSEG_PREFETCH_FACTOR', '0'),
                           ('GEOSEG_PIN_MEMORY', '2'), ('GEOSEG_MOSAIC_RATIO', 'nan'),
                           ('GEOSEG_MOSAIC_RATIO', '1.1'), ('GEOSEG_MOSAIC_RATIO', 'no')]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                runtime.resolve_runtime('Windows', False, {key: value})
        with self.assertRaisesRegex(RuntimeError, 'CUDA requested'):
            runtime.resolve_runtime('Windows', False, {'GEOSEG_DEVICE': 'cuda'})

    def test_stage_counts(self):
        for stage, counts in [('demo', (16, 8)), ('pilot', (96, 36)), ('full', (2376, 36))]:
            self.assertEqual(runtime.sample_counts(stage, 2376, 36, 8, 8), counts)
        self.assertEqual(runtime.sample_counts('demo', 2376, 36, 1, 1), (2, 1))
        self.assertEqual(runtime.sample_counts('demo', 2376, 36, 8, 100), (16, 36))
        self.assertEqual(runtime.sample_counts('pilot', 2376, 36, 7, 4), (98, 36))
        self.assertEqual(runtime.sample_counts('pilot', 2376, 36, 128, 8), (128, 36))
        self.assertEqual(runtime.sample_counts('pilot', 100, 36, 64, 8), (64, 36))
        self.assertEqual(runtime.sample_counts('full', 2376, 36, 7, 8), (2376, 36))
        with self.assertRaises(ValueError):
            runtime.sample_counts('demo', 2376, 36, 3000, 8)
        with self.assertRaises(ValueError):
            runtime.sample_counts('unknown', 2376, 36, 8, 8)

    def test_name_and_custom_name(self):
        r = runtime.resolve_runtime('Windows', False, {})
        names = [runtime.experiment_name(stage, r, *runtime.sample_counts(stage, 2376, 36, 8, 8), {})
                 for stage in ('demo', 'pilot', 'full')]
        self.assertEqual(len(set(names)), 3)
        self.assertEqual(names[2], 'unetformer-r18-768crop-ms-e45-benchmark-cpu-b8-v8-w0-p0-m0.25')
        self.assertEqual(runtime.experiment_name('full', r, 2376, 36, {'GEOSEG_RUN_NAME': 'my-run'}), 'my-run')
        for name in ('', '../escape', 'a\\b', 'bad:', 'trailing.', ' trailing', 'bad\nname'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                runtime.experiment_name('full', r, 2376, 36, {'GEOSEG_RUN_NAME': name})


class FakeDataset:
    def __init__(self, data_root, **kwargs):
        self.data_root = data_root
        self.__dict__.update(kwargs)
        count = {'train': 2376, 'val': 36, 'test': 504}[data_root.rsplit('/', 1)[-1]]
        self.img_ids = [f'patch-{i:04d}' for i in range(count)]

    def __len__(self):
        return len(self.img_ids)


class FakeSubset:
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices

    def __len__(self):
        return len(self.indices)


class FakeLoader:
    def __init__(self, dataset, batch_size, **kwargs):
        self.dataset, self.batch_size, self.kwargs = dataset, batch_size, kwargs

    def __len__(self):
        n, b = len(self.dataset), self.batch_size
        return n // b if self.kwargs['drop_last'] else (n + b - 1) // b


def fake_modules(cuda):
    def mod(name, **values):
        m = types.ModuleType(name)
        m.__dict__.update(values)
        return m
    return {
        'torch': mod('torch', __version__='mock', version=types.SimpleNamespace(cuda='mock' if cuda else None),
                     cuda=types.SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda _: 'Mock GPU'),
                     optim=types.SimpleNamespace(AdamW=lambda *a, **k: object(),
                                                 lr_scheduler=types.SimpleNamespace(CosineAnnealingWarmRestarts=lambda *a, **k: object()))),
        'torch.utils': mod('torch.utils'),
        'torch.utils.data': mod('torch.utils.data', DataLoader=FakeLoader, Subset=FakeSubset),
        'geoseg': mod('geoseg'),
        'geoseg.losses': mod('geoseg.losses', UnetFormerLoss=lambda **k: object()),
        'geoseg.datasets': mod('geoseg.datasets'),
        'geoseg.datasets.potsdam_dataset': mod('geoseg.datasets.potsdam_dataset', CLASSES=list(range(6)),
                                               PotsdamDataset=FakeDataset, train_aug=object(), val_aug=object()),
        'geoseg.models': mod('geoseg.models'),
        'geoseg.models.UNetFormer': mod('geoseg.models.UNetFormer', UNetFormer=lambda **k: object()),
        'tools.utils': mod('tools.utils', Lookahead=lambda x: x, process_model_params=lambda *a, **k: []),
    }


class ConfigIntegrationTests(unittest.TestCase):
    def configs(self, system, cuda, overrides=None):
        with patch.dict(sys.modules, fake_modules(cuda)), patch.dict(os.environ, overrides or {}, clear=True), \
                patch.object(runtime.platform, 'system', return_value=system), contextlib.redirect_stdout(io.StringIO()):
            return [runpy.run_path(str(ROOT / 'config' / 'potsdam' / filename))
                    for filename in ('unetformer_demo.py', 'unetformer_pilot.py', 'unetformer.py')]

    def test_wrappers_share_policy_and_keep_separate_checkpoints(self):
        for system, cuda in [('Windows', False), ('Windows', True), ('Linux', False), ('Linux', True)]:
            with self.subTest(system=system, cuda=cuda):
                configs = self.configs(system, cuda)
                self.assertEqual([c['max_epoch'] for c in configs], [1, 3, 45])
                self.assertEqual([c['train_samples'] for c in configs], [16, 96, 2376])
                self.assertEqual([c['val_samples'] for c in configs], [8, 36, 36])
                self.assertEqual([len(c['train_loader']) for c in configs], [2, 12, 297])
                self.assertEqual([len(c['val_loader']) for c in configs], [1, 5, 5])
                self.assertEqual(len({c['weights_name'] for c in configs}), 3)
                self.assertEqual(len({id(c['net']) for c in configs}), 3)
                self.assertEqual(len({id(c['optimizer']) for c in configs}), 3)
                for c in configs:
                    r = runtime.resolve_runtime(system, cuda, {})
                    for k, v in r.items():
                        self.assertEqual(c[k], v)
                    self.assertEqual(c['train_dataset'].mosaic_ratio, 0.25)
                    self.assertEqual(c['val_dataset'].data_root, 'data/potsdam/val')
                    self.assertEqual(c['test_dataset'].data_root, 'data/potsdam/test')
                    self.assertEqual(len(c['test_dataset']), 504)
                    self.assertEqual(c['test_dataset'].mask_dir, 'masks_1024')
                    self.assertIsNone(c['pretrained_ckpt_path'])
                    self.assertIsNone(c['resume_ckpt_path'])
                    self.assertEqual(c['ignore_index'], 6)
                    self.assertTrue(c['train_loader'].kwargs['drop_last'])
                    self.assertFalse(c['val_loader'].kwargs['drop_last'])
                    for loader in (c['train_loader'], c['val_loader']):
                        self.assertEqual(loader.kwargs['pin_memory'], cuda)
                        self.assertEqual(loader.kwargs['num_workers'], r['num_workers'])
                        if r['num_workers']:
                            self.assertEqual(loader.kwargs['prefetch_factor'], 1)
                        else:
                            self.assertNotIn('prefetch_factor', loader.kwargs)

    def test_overrides_propagate_to_all_stages(self):
        configs = self.configs('Linux', True, {'GEOSEG_DEVICE': 'cpu', 'GEOSEG_TRAIN_BATCH_SIZE': '7',
                                              'GEOSEG_VAL_BATCH_SIZE': '3', 'GEOSEG_NUM_WORKERS': '0',
                                              'GEOSEG_MOSAIC_RATIO': '1', 'GEOSEG_PIN_MEMORY': '0'})
        self.assertEqual([c['train_samples'] for c in configs], [14, 98, 2376])
        self.assertEqual([c['val_samples'] for c in configs], [3, 36, 36])
        for c in configs:
            self.assertEqual(c['accelerator'], 'cpu')
            self.assertEqual(c['train_loader'].batch_size, 7)
            self.assertEqual(c['val_loader'].batch_size, 3)
            self.assertNotIn('prefetch_factor', c['train_loader'].kwargs)
            self.assertEqual(c['train_dataset'].mosaic_ratio, 1.0)

    def test_subsets_are_reproducible_across_listing_order(self):
        first = FakeDataset('data/potsdam/train')
        second = FakeDataset('data/potsdam/train')
        second.img_ids.reverse()
        a = runtime.stable_subset(first, 96, FakeSubset)
        b = runtime.stable_subset(second, 96, FakeSubset)
        self.assertEqual([first.img_ids[i] for i in a.indices], [second.img_ids[i] for i in b.indices])
        self.assertEqual(len(set(a.indices)), 96)
        self.assertIs(runtime.stable_subset(first, len(first), FakeSubset), first)


if __name__ == '__main__':
    unittest.main()
