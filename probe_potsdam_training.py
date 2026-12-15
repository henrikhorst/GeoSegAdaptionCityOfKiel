#!/usr/bin/env python3
"""Run a few real training batches to diagnose runtime failures, without saving a model.

Place in the GeoSeg repository root and run from analysis/airs. Uses the existing
LightningModule, optimizer and loaders from the full-stage config. By default
it tests the automatically selected platform settings; command-line overrides
apply only to this invocation. No test inference.
"""
import argparse
import faulthandler
import os
from pathlib import Path
import platform
import sys


def main():
    faulthandler.enable(all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', type=Path, default=Path('geoseg/config/potsdam/unetformer.py'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--val-batch-size', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--pin-memory', type=int, choices=(0, 1))
    parser.add_argument('--mosaic', type=float)
    parser.add_argument('--prefetch-factor', type=int)
    parser.add_argument('--batches', type=int, default=4)
    args = parser.parse_args()
    if args.batches < 1:
        parser.error('--batches must be >= 1')
    # Set before importing the config or torch. Overrides exist only in this process.
    for key, value in [('DEVICE', args.device), ('TRAIN_BATCH_SIZE', args.batch_size),
                       ('VAL_BATCH_SIZE', args.val_batch_size), ('NUM_WORKERS', args.workers),
                       ('PIN_MEMORY', args.pin_memory), ('MOSAIC_RATIO', args.mosaic),
                       ('PREFETCH_FACTOR', args.prefetch_factor)]:
        if value is not None:
            os.environ['GEOSEG_' + key] = str(value)

    print(f'Probe: Python {platform.python_version()}, {platform.platform()}, logical CPUs={os.cpu_count()}', flush=True)
    print('Importing PyTorch and Lightning ...', flush=True)
    import torch
    import pytorch_lightning as pl
    from train_supervision import Supervision_Train, py2cfg, seed_everything
    print(f'PyTorch {torch.__version__}, Lightning {pl.__version__}, CUDA build {torch.version.cuda}', flush=True)
    print('Loading full configuration with platform defaults and any explicit overrides ...', flush=True)
    # Make the comparisons reproducible at initialization as well as during loading.
    seed_everything(42)
    config = py2cfg(args.config)
    seed_everything(42)
    if (getattr(config, 'stage', 'full') != 'full'
            or len(config.train_loader.dataset) != len(config.train_dataset)
            or len(config.val_loader.dataset) != len(config.val_dataset)):
        raise ValueError('Use the full benchmark config, not the subset demo or pilot.')
    if config.pretrained_ckpt_path or config.resume_ckpt_path:
        raise ValueError('Use a fresh configuration without a full-model checkpoint for the probe.')

    class TraceBatches(pl.Callback):
        def on_validation_start(self, trainer, pl_module):
            print('STAGE: validation (sanity check)' if trainer.sanity_checking else 'STAGE: final validation', flush=True)

        def on_train_start(self, trainer, pl_module):
            print('STAGE: training started; waiting for a batch', flush=True)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            print(f'BATCH {batch_idx + 1}: loaded, image shape={tuple(batch["img"].shape)}, device={batch["img"].device}', flush=True)

        def on_before_backward(self, trainer, pl_module, loss):
            print('  forward/loss completed; starting backward', flush=True)

        def on_after_backward(self, trainer, pl_module):
            print('  backward completed', flush=True)

        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            print('  starting optimizer step', flush=True)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            print(f'BATCH {batch_idx + 1}: completed', flush=True)

    trainer = pl.Trainer(accelerator=getattr(config, 'accelerator', 'auto'), devices=config.gpus,
                         strategy='auto', max_epochs=1,
                         limit_train_batches=min(args.batches, len(config.train_loader)),
                         limit_val_batches=min(2, len(config.val_loader)), num_sanity_val_steps=2,
                         callbacks=[TraceBatches()], logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, log_every_n_steps=1)
    trainer.fit(Supervision_Train(config))
    if trainer.global_step < min(args.batches, len(config.train_loader)):
        raise RuntimeError(f'Probe ended early: only {trainer.global_step} optimizer steps completed.')
    print(f'PROBE PASSED: {trainer.global_step} optimizer steps; no checkpoint or test predictions saved.', flush=True)


if __name__ == '__main__':
    main()
