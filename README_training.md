### 5. Train UNetFormer on Potsdam: demo, pilot and full benchmark

Run all commands from `analysis/airs/`, with the repository at `geoseg/` and prepared data at `data/potsdam/`. Complete the fixed 22/1/14 tile split and patch generation in steps 3–4 first. The locally verified dataset uses `--color-tolerance 64` for the label check and patch generation; retain the color-correction statistics in `patch_manifest.json`. Existing patches can be reused. No new download or regeneration is needed for this training configuration update.

The three configurations share one implementation in `tools/potsdam_runtime.py`. They use the same model, loss, optimizer, learning rates, scheduler, full underlying benchmark datasets and automatically selected runtime settings. They differ only in the stage's epoch count, number of base samples used by the training/validation loaders, and checkpoint/log names. A fresh model is created for each stage; do not resume a demo, pilot or old random-split model for the final benchmark.

#### Automatic runtime selection

By default, the configuration uses one CUDA GPU if `torch.cuda.is_available()` is true, otherwise CPU. An installed GPU is not enough: the PyTorch build and driver must support CUDA. Other accelerators (e.g. Apple MPS) are not selected automatically by this policy.

| Setting | Windows CPU | Windows CUDA | Linux CPU | Linux CUDA |
| --- | ---: | ---: | ---: | ---: |
| Training batch size | 8 | 8 | 8 | 8 |
| Validation batch size | 8 | 8 | 8 | 8 |
| DataLoader workers | 0 | 0 | 1 | 1 |
| Pinned memory | Off | On | Off | On |
| Prefetch factor | Disabled | Disabled | 1 | 1 |
| Training mosaic ratio | 0.25 | 0.25 | 0.25 | 0.25 |

On other operating systems the CPU/CUDA policy is unchanged and the worker default is zero. Prefetching is configured only when workers are enabled. These are starting settings, not automatic RAM/VRAM capacity estimates. A CUDA GPU with limited VRAM may require smaller batches. Explicit overrides are described below and in [RUNTIME.md](RUNTIME.md). The startup output prints the resolved device, settings, stage, epoch count, split sizes, loader sample counts and experiment name. If no overrides are set, the following commands automatically use the platform defaults; there is no need to edit Python source or specify hardware-specific arguments.

#### 5a. Quick machine test (demo)

```bash
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_demo.py
```

This runs one epoch with **two complete training batches and one validation batch**. At the default batch sizes this means 16 base training patches and eight validation patches. It uses the same device, augmentation, batch sizes, workers and memory settings as the later stages. Unlike the earlier batch-size-one CPU demo, this directly checks the chosen runtime profile, including worker initialization, forward/backward computation, optimizer updates, validation and checkpoint creation.

Check that the run reaches `max_epochs=1` and saves a checkpoint. Low accuracy on this small subset is expected. If it fails, do not move on to the pilot; use the troubleshooting guidance below. A successful demo is a startup test, not a proof of long-term memory stability.

#### 5b. Three-epoch pilot

```bash
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_pilot.py
```

The pilot selects 96 base training patches at the default batch size (12 batches per epoch), uses all 36 validation patches and trains for three epochs. The sampled base IDs are fixed using seed 42 and sorted image IDs. When the training batch size is overridden, the pilot rounds its 96-sample budget up to a complete batch, bounded by the available complete batches. The training dataset itself remains complete, so mosaic augmentation may access additional training patches; the sample budget counts base loader items, not distinct original images seen by the model.

This stage checks repeated training/validation cycles, worker restarts (where enabled), optimizer/scheduler updates and checkpoint saving over multiple epochs. Review memory usage and validation metrics. The pilot has a separate experiment name and is not the final benchmark. It replaces the former CPU-only five-epoch pilot as the recommended intermediate step. Do not select settings using the independent test dataset.

#### 5c. Full benchmark training

```bash
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer.py
```

Only start the full run after both shorter stages succeed with the same runtime settings. This uses all 2,376 training patches and all 36 validation patches for 45 epochs. At batch size eight there are 297 training batches and five validation batches per epoch. The training loader preserves the upstream `drop_last=True` behavior, so other batch sizes may omit a final incomplete training batch. Validation never drops the final incomplete batch.

| Stage | Epochs | Base training patches/epoch (default) | Validation patches/epoch (default) | Training batches/epoch (default) |
| --- | ---: | ---: | ---: | ---: |
| Demo | 1 | 16 | 8 | 2 |
| Pilot | 3 | 96 | 36 | 12 |
| Full | 45 | 2,376 | 36 | 297 |

The demo and pilot do not modify any prepared dataset or use the independent test set for evaluation. Each stage saves checkpoints under `model_weights/potsdam/<run_name>/` and logs under `lightning_logs/potsdam/<run_name>/`. The best checkpoint is selected by validation F1; `last.ckpt` is also saved. The default experiment name includes the stage and runtime settings, so demo, pilot and full checkpoints are separate. On the tested Windows CPU profile the full experiment name remains:

```text
unetformer-r18-768crop-ms-e45-benchmark-cpu-b8-v8-w0-p0-m0.25
```

The original learning rates, loss, optimizer, scheduler and training augmentation are retained. The change to worker counts and pinning is intended to address runtime resource pressure. Exact published scores are not guaranteed: the fixed validation split, annotation color workaround, padding, random training, hardware and dependency versions differ from some upstream experiments. If you change batch sizes or mosaic augmentation, record those changes as part of the experimental protocol.

#### Override runtime settings when needed

All three configurations read the same environment variables. An explicit variable overrides the detected default. Keep the same overrides during demo, pilot and full training to test the intended final profile.

| Environment variable | Default / allowed values |
| --- | --- |
| `GEOSEG_DEVICE` | `auto` (CUDA if available, otherwise CPU); or `cpu`, `cuda` |
| `GEOSEG_TRAIN_BATCH_SIZE` | `8`; positive integer |
| `GEOSEG_VAL_BATCH_SIZE` | `8`; positive integer |
| `GEOSEG_NUM_WORKERS` | `0` on Windows and other non-Linux systems, `1` on Linux; nonnegative integer |
| `GEOSEG_PIN_MEMORY` | `1` for selected CUDA device, `0` for CPU; `0` or `1` |
| `GEOSEG_PREFETCH_FACTOR` | `1`; positive integer, used only with workers > 0 |
| `GEOSEG_MOSAIC_RATIO` | `0.25`; number between 0 and 1 |
| `GEOSEG_RUN_NAME` | Automatically generated; optional exact custom experiment name (must be unique per stage/run) |

For example, on a memory-constrained GPU reduce both batch sizes to two before starting the demo. Setting `GEOSEG_DEVICE=cuda` requires CUDA to be available and fails explicitly if it is not. Use `GEOSEG_DEVICE=cpu` to force CPU on a GPU-equipped machine.

PowerShell (settings remain active in the current terminal for subsequent commands):

```powershell
$env:GEOSEG_DEVICE = 'cuda'
$env:GEOSEG_TRAIN_BATCH_SIZE = '2'
$env:GEOSEG_VAL_BATCH_SIZE = '2'
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_demo.py
# If successful, run the pilot and full commands above in this same terminal.
```

Bash (Linux):

```bash
export GEOSEG_DEVICE=cuda
export GEOSEG_TRAIN_BATCH_SIZE=2
export GEOSEG_VAL_BATCH_SIZE=2
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_demo.py
# If successful, run the pilot and full commands above in this same shell.
```

Do not set one shared `GEOSEG_RUN_NAME` for all stages, as this would reuse the same checkpoint and log directories. Leave it unset for automatic stage-specific names, or choose a new unique name for every run. When repeating the same profile, consider a unique run name or verify the actual checkpoint filename (Lightning may add version suffixes).

Clear previous overrides if you want to test the automatic defaults again. PowerShell:

```powershell
Get-ChildItem Env:GEOSEG_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
```

Bash:

```bash
unset GEOSEG_DEVICE GEOSEG_TRAIN_BATCH_SIZE GEOSEG_VAL_BATCH_SIZE GEOSEG_NUM_WORKERS GEOSEG_PIN_MEMORY GEOSEG_PREFETCH_FACTOR GEOSEG_MOSAIC_RATIO GEOSEG_RUN_NAME
```

#### Troubleshooting and verification

If the demo or pilot crashes, use `probe_potsdam_training.py` to isolate the failing parameter. On the tested Windows CPU machine, batch sizes 1, 2, 4 and 8 passed with zero workers; four workers coincided with a VS Code OOM termination. Mosaic augmentation alone passed, and a combined probe with batch sizes eight, zero workers, no pinned memory and mosaic 0.25 completed 20 optimizer steps. This is the basis for the Windows defaults. Do not increase workers merely to satisfy Lightning's performance warning.

```bash
# Test the detected full-training runtime settings for a few batches.
python -X faulthandler -u geoseg/probe_potsdam_training.py --batches 4
# If the default fails, test a low-memory baseline on the selected device.
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 1 --val-batch-size 1 --workers 0 --pin-memory 0 --mosaic 0
```

The probe does not save checkpoints or run test evaluation. See [RUNTIME.md](RUNTIME.md) for additional diagnostic commands and the verified local results. Run the lightweight regression tests for the shared policy and stage configuration with:

```bash
python -m unittest discover -s geoseg/tests -p test_potsdam_runtime.py
```

These tests require neither a GPU nor prepared image files. They use mocked GeoSeg components to verify the configuration logic; they do not prove that the real model fits in memory on a given device. The previously tested Windows configuration passed short diagnostic runs, not a full 45-epoch benchmark. GPU and Linux capacity must still be checked on the actual target machine.

### 6. Evaluate the final model against both mask variants

After selecting the best full-training checkpoint using **validation F1**, evaluate the independent 14 test tiles with both the full and eroded references. Use the same environment overrides as during training, or explicitly supply the best checkpoint path to `--checkpoint` if using a different runtime profile or a versioned checkpoint filename.

```bash
python geoseg/potsdam_benchmark_test.py -c geoseg/config/potsdam/unetformer.py -o fig_results/potsdam/unetformer_benchmark --rgb -t lr --device auto --workers 0 --batch-size 1
```

The evaluation command intentionally starts with a conservative inference batch size of one and zero workers; its CLI options are separate from the training runtime defaults. Use `--device cpu` or `--device cuda` if needed. Omit `-t lr` to disable test-time augmentation. The script runs inference once and compares the same predictions against both full and eroded ground-truth masks. It writes color-coded prediction PNGs and `metrics.json` with F1, mIoU, overall accuracy, per-class results, confusion matrices and valid-pixel counts. Metrics in the JSON file are fractions, not percentages. The five foreground classes enter macro F1/mIoU, while overall accuracy includes all six regular classes; ignore index 6 excludes padding and ignored reference pixels.

The result directory must not already exist. Use another output path for a repeated evaluation. Do not use the test scores to tune the model or select between configurations. The earlier CPU demo's full/eroded evaluation was a functional test only; do not treat its metrics as benchmark results.

### 7. Generate overlays and area statistics

```bash
python geoseg/create_potsdam_overlays.py --masks fig_results/potsdam/unetformer_benchmark --images data/potsdam/test/images_1024 --original-images data/potsdam/test_images --output fig_results/potsdam/unetformer_benchmark/overlays --pixel-size 0.05 --stride 1024
```

The existing overlay tool produces annotated PNG overlays and `flaechenstatistik.csv` with predicted class areas and percentages. The Potsdam ground sampling distance is 0.05 m/pixel. The statistics exclude padded areas using the original tile dimensions and patch geometry. They describe predictions, not independently verified survey measurements. Use the actual ground sampling distance for other aerial imagery. No second inference is required for overlay generation.

### 8. Regression tests and reproducibility

```bash
python -m unittest discover -s geoseg/tests -p test_potsdam_benchmark.py
python -m unittest discover -s geoseg/tests -p test_potsdam_runtime.py
```

Keep the code revision, environment versions, `split_manifest.json`, `patch_manifest.json`, resolved runtime settings and selected validation checkpoint with the final experiment results. The fixed split, full/eroded references, color-tolerant decoding and ignore-index padding remain unchanged by the staged training update.
