# Potsdam runtime profiles and staged training

The three stages share `tools/potsdam_runtime.py`. All commands assume the working directory is `analysis/airs/` and the repository is `geoseg/`.

## Automatic defaults

| Setting | Windows CPU | Windows CUDA | Linux CPU | Linux CUDA |
| --- | ---: | ---: | ---: | ---: |
| Training batch size | 8 | 8 | 8 | 8 |
| Validation batch size | 8 | 8 | 8 | 8 |
| Workers | 0 | 0 | 1 | 1 |
| Pin memory | 0 | 1 | 0 | 1 |
| Prefetch factor | Disabled | Disabled | 1 | 1 |
| Mosaic ratio | 0.25 | 0.25 | 0.25 | 0.25 |

The policy detects the OS with `platform.system()` and CUDA availability with `torch.cuda.is_available()`. It selects a single CUDA device when available, otherwise CPU; other OSes default to zero workers, and other accelerators are not automatically selected. An explicit CUDA request fails if CUDA is unavailable. The table defines initial profiles, not estimates of available memory or guarantees that batch size eight fits on every GPU. The pilot is intended to exercise the exact runtime settings used for the final run. All three stages share optimizer, learning rates, loss, architecture, augmentation and data paths. See `README_training.md` in the update package (or the corresponding README training section after installation) for the complete workflow.

| Config | Epochs | Default train base samples/epoch | Default val samples/epoch |
| --- | ---: | ---: | ---: |
| `config/potsdam/unetformer_demo.py` | 1 | 16 | 8 |
| `config/potsdam/unetformer_pilot.py` | 3 | 96 | 36 |
| `config/potsdam/unetformer.py` | 45 | 2,376 | 36 |

The demo uses two complete training batches and one validation batch (subject to the available dataset size). The pilot's 96-sample target is rounded up to a full training batch, capped by the available complete batches. Both sample reproducibly by sorted patch ID using seed 42. The full underlying training dataset remains available to mosaic augmentation, so the subset counts describe base loader samples, not all distinct images used for augmentation. All three stages start fresh; the independent 504-patch test dataset is not evaluated during training. Validation uses the separate 36-patch split. Run demo, pilot, then full in fresh processes and keep the same runtime overrides between stages.

## Runtime overrides

| Environment variable | Value |
| --- | --- |
| `GEOSEG_DEVICE` | `auto`, `cpu`, `cuda` |
| `GEOSEG_TRAIN_BATCH_SIZE` | Positive integer, default 8 |
| `GEOSEG_VAL_BATCH_SIZE` | Positive integer, default 8 |
| `GEOSEG_NUM_WORKERS` | Nonnegative integer, default 0 or 1 as above |
| `GEOSEG_PIN_MEMORY` | `0` or `1`, default determined by the selected device |
| `GEOSEG_PREFETCH_FACTOR` | Positive integer, default 1, used only when workers > 0 |
| `GEOSEG_MOSAIC_RATIO` | 0–1, default 0.25 |
| `GEOSEG_RUN_NAME` | Optional exact custom filename, otherwise automatically generated |

PowerShell example for a memory-constrained CUDA GPU:

```powershell
$env:GEOSEG_DEVICE = 'cuda'
$env:GEOSEG_TRAIN_BATCH_SIZE = '2'
$env:GEOSEG_VAL_BATCH_SIZE = '2'
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_demo.py
```

Bash example for a Linux host where multiprocessing is problematic:

```bash
export GEOSEG_NUM_WORKERS=0
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_demo.py
```

These assignments remain active for later commands in the same shell. Use the same settings for the pilot and full run. To clear overrides in PowerShell, run `Get-ChildItem Env:GEOSEG_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }`. In Bash, run `unset GEOSEG_DEVICE GEOSEG_TRAIN_BATCH_SIZE GEOSEG_VAL_BATCH_SIZE GEOSEG_NUM_WORKERS GEOSEG_PIN_MEMORY GEOSEG_PREFETCH_FACTOR GEOSEG_MOSAIC_RATIO GEOSEG_RUN_NAME`.

Automatic experiment names distinguish the stage and runtime profile. The full Windows CPU profile retains `unetformer-r18-768crop-ms-e45-benchmark-cpu-b8-v8-w0-p0-m0.25`. Set a unique `GEOSEG_RUN_NAME` for each repeated run if desired; do not share one custom name across the stages. Record the chosen best validation checkpoint path. If evaluating with different training environment overrides, use `potsdam_benchmark_test.py --checkpoint <actual-checkpoint-path>` to load the intended checkpoint. The evaluation script's own device, batch size and worker options are independent of these training overrides.

## Verified Windows CPU diagnostics (2026-12-15)

The local environment used Python 3.8.20, PyTorch 2.4.1+cpu, Lightning 2.3.0 and 12 logical CPU cores. The original full configuration stopped at the beginning of training without a traceback. The previous reduced CPU demo and five-epoch, 100-patch pilot both completed successfully; the demo's dual-reference evaluation and overlays/area statistics also worked. The following targeted probes used the complete dataset:

| Probe | Train batch | Workers | Mosaic | Outcome |
| --- | ---: | ---: | ---: | --- |
| Baseline | 1 | 0 | 0 | Passed |
| Batch-size sweep | 2, 4, 8 | 0 | 0 | Passed |
| Multiprocessing | 1 | 4 | 0 | VS Code window terminated with an OOM error |
| Forced mosaic | 1 | 0 | 1.0 | 4 optimizer steps passed |
| Combined | 8 | 0 | 0.25 | 20 optimizer steps passed |

The combined run also used validation batch size 8, disabled pinning and the complete 2,376/36/504 dataset definitions. All 20 optimizer steps and limited validation finished. This strongly implicates DataLoader multiprocessing and associated memory pressure in the crash, but the VS Code error is not a direct measurement of Python process memory. The new Windows defaults reproduce the successful combined profile. A complete epoch and long-duration run with that profile have not yet been verified. Linux and CUDA defaults are user-selected initial policies, not hardware-verified results. The CPU-only PyTorch build cannot use CUDA even if a supported GPU is physically present.

## Troubleshooting on a new machine

Start with the demo, not a full benchmark. If it fails, record the printed settings, inspect available memory (on Windows, Task Manager > Performance > Memory > Committed; on Linux, also check shared memory for workers), and use the probe to isolate one variable at a time. On Windows prefer a standalone PowerShell or Miniconda terminal to avoid losing the terminal with a VS Code renderer crash. The `num_workers` warning from Lightning is a throughput suggestion, not a requirement. Keep zero workers on the affected Windows machine.

Check software and GPU availability:

```bash
python -c "import torch; print(torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"
```

Run a short probe using the detected defaults (or any existing shell overrides):

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batches 4
```

The probe loads the full training/validation config, but limits training to four optimizer steps by default and validation to two batches (plus sanity checks). It creates no checkpoints or test predictions. Command-line options override the environment only for that process. Unlike the previous probe version's default profile, the new default now uses batch size eight and mosaic 0.25. For the low-memory baseline explicitly specify **all** relevant settings:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 1 --val-batch-size 1 --workers 0 --pin-memory 0 --mosaic 0
```

To isolate batch memory, keep other factors fixed and increase the batch size from 1 to 2, then 4, then 8 only as memory allows. For example:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 2 --val-batch-size 1 --workers 0 --pin-memory 0 --mosaic 0
```

On a host with sufficient RAM, you can separately test one worker with prefetch factor one and otherwise unchanged settings:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 1 --val-batch-size 1 --workers 1 --prefetch-factor 1 --pin-memory 0 --mosaic 0
```

To exercise the mosaic augmentation path on every sample independently:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 1 --val-batch-size 1 --workers 0 --pin-memory 0 --mosaic 1
```

For the previously verified Windows CPU combination:

```powershell
python -X faulthandler -u geoseg/probe_potsdam_training.py --device cpu --batch-size 8 --val-batch-size 8 --workers 0 --pin-memory 0 --mosaic 0.25 --batches 20
```

Do not repeat the four-worker failure on the affected machine. A short successful probe is a clue, not proof of long-run stability. If the demo passes but the pilot fails, consider memory growth across batches or epochs, worker startup/shutdown, augmentation and other runtime issues. The last `STAGE`/`BATCH` message identifies the last reported boundary (batch loading, forward/loss, backward or optimizer step); native or asynchronous CUDA failures may surface later. Capture exit codes immediately (`$LASTEXITCODE` on PowerShell, `echo $?` in Bash), and on Windows check Event Viewer for resource-exhaustion or application errors. Stop increasing resource pressure after OOM. On CUDA, temporarily disabling asynchronous execution with `CUDA_LAUNCH_BLOCKING=1` may help localize GPU errors; it is not a performance setting.

If a reduced configuration succeeds, apply the corresponding `GEOSEG_*` override before repeating the demo and pilot and proceeding to full training. Reducing batch size or changing mosaic augmentation affects the training protocol and should be documented when comparing scores. Merely changing worker count primarily changes data-loading performance and RNG execution, so it does not guarantee bitwise-identical training. Do not introduce mixed precision or gradient accumulation without separately testing and documenting the resulting optimization changes.

## Installation and verification

Install the files listed in `INSTALL.md`. Ensure `train_supervision.py` passes `accelerator=getattr(config, 'accelerator', 'auto')` to `pl.Trainer` (the edit was introduced in the previous runtime update). The new config files do not need any other training-entry-point change. Verify the policy with:

```bash
python -m unittest discover -s geoseg/tests -p test_potsdam_runtime.py
```

The regression tests simulate Windows/Linux CPU and CUDA, verify overrides and invalid settings, stage sizes, shared loader settings, independent test data, and unique checkpoint names. The local authoring environment uses Python 3.13; Python 3.8 syntax is checked separately. Real Windows/CUDA model training is not tested by these regression tests. Run the actual demo/pilot on the target machine before starting a 45-epoch experiment.

In the authoring Linux environment, a separate integration smoke test with real PyTorch 2.10.0+cpu and Lightning 2.6.5 used simulated GeoSeg datasets and a tiny model. With the new default batch size eight, one worker and prefetch factor one, the demo completed two optimizer steps and one validation batch; the three-epoch pilot completed 36 optimizer steps and 15 validation batches. This verifies the stage/loader integration, not real UNetFormer memory requirements, actual mosaic augmentation, or CUDA execution.
