# GeoSeg Adaptation for the City of Kiel

Semantic segmentation of aerial imagery for municipal land-cover mapping and surface-area analysis. This project builds on [GeoSeg](https://github.com/WangLibo1995/GeoSeg), a PyTorch-based remote-sensing segmentation toolbox, and provides a reproducible UNetFormer workflow using the ISPRS Potsdam benchmark.

The goal is to learn to distinguish impervious surfaces, buildings, low vegetation, trees, cars and clutter, then turn the predicted segmentation masks into visual overlays and class-area statistics. Potsdam provides labeled imagery for development and evaluation before transferring a model to aerial imagery of Kiel. Benchmark accuracy on Potsdam does not by itself establish accuracy on Kiel imagery.

## Contents

1. [Project overview](#1-project-overview)
2. [Install and clone the repository](#2-install-and-clone-the-repository)
3. [Set up the Python environment](#3-set-up-the-python-environment)
4. [Download and prepare the Potsdam dataset](#4-download-and-prepare-the-potsdam-dataset)
5. [Check annotation colors and generate patches](#5-check-annotation-colors-and-generate-patches)
6. [Automatic runtime configuration](#6-automatic-runtime-configuration)
7. [Train in three stages: demo, pilot, full](#7-train-in-three-stages-demo-pilot-full)
8. [Evaluate the final model](#8-evaluate-the-final-model)
9. [Create overlays and area statistics](#9-create-overlays-and-area-statistics)
10. [Troubleshooting](#10-troubleshooting)
11. [Verification, reproducibility and project status](#11-verification-reproducibility-and-project-status)
12. [Other datasets, models and custom aerial imagery](#12-other-datasets-models-and-custom-aerial-imagery)
13. [References and license](#13-references-and-license)

## 1. Project overview

The complete Potsdam workflow is:

```text
Original RGB orthophotos + full and eroded ground-truth labels
                             |
                  Fixed split of original tiles
                             |
          Check label colors, generate aligned 1024 px patches
                             |
                  Detect CPU/CUDA and OS defaults
                             |
                 Demo (quick machine test, 1 epoch)
                             |
                  Pilot (stability test, 3 epochs)
                             |
                  Full training (45 epochs)
                             |
                  Select best validation checkpoint
                             |
                 Inference on independent test tiles
                     /                       \
          Full-mask metrics          Eroded-mask metrics
                     \                       /
                  Predictions, overlays, area statistics
```

This adaptation adds a fixed train/validation/test protocol, preservation of both test label variants, explicit handling of annotation color deviations and padded pixels, hardware-aware training settings, and staged machine tests. A single set of test predictions is used for both evaluation variants.

The complete setup is described below. The **Windows CPU example** uses the software versions and runtime policy that were established through local experiments. The same data and training commands also apply to Linux and NVIDIA CUDA systems; choose the appropriate PyTorch installation in section 3. No GPU is necessary to run the demo or pilot, but full training is computationally demanding.

### Main scripts and configurations

| File | Purpose |
| --- | --- |
| `prepare_potsdam.py` | Copy original tiles into the fixed benchmark split and record the source files. |
| `tools/potsdam_benchmark_patches.py` | Validate annotation colors and generate aligned image/class-index patches. |
| `tools/potsdam_runtime.py` | Shared OS/device policy, datasets, model and optimizer settings. |
| `config/potsdam/unetformer_demo.py` | One-epoch machine test with the selected runtime settings. |
| `config/potsdam/unetformer_pilot.py` | Three-epoch pilot with a small training subset and full validation. |
| `config/potsdam/unetformer.py` | Full 45-epoch benchmark. |
| `train_supervision.py` | Shared PyTorch Lightning training entry point. |
| `probe_potsdam_training.py` | Short diagnostic runs with explicit runtime settings and stage tracing. |
| `potsdam_benchmark_test.py` | Independent test inference and dual-reference metrics. |
| `create_potsdam_overlays.py` | Color-coded overlays and predicted class-area statistics. |

## 2. Install and clone the repository

### Prerequisites

- Git: [Git for Windows](https://git-scm.com/download/win) or your Linux package manager.
- Conda: [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main) is sufficient. Install for your OS and architecture.
- An internet connection for cloning, downloading the dataset, installing dependencies and obtaining pretrained backbone weights.
- Sufficient RAM and local disk space. As a planning allowance, reserve at least 40–60 GB for the extracted Potsdam RGB imagery and masks, copied tiles, generated patches, logs and results. Keep additional space for archives and multiple experiments; actual storage depends on file compression.
- For GPU training only: a supported NVIDIA GPU and compatible driver. CPU users do not need CUDA or an NVIDIA driver.

An editor such as [Visual Studio Code](https://code.visualstudio.com/) is optional. On Windows a standalone PowerShell or Miniconda terminal is recommended for training, especially when diagnosing memory problems. If `conda` is unavailable in PowerShell, use the Miniconda Prompt or initialize the shell with `conda init powershell`, then reopen it.

### Windows example (PowerShell)

Open a terminal in the location where you want the project to live (for example, your Documents folder):

```powershell
New-Item -ItemType Directory -Force -Path analysis/airs, analysis/datasets/Potsdam
Set-Location analysis/airs
git clone https://github.com/henrikhorst/GeoSegAdaptionCityOfKiel.git geoseg
```

### Linux example (Bash)

```bash
mkdir -p analysis/airs analysis/datasets/Potsdam
cd analysis/airs
git clone https://github.com/henrikhorst/GeoSegAdaptionCityOfKiel.git geoseg
```

A public checkout can also be downloaded as a ZIP from GitHub and extracted into `analysis/airs/geoseg/`; Git is preferable for tracking the exact revision.

### Directory layout and working directory

```text
analysis/
├── airs/                         # WORKING DIRECTORY for the following commands
│   ├── geoseg/                   # Git repository (lowercase checkout name)
│   │   ├── README.md
│   │   ├── requirements.txt
│   │   ├── prepare_potsdam.py
│   │   ├── train_supervision.py
│   │   ├── probe_potsdam_training.py
│   │   ├── potsdam_benchmark_test.py
│   │   ├── create_potsdam_overlays.py
│   │   ├── config/potsdam/
│   │   ├── geoseg/               # Python package inside the repository
│   │   ├── tools/
│   │   └── tests/
│   ├── data/potsdam/             # Generated by dataset preparation
│   ├── pretrain_weights/          # Optional local weights for other architectures
│   ├── model_weights/             # Training checkpoints (generated)
│   ├── lightning_logs/            # Training logs (generated)
│   └── fig_results/              # Predictions and area statistics (generated)
└── datasets/
    └── Potsdam/                  # Original extracted dataset, outside the repository
```

**All subsequent commands are run from `analysis/airs/`, not `analysis/airs/geoseg/`.** Relative paths in the code and configuration depend on the terminal's current working directory. Linux paths are case-sensitive; use the lowercase clone name `geoseg` shown above. The original source data is accessed via `../datasets/Potsdam` from `airs/`.

The checkout must contain the updated files listed in section 1, including the three staged configurations and the color-tolerant patch tool. The training entry point must honor the configuration's `accelerator` value in its `pl.Trainer(...)` call (`accelerator=getattr(config, 'accelerator', 'auto')`). If these are missing, update to the revision containing the complete adaptation before continuing. A new user of that revision does not need to download or run any of the historical update installers.

## 3. Set up the Python environment

The local Windows reference environment used Python **3.8.20**, PyTorch **2.4.1+cpu** and PyTorch Lightning **2.3.0**. The commands below target that software generation on Windows/Linux. They are a starting point for reproducing the working environment, not a fully locked or freshly verified dependency set. Python 3.8 has reached end of life; for new long-term deployments prefer a maintained Python version and compatible package set after verifying the demo and pilot. Very recent GPUs may require a newer PyTorch/CUDA build.

### Create the Conda environment (all platforms)

```bash
conda create -n geoseg python=3.8.20 -y
conda activate geoseg
python --version
```

Activate this environment whenever you open a new terminal to work on the project. If you already have a compatible working environment, reuse it rather than reinstalling packages unnecessarily.

### Choose one PyTorch installation

Install **only one** of the following options. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) and [PyTorch 2.4.1 installation matrix](https://docs.pytorch.org/get-started/previous-versions/) for supported operating systems, hardware and driver combinations.

**Option A — CPU (Windows or Linux)**

This is the recommended option for the Windows CPU example:

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

**Option B — NVIDIA CUDA (Windows or Linux)**

First verify that `nvidia-smi` recognizes the GPU and driver. Choose a PyTorch build compatible with both the GPU architecture and installed driver. For example, for a system supporting CUDA 12.1 with the PyTorch 2.4.1 release:

```bash
nvidia-smi
python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
```

Other builds for this release include `cu118` and `cu124`. Do not assume the CUDA version reported by `nvidia-smi` must exactly equal the PyTorch build version; use the official compatibility guidance. Prebuilt PyTorch wheels include their CUDA runtime dependencies, so a separate CUDA toolkit is not normally required for UNetFormer. Compiling optional CUDA extensions for other models can require additional development tools.

### Install project dependencies (all platforms)

```bash
python -m pip install -r geoseg/requirements.txt "pytorch-lightning==2.3.0" "albumentations==1.3.1" "numpy<2" Pillow
python -m pip check
```

The Albumentations and NumPy constraints avoid common API incompatibilities with the older GeoSeg implementation. Other dependencies are governed by the repository requirements and the package resolver. If installation reports a conflict, do not force incompatible versions or upgrade the working PyTorch installation blindly; inspect the requirements and use a separate environment for changes. If a binary dependency is unavailable for Python 3.8 on your platform, a newer compatible environment may be required.

Mamba-based models are optional and have additional dependencies; they are not required for this UNetFormer workflow. See section 12.

### Verify installation and hardware

```bash
python -c "import torch; import pytorch_lightning as pl; import numpy; import albumentations; import PIL; import cv2; import timm; print('PyTorch:', torch.__version__); print('Lightning:', pl.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"
```

Expected core output for the reference Windows CPU setup:

```text
PyTorch: 2.4.1+cpu
Lightning: 2.3.0
CUDA build: None
CUDA available: False
GPU count: 0
```

For CUDA training, `CUDA available` must be `True`. If it is false despite a supported installed GPU, see troubleshooting in section 10.

UNetFormer initializes a pretrained timm backbone by default. Allow internet access on the first run so the weights can be downloaded and cached. For an offline environment, arrange for those weights to be available in the local timm cache, or explicitly configure offline model initialization and record the change. A full-model checkpoint from a previous demo or random split is not a substitute for backbone pretraining.

### Optional configuration regression test

```bash
python -m unittest discover -s geoseg/tests -p test_potsdam_runtime.py
```

This tests the runtime policy and stage configuration using simulated components. It does not require the Potsdam imagery or prove that the real model fits into a particular machine's memory.

## 4. Download and prepare the Potsdam dataset

### Obtain the original imagery and labels

Use the official [ISPRS urban semantic labeling benchmark download page](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx) and [Potsdam dataset description](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx). Follow the dataset's access and redistribution conditions. The data is not included in the Git repository.

The benchmark uses 6000 × 6000-pixel orthophoto tiles with a ground sampling distance of 5 cm. From the Potsdam download, extract the following components (archive names commonly used by the distribution are listed):

| Archive | Contents | Required? |
| --- | --- | --- |
| `2_Ortho_RGB.zip` | RGB orthophotos | Yes |
| `5_Labels_all.zip` | Complete ground-truth segmentation masks | Yes |
| `5_Labels_all_noBoundary.zip` | Reference masks with ignored object boundaries | Yes, for the 14 test tiles |
| IRRG/RGBIR imagery, DSM/nDSM | Extra spectral or height information | No, not for this RGB model |

If the download is a larger `Potsdam.zip` containing these archives, extract the required inner archives as well. In Windows Explorer use **Extract All**; on Linux use an archive manager or `unzip`. The preparation script reads extracted TIFFs, not ZIP contents. There is no need to manually rename the individual source files.

Example after extraction:

```text
analysis/datasets/Potsdam/
├── RGB/
│   ├── top_potsdam_2_10_RGB.tif
│   ├── top_potsdam_2_13_RGB.tif
│   └── ...
├── Labels/
│   ├── top_potsdam_2_10_label.tif
│   ├── top_potsdam_2_13_label.tif
│   └── ...
└── Labels_noBoundary/
    ├── top_potsdam_2_13_label_noBoundary.tif
    └── ...
```

These subfolder names are examples. Nested folders and `.tiff` extensions are accepted by preparation. Avoid duplicate RGB tiles or duplicate files of the same label variant within the searched source directories. Full and eroded variants are distinct and may coexist. The original label TIFFs are used as supplied; the optional color-decoding workaround is documented in section 5.

### Fixed benchmark split

This adaptation follows the split described in the accepted [UNetFormer manuscript](https://www.research.lancs.ac.uk/portal/services/downloadRegister/359582221/UNetFormer_accepted.pdf), rather than randomly splitting all available tiles.

| Split | Tiles | Reference | Purpose |
| --- | ---: | --- | --- |
| Train | 22 | Full | Model fitting |
| Validation | 1 (`2_10`) | Full | Checkpoint selection and configuration decisions |
| Test | 14 | Full and eroded | Final held-out evaluation |
| Excluded | 1 (`7_10`) | — | Known annotation issue in the published protocol |

The test tile IDs are:

```text
2_13  2_14  3_13  3_14  4_13  4_14  4_15
5_13  5_14  5_15  6_13  6_14  6_15  7_13
```

Splitting before patch generation and augmentation prevents patches from a single original tile being assigned to different splits. Adjacent tiles may still share spatial context. Training, validation and testing are separate; never use the test tiles to choose hyperparameters or the best checkpoint. Do not initialize the benchmark from the old random 80/20 split checkpoint, as it may have seen official test tiles.

All 37 included tiles require RGB and full labels; the 14 test tiles also require their official eroded references. The excluded tile is not required. The script does not generate eroded masks from the full references and never substitutes one mask variant for the other.

### Prepare the data (once)

From `analysis/airs/`, optionally preview the fixed split without copying any data:

```bash
python geoseg/prepare_potsdam.py --source ../datasets/Potsdam --output data/potsdam --dry-run
```

Then run:

```bash
python geoseg/prepare_potsdam.py --source ../datasets/Potsdam --output data/potsdam
```

The `--output` argument defaults to `data/potsdam`. For separate source directories, replace `--source` with both `--images-dir` and `--labels-dir`; the latter must contain both full and eroded variants. For example:

```bash
python geoseg/prepare_potsdam.py --images-dir ../datasets/Potsdam/RGB --labels-dir ../datasets/Potsdam --output data/potsdam
```

The labels search root must contain both variants, including nested folders. Using the common parent `../datasets/Potsdam` in this example includes both `Labels/` and `Labels_noBoundary/`; the script filters labels by filename.

If you are already in `analysis/airs/geoseg/`, the equivalent preparation command is:

```bash
python prepare_potsdam.py --source ../../datasets/Potsdam --output ../data/potsdam
```

Return to `analysis/airs/` (`cd ..`) before proceeding.

The preparation script copies the original TIFFs into the corresponding folders, preserves both label variants and records their source paths in `split_manifest.json`. It validates required IDs and filenames, rejects duplicate or missing files, and refuses to overwrite an existing output directory. Original files are not changed. Pixel content and dimensions are checked in the following step.

If you already generated the current benchmark dataset successfully, skip preparation. If `data/potsdam/` contains an older random split, archive the entire directory (including its patches) before preparing the new split. For example, **only if the old directory exists**, use one of the following:

PowerShell:

```powershell
Move-Item data/potsdam ("data/potsdam_legacy_" + (Get-Date -Format yyyyMMdd_HHmmss))
```

Bash:

```bash
mv data/potsdam "data/potsdam_legacy_$(date +%Y%m%d_%H%M%S)"
```

Do not archive or delete `../datasets/Potsdam`, the original source dataset. Do not combine old and new patches or use the legacy random-split CLI options with this strict benchmark preparation.

## 5. Check annotation colors and generate patches

### Label encoding and evaluation variants

ISPRS Potsdam uses color-coded semantic annotations. The patch tool converts these to one integer per pixel, which is the form needed by UNetFormer training and evaluation.

| Class index | Land-cover class | Source annotation RGB |
| ---: | --- | --- |
| 0 | Impervious surface (`ImSurf`) | 255, 255, 255 |
| 1 | Building | 0, 0, 255 |
| 2 | Low vegetation (`LowVeg`) | 0, 255, 255 |
| 3 | Tree | 0, 255, 0 |
| 4 | Car | 255, 255, 0 |
| 5 | Clutter/background | 255, 0, 0 |
| 6 | Ignore (not a predicted class) | 0, 0, 0 |

The RGB prediction/visualization palette may use orange for cars instead of the original annotation yellow. Do not decode visualization PNGs as training ground truth.

The full reference (`_label.tif`) retains annotated object boundaries. The eroded reference (`_label_noBoundary.tif`) excludes uncertain object-boundary pixels, following the [ISPRS evaluation protocol](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx), which uses a three-pixel-radius erosion. The original GeoSeg `--eroded` option selects this existing filename variant; it does not calculate erosion. Our benchmark-specific patch tool processes both variants together, so no `--eroded` flag or second patch-generation command is needed. Ignore index 6 also excludes artificial padding from training loss and evaluation metrics.

### Known annotation color deviations

Some versions of the Potsdam data contain annotation colors that differ from the official RGB palette. In particular, [TorchGeo issue #1727](https://github.com/torchgeo/torchgeo/issues/1727) reports that `top_potsdam_4_12_label.tif` from `5_Labels_all.zip` appears to contain an overlay rather than a pure label mask; a proper mask is reported in `5_Labels_for_participants.zip`.

For simplicity, the current project keeps the existing training tiles and original source files and uses explicit color-tolerant decoding. With `--color-tolerance 64`, a pixel is assigned to its nearest valid palette corner only if each RGB component differs from the corresponding official value by at most 64. Colors outside this tolerance and the unused magenta palette corner cause an error. Exact palette colors are preserved. For example `(2, 2, 214)` is mapped to Building and `(2, 215, 214)` to LowVeg. The original TIFFs are never altered.

The local label preflight on the reference dataset reported:

| Full training mask | Corrected pixels | Share of tile | Maximum channel deviation |
| --- | ---: | ---: | ---: |
| `top_potsdam_4_12_label.tif` | 36,000,000 | 100% | 42 |
| `top_potsdam_6_7_label.tif` | 246,304 | 0.6842% | 3 |
| Other 49 masks | 0 | 0% | 0 |
| **Total** | **36,246,304 / 1,836,000,000** | **1.9742% of checked pixels** | **42** |

Only two training masks required tolerant decoding, and none of their corrected pixels mapped to the ignore class. The validation mask and all 28 test masks (full and eroded) already used the exact palette. These figures describe the inspected local dataset, not every possible ISPRS download.

**Scientific limitation:** mapping a color to a valid class is not proof of correct annotation semantics. In particular, the color correction of `4_12` is a pragmatic workaround, not a verified reconstruction of the proper ground truth. It can affect the trained model and its measured accuracy. It does not change validation or test labels in the observed dataset. Replacing suspect source masks with verified official masks and regenerating the prepared data is an optional stricter reproduction, not necessary for the workflow below.

### Check labels without writing patches

```bash
python geoseg/tools/potsdam_benchmark_patches.py --data-root data/potsdam --color-tolerance 64 --check-labels
```

This checks all 51 required masks (22 train, 1 validation, 14 full test, 14 eroded test), their dimensions and the consistency of the two test references outside ignored pixels. It reports color corrections by file and does not change any files or generate patches. Expected final message for the local reference dataset:

```text
Label check passed: 51 masks, 36,246,304 / 1,836,000,000 pixels need color correction. No files written.
```

If using another download, review the actual reported corrections, especially in validation and test masks. Investigate errors instead of simply raising the tolerance. Use strict `--color-tolerance 0` (also the tool's default) for verified, exact-palette masks. Use the same tolerance for the preflight and the subsequent patch generation.

### Generate patches (once)

```bash
python geoseg/tools/potsdam_benchmark_patches.py --data-root data/potsdam --color-tolerance 64
```

The tool creates a shared 1024 × 1024 grid with stride 1024. Training retains the upstream original, horizontal-flip and vertical-flip whole-tile variants; validation and test patches are not augmented. Full and eroded test masks use identical patch positions and names, with one shared RGB image set. Labels are padded with ignore index 6 rather than a regular class. Patches at the bottom and right edges contain padded pixels because 6000 is not divisible by 1024.

Expected counts for the standard dataset:

| Split | Original tiles | Image patches | Mask type |
| --- | ---: | ---: | --- |
| Training | 22 | 2,376 | Full |
| Validation | 1 | 36 | Full |
| Test | 14 | 504 | Full + eroded (two mask sets) |
| **Total** | **37** | **2,916** | |

The exact split counts are checked by the staged runtime configuration. The generated structure is:

```text
data/potsdam/
├── train_images/          # Original-size RGB tiles
├── train_masks/           # Full labels
├── val_images/
├── val_masks/
├── test_images/
├── test_masks/            # Full labels
├── test_masks_eroded/     # Official *_label_noBoundary.tif references
├── split_manifest.json
├── patch_manifest.json
├── train/
│   ├── images_1024/       # RGB TIFF patches
│   └── masks_1024/        # Class-index PNG masks
├── val/
│   ├── images_1024/
│   └── masks_1024/
└── test/
    ├── images_1024/
    ├── masks_1024/        # Full class-index masks
    ├── masks_1024_eroded/ # Eroded class-index masks
    └── masks_1024_rgb/    # Full color ground truth for visualization
```

`patch_manifest.json` records actual patch counts, tile dimensions, the `color_policy` tolerance and per-tile `label_color_stats`, including corrected-pixel fractions and counts by class. Keep both manifests with your experiment results. The patch tool refuses to mix its output with an existing run. If regeneration is needed, archive the existing `train/`, `val/`, `test/` patch directories and `patch_manifest.json` together; retain the prepared TIFFs and `split_manifest.json` unless intentionally changing them. Do not mix output from the original `tools/potsdam_patch_split.py` into these folders.

Once these steps succeed, all runtime profiles and all three training stages can reuse the same data. Changing batch size, worker count or device does not require regeneration.

## 6. Automatic runtime configuration

The three UNetFormer configurations share `tools/potsdam_runtime.py`. At startup it detects the OS with `platform.system()` and CUDA availability with `torch.cuda.is_available()`. The default is one CUDA GPU if available, otherwise CPU. An installed GPU alone is insufficient: the PyTorch build and driver must support it. Other accelerators such as Apple MPS are not automatically selected by this policy.

### Default profiles

| Setting | Windows CPU | Windows CUDA | Linux CPU | Linux CUDA |
| --- | ---: | ---: | ---: | ---: |
| Training batch size | 8 | 8 | 8 | 8 |
| Validation batch size | 8 | 8 | 8 | 8 |
| DataLoader workers | 0 | 0 | 1 | 1 |
| Pinned memory | Off | On | Off | On |
| Prefetch factor | Disabled | Disabled | 1 | 1 |
| Mosaic augmentation ratio | 0.25 | 0.25 | 0.25 | 0.25 |

Other operating systems default to zero workers. Prefetching is only configured with at least one worker. These settings are starting profiles, not estimates of available RAM or GPU VRAM. A GPU with limited VRAM may require smaller batches, and even a CPU machine may require an override. The purpose of the demo and pilot is to check the selected profile before committing to a long training run.

On the reference Windows CPU machine, four DataLoader workers coincided with a VS Code window out-of-memory crash, whereas batch size eight and mosaic ratio 0.25 with zero workers passed the combined training probe. The zero-worker default is deliberate: it loads data in the main process and avoids worker-process and prefetched-batch memory overhead. It does not prevent PyTorch from using multiple CPU compute threads. The Linux and CUDA defaults are proposed starting values, not yet validated on every target machine.

**Windows CPU example:** after installing the CPU PyTorch build in section 3, no environment variables or Python edits are needed to select the Windows CPU profile. The startup output reports the selected hardware, batch sizes, workers, pinning, mosaic ratio, stage, epoch count, dataset sizes and run name. Compare these with the table before continuing.

### Optional overrides (all three stages)

| Environment variable | Default / accepted value |
| --- | --- |
| `GEOSEG_DEVICE` | `auto` (CUDA if available, otherwise CPU); or `cpu`, `cuda` |
| `GEOSEG_TRAIN_BATCH_SIZE` | `8`; positive integer |
| `GEOSEG_VAL_BATCH_SIZE` | `8`; positive integer |
| `GEOSEG_NUM_WORKERS` | `0` on Windows/other non-Linux systems, `1` on Linux; nonnegative integer |
| `GEOSEG_PIN_MEMORY` | `1` on the selected CUDA device, `0` on CPU; `0` or `1` |
| `GEOSEG_PREFETCH_FACTOR` | `1`; positive integer, used only when workers > 0 |
| `GEOSEG_MOSAIC_RATIO` | `0.25`; number between 0 and 1 |
| `GEOSEG_RUN_NAME` | Automatically generated; optional exact custom experiment name |

An explicit CUDA request fails if CUDA is unavailable, rather than silently switching to CPU. Use `GEOSEG_DEVICE=cpu` to force CPU on a GPU-equipped machine. The other defaults follow the selected device and OS unless explicitly overridden.

For example, on a memory-constrained Windows CPU machine reduce the batch sizes before running the demo:

```powershell
$env:GEOSEG_DEVICE = 'cpu'
$env:GEOSEG_TRAIN_BATCH_SIZE = '2'
$env:GEOSEG_VAL_BATCH_SIZE = '2'
$env:GEOSEG_NUM_WORKERS = '0'
$env:GEOSEG_PIN_MEMORY = '0'
```

On a Linux machine with limited GPU VRAM, for example:

```bash
export GEOSEG_DEVICE=cuda
export GEOSEG_TRAIN_BATCH_SIZE=2
export GEOSEG_VAL_BATCH_SIZE=2
```

If Linux worker processes are problematic, additionally set `export GEOSEG_NUM_WORKERS=0`. On Windows use the PowerShell assignment `$env:GEOSEG_NUM_WORKERS = '0'`.

The overrides remain active for subsequent commands in the same terminal. Run the demo, pilot and full stage with the same settings. If any setting changes, repeat the shorter stages before starting full training. Changing the batch size or mosaic ratio changes the training protocol and should be recorded with the results.

Leave `GEOSEG_RUN_NAME` unset for automatically generated, stage-specific names. If you use it, choose a unique name for every stage and run, not one shared name across all three. This prevents accidental reuse of checkpoint and log directories.

To restore the automatic defaults, clear existing overrides:

PowerShell:

```powershell
Get-ChildItem Env:GEOSEG_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
```

Bash:

```bash
unset GEOSEG_DEVICE GEOSEG_TRAIN_BATCH_SIZE GEOSEG_VAL_BATCH_SIZE GEOSEG_NUM_WORKERS GEOSEG_PIN_MEMORY GEOSEG_PREFETCH_FACTOR GEOSEG_MOSAIC_RATIO GEOSEG_RUN_NAME
```

## 7. Train in three stages: demo, pilot, full

All commands below work in PowerShell and Bash and are executed from `analysis/airs/` with the environment activated. Complete steps 4–5 once before training. The following three stages use the same shared architecture, optimizer, loss, learning rates, scheduler, augmentation policy and device settings; only the training duration, base loader sample budget and experiment names differ.

| Stage | Configuration | Epochs | Base train samples / epoch | Validation samples / epoch | Train batches / epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| Demo | `unetformer_demo.py` | 1 | 16 | 8 | 2 |
| Pilot | `unetformer_pilot.py` | 3 | 96 | 36 | 12 |
| Full | `unetformer.py` | 45 | 2,376 | 36 | 297 |

Counts assume the default batch sizes of 8. The demo uses two complete training batches and one validation batch. The pilot rounds its 96-base-sample budget up to a complete batch when the batch size is overridden (capped by the available complete batches). Demo and pilot base samples are chosen reproducibly by sorted patch ID using seed 42. The full underlying training dataset remains available for mosaic augmentation, which may draw additional source patches, so these counts are not necessarily the total distinct images accessed by augmentation.

The full configuration preserves the upstream `drop_last=True` for training, so non-divisor batch sizes omit the final incomplete training batch per epoch. Validation uses `drop_last=False`. The independent 504-patch test dataset is defined in all three configurations but is not evaluated during training.

### 7a. Demo — quick machine test

```bash
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_demo.py
```

The demo verifies initialization, pretrained weight availability, data loading, augmentation, forward/backward computation, optimizer updates, validation and checkpoint creation using the selected runtime profile. Look for normal completion with `max_epochs=1` and a saved checkpoint. Low accuracy on this subset is expected. If it fails, do not start the pilot; use the troubleshooting guidance in section 10.

Unlike the earlier CPU-specific demo, this demo uses the same default batch size and mosaic settings as the final run. A successful demo confirms basic functionality, not long-duration memory stability.

### 7b. Pilot — three-epoch runtime stability test

```bash
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_pilot.py
```

This runs three epochs with a small training subset and **the complete validation dataset**. It checks repeated training/validation cycles, worker initialization and shutdown where applicable, optimizer/scheduler updates and checkpoint saving. At default settings it performs 36 optimizer updates in total. Check that the run reaches `max_epochs=3`, and monitor memory usage and validation metrics.

If the pilot fails, diagnose the runtime problem before proceeding. The pilot is not intended to produce a competitive segmentation model, and its test accuracy is not a criterion for changing settings. It supersedes the earlier platform-specific `unetformer_cpu_pilot.py` as the recommended intermediate stage.

### 7c. Full benchmark — train the final model

```bash
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer.py
```

Start only after the demo and pilot succeed with the same settings. The full model uses 45 epochs, all 2,376 training patches and all 36 validation patches. At batch size eight this corresponds to 297 training batches and five validation batches per epoch (13,365 training batches over 45 epochs).

Full CPU training can take several days. Estimate the workload from the measured pilot or first complete epoch; actual performance depends on CPU/GPU speed, memory, augmentation and data storage. A suitable GPU is preferable for repeated full-scale experiments. Keep monitoring the first complete epoch: short-stage success does not guarantee that memory remains stable throughout a full run.

### Model and optimization protocol

The shared configuration uses UNetFormer with a pretrained ResNet-18 backbone, six semantic classes, ignore index 6, the UNetFormer loss with auxiliary supervision, AdamW wrapped in Lookahead, and cosine annealing with warm restarts (`T_0=15`, `T_mult=2`). The initial main learning rate is `6e-4` and backbone learning rate `6e-5`, with weight decay `0.01`. Training uses the dataset's augmentation pipeline, including its 768-pixel training crop; validation and evaluation use the prepared 1024-pixel patches. The default mosaic ratio is 0.25. All three stages start fresh; the final stage does not continue training the demo or pilot checkpoint.

These are the standard settings in the shared code, not a guarantee of matching published scores. Reducing the batch size or disabling mosaic changes optimization; simply changing worker counts and pinning is primarily a resource/performance choice, though it may also affect random execution order.

### Checkpoints and logs

Each stage has a distinct automatically generated experiment name, including the resolved runtime profile. Outputs are located under:

```text
model_weights/potsdam/<run_name>/
lightning_logs/potsdam/<run_name>/
```

The training configuration selects the best checkpoint using `val_F1` and requests `last.ckpt` as well. The logger stores training/validation metrics (usually in a versioned subdirectory). For the default Windows CPU full run the name is:

```text
unetformer-r18-768crop-ms-e45-benchmark-cpu-b8-v8-w0-p0-m0.25
```

PowerShell example to inspect the checkpoints:

```powershell
Get-ChildItem model_weights/potsdam/unetformer-r18-768crop-ms-e45-benchmark-cpu-b8-v8-w0-p0-m0.25
```

Use the run name printed by your actual configuration on other machines. Lightning may add version suffixes to repeated checkpoint filenames. Record the path of the best validation checkpoint, not just the `last.ckpt` path. The default evaluation lookup uses `<run_name>.ckpt`; use an explicit checkpoint argument if the actual saved filename differs. If repeating a run, use a unique custom run name or archive the previous outputs first.

## 8. Evaluate the final model

After selecting the model using validation F1, evaluate the 14 independent test tiles. The benchmark script loads one checkpoint and produces one set of predictions for both full and eroded references.

Run from `analysis/airs/`:

```bash
python geoseg/potsdam_benchmark_test.py -c geoseg/config/potsdam/unetformer.py -o fig_results/potsdam/unetformer_benchmark --rgb -t lr --device auto --workers 0 --batch-size 1
```

For the Windows CPU example, `--device auto` selects CPU; use `--device cpu` if you want to force CPU. On CUDA hosts it selects CUDA when available. The inference batch size of one and zero workers are deliberate conservative defaults for this command and are independent of the training environment overrides. Omit `-t lr` to disable test-time augmentation (TTA). The evaluator also supports the upstream `-t d4` multiscale/flip option, which requires more computation. Keep TTA consistent when comparing experiments.

Keep the same training `GEOSEG_*` settings (including a custom run name, if used) active so the configuration resolves the correct checkpoint. Alternatively, pass the actual checkpoint using `--checkpoint`. For example, on the default Windows CPU profile, if the best checkpoint has the standard name:

```bash
python geoseg/potsdam_benchmark_test.py -c geoseg/config/potsdam/unetformer.py --checkpoint model_weights/potsdam/unetformer-r18-768crop-ms-e45-benchmark-cpu-b8-v8-w0-p0-m0.25/unetformer-r18-768crop-ms-e45-benchmark-cpu-b8-v8-w0-p0-m0.25.ckpt -o fig_results/potsdam/unetformer_benchmark --rgb -t lr --device cpu --workers 0 --batch-size 1
```

Check the actual filename before using the example. For a versioned filename or another profile, substitute its path. Only load checkpoints you trust; older PyTorch/Lightning loaders can deserialize arbitrary Python objects. The output directory must not already exist. Choose a new output directory when repeating evaluation, and use that path in the overlay command.

### Read the results

The evaluator writes color-coded prediction PNGs (`--rgb`) and `metrics.json` containing both `full` and `eroded` results. Each contains per-class F1 and IoU, mean F1, mean IoU (mIoU), overall accuracy (OA), valid-pixel counts and a confusion matrix. Metric values in the JSON file are fractions between 0 and 1; multiply by 100 for percentages.

- **Full-mask evaluation:** measures performance including the annotated boundaries; important for precise land-cover shapes and area estimates.
- **Eroded-mask evaluation:** ignores the reference pixels near uncertain boundaries, providing a closer match to the original GeoSeg evaluation convention.

Both comparisons use identical predictions and exclude the ignore-index pixels. Macro F1/mIoU average the five foreground classes, excluding `Clutter`; overall accuracy includes all six regular classes. Undefined class scores are handled separately by the dual-reference evaluator. Monitor Clutter even though it does not enter the macro scores, especially if using the model outside the benchmark.

For standard Potsdam data with full labels everywhere, the expected full valid-pixel count is `14 × 6000 × 6000 = 504,000,000`. The local reference dataset yielded 467,862,855 eroded-reference pixels (about 7.17% of the original pixels excluded). Padding pixels are not included. Other mask versions may have different ignored-pixel counts.

Reserve test evaluation for the final model. Do not select settings by inspecting the test scores. If a separate functional inference smoke test is required, the demo checkpoint can be evaluated with `-c geoseg/config/potsdam/unetformer_demo.py`, a separate output directory, and no TTA; this still processes all 504 test patches. Prefer to verify mechanics without using its scores to guide training. Demo scores are not final benchmark results.

## 9. Create overlays and area statistics

The overlay step operates on the color-coded predictions from section 8 and does not run inference again.

```bash
python geoseg/create_potsdam_overlays.py --masks fig_results/potsdam/unetformer_benchmark --images data/potsdam/test/images_1024 --original-images data/potsdam/test_images --output fig_results/potsdam/unetformer_benchmark/overlays --pixel-size 0.05 --stride 1024
```

The output consists of annotated overlay PNGs and `flaechenstatistik.csv`, containing estimated class areas and percentages. For Potsdam, each original pixel is 0.05 m × 0.05 m, or 0.0025 m². The overlay tool uses the original tile dimensions and patch geometry to exclude artificial right/bottom padding from the statistics. `--stride` must match the patch generation settings.

The results describe predicted land-cover classes, not independently verified cadastral or survey measurements. Use the actual ground sampling distance when working with other aerial imagery. For georeferenced mapping, preserve spatial metadata and align predictions to the source grid; this PNG/CSV workflow does not itself constitute a geospatially registered city map. Do not interpret the aggregate area of overlapping predictions as unique ground area.

### Where to find outputs

```text
analysis/airs/
├── data/potsdam/                 # Prepared tiles, manifests and patches
├── model_weights/potsdam/         # Checkpoints for demo, pilot and full run
├── lightning_logs/potsdam/        # Training and validation metrics
└── fig_results/potsdam/
    └── unetformer_benchmark/
        ├── metrics.json
        ├── *.png                 # Segmentation predictions
        └── overlays/
            ├── *.png             # Visual overlays
            └── flaechenstatistik.csv
```

## 10. Troubleshooting

### Training crashes, stalls or runs out of memory

On the reference Windows CPU machine, the original training stopped at the first epoch without a Python traceback. Four DataLoader workers later reproduced a VS Code window out-of-memory error, while zero workers allowed batch sizes 1, 2, 4 and 8 to complete short training probes. Forced mosaic augmentation also passed. This strongly suggests worker-related memory pressure rather than a failure of the model or the dataset itself, although the editor crash did not directly measure the Python process's memory usage.

The automatic Windows CPU default therefore uses zero workers, disabled pinning and the original batch size eight and mosaic ratio. The [PyTorch Windows multiprocessing notes](https://docs.pytorch.org/docs/stable/notes/windows.html) and [DataLoader documentation](https://docs.pytorch.org/docs/stable/data.html) explain worker-process and prefetch overhead.

1. Start the demo in a standalone terminal, not the full benchmark.
2. Check the startup runtime settings and monitor system memory in Windows Task Manager (Performance → Memory → Committed), or RAM, GPU VRAM and shared memory on Linux. For NVIDIA GPUs, `nvidia-smi` helps inspect GPU memory. A CUDA memory error may require a smaller batch size even with zero workers.
3. Keep `num_workers=0` on the affected Windows machine. On other hosts, try zero workers if the selected profile fails. A Lightning suggestion to increase workers is not a requirement.
4. Reduce the training and validation batch sizes to 2 or 1 if necessary, with the environment overrides in section 6. If augmentation is suspected, temporarily set `GEOSEG_MOSAIC_RATIO=0` for diagnosis.
5. Repeat the demo and pilot after any runtime changes. Do not increase memory pressure after an OOM crash. Restore the original mosaic ratio and batch size only when the target machine can support them.

### Isolate a failing parameter using short probes

The probe uses the real full-stage dataset, model, loss and optimizer, but performs only a limited number of training steps and validation batches. It does not save a checkpoint or run test inference. Arguments override environment settings only for that invocation. All commands are platform-independent unless stated otherwise.

Test the automatic profile or your active overrides:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batches 4
```

Establish a low-memory baseline on the selected device:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 1 --val-batch-size 1 --workers 0 --pin-memory 0 --mosaic 0
```

Change one factor at a time, keeping other settings fixed. For example, test a larger training batch, then 4 and 8 if memory permits:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 2 --val-batch-size 1 --workers 0 --pin-memory 0 --mosaic 0
```

On a machine with sufficient RAM, you can separately test one worker with prefetch factor one:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 1 --val-batch-size 1 --workers 1 --prefetch-factor 1 --pin-memory 0 --mosaic 0
```

Exercise mosaic augmentation on every sample:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --batch-size 1 --val-batch-size 1 --workers 0 --pin-memory 0 --mosaic 1
```

The following combination passed on the reference Windows CPU machine:

```bash
python -X faulthandler -u geoseg/probe_potsdam_training.py --device cpu --batch-size 8 --val-batch-size 8 --workers 0 --pin-memory 0 --mosaic 0.25 --batches 20
```

The output shows `STAGE` and `BATCH` boundaries for validation, data loading, forward/loss calculation, backward pass and optimizer updates. Native errors may be reported at a later boundary; the last log message is a clue, not definitive proof of the failing operation. A successful probe also does not rule out a later leak or memory exhaustion. Do not repeat the known four-worker crash on the affected machine.

After an unexpected exit, capture the process exit code immediately. PowerShell:

```powershell
$LASTEXITCODE
```

Bash:

```bash
echo $?
```

In Windows, inspect Event Viewer for resource-exhaustion and application errors. An optional PowerShell check for recent memory-exhaustion events:

```powershell
Get-WinEvent -FilterHashtable @{LogName='System'; Id=2004; StartTime=(Get-Date).AddHours(-2)} -ErrorAction SilentlyContinue | Select-Object TimeCreated, Message | Format-List
```

Linux users can also check shared memory (`df -h /dev/shm`) and system logs if worker processes are killed. CUDA users can temporarily set `CUDA_LAUNCH_BLOCKING=1` when debugging asynchronous GPU errors; remove it after debugging, as it is not a throughput optimization.

### CUDA is not detected

Run:

```bash
nvidia-smi
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"
```

| Observation | Action |
| --- | --- |
| CPU-only machine, CUDA unavailable | Normal; use the CPU workflow. |
| `CUDA build: None` on a GPU machine | CPU-only PyTorch is installed. Create/use a CUDA-compatible environment from section 3. |
| `nvidia-smi` fails on an NVIDIA machine | Check the GPU and driver installation before changing Python packages. |
| CUDA-enabled PyTorch but CUDA unavailable | Investigate driver, hardware compatibility or GPU visibility. |
| CUDA available, but training still runs on CPU | Check `GEOSEG_DEVICE` and the startup log; verify the training entry point honors the configuration's `accelerator`. |

Do not install CUDA solely because the CPU workflow prints `GPU available: False`. That is expected on CPU-only hardware or a CPU-only PyTorch build.

### Other common issues

| Symptom | Explanation / fix |
| --- | --- |
| `FileNotFoundError` or dataset path missing | Confirm the terminal is in `analysis/airs/`, the checkout is named `geoseg`, and the extracted source TIFFs exist at `../datasets/Potsdam`. |
| Duplicate or missing tile/label | Extract the required archive, check filenames and remove duplicate copies from the searched input (keep backups outside it). Both label variants are mandatory for the test tiles. |
| Unknown annotation colors | Use the preflight in section 5 with the documented tolerance of 64. Investigate unexpected colors or overlays rather than allowing unrestricted nearest-color conversion. |
| Full and eroded masks disagree | Inspect the actual source variants for the same tile and dimensions. Do not silently substitute one mask for the other. |
| Output directory already exists | Archive the previous prepared data, patches or result directory as appropriate; do not merge stale outputs with a new run. |
| Unexpected dataset counts | Expect 2,376/36/504 image patches. Verify the manifests and rebuild only if needed. |
| `unrecognized arguments: --color-tolerance` | The checkout contains the old patch tool. Update to the revision containing color-tolerance support. |
| First run downloads weights or fails offline | Allow access to pretrained backbone weights or provide the correct cached weights. |
| Deprecated timm model name or `torch.meshgrid` warning | These warnings were nonfatal in the verified environment. Diagnose actual exceptions separately. |
| Low DataLoader worker count or logging interval warning | Expected with small stages or the Windows safety profile; not a reason to increase workers. |
| `RuntimeWarning: invalid value encountered in divide` in `tools/metric.py` | Some classes may have zero metric denominators, particularly early in training. Inspect per-class values and do not treat undefined scores as meaningful. The existing training metric implementation can differ from the explicit zero-denominator handling in the final evaluator. |
| Checkpoint not found | Verify the run name, selected configuration, environment overrides and actual checkpoint filename; pass `--checkpoint` if needed. |
| Unexpectedly low accuracy | Low demo/pilot accuracy is normal. Inspect label quality, validation metrics and class imbalance before changing the full training protocol. |

## 11. Verification, reproducibility and project status

### Regression tests

Run the following from `analysis/airs/`:

```bash
python -m unittest discover -s geoseg/tests -p test_potsdam_benchmark.py
python -m unittest discover -s geoseg/tests -p test_potsdam_runtime.py
```

The benchmark tests use small synthetic TIFFs and label arrays to check split integrity, mask alignment, padding and evaluation metrics; an optional PyTorch test checks a single-pass inference workflow using a simulated model. Runtime tests simulate Windows/Linux CPU/CUDA policy and validate overrides, stage sizes and experiment names. They do not prove that the real model fits a particular GPU or that all real-data labels are correct.

### Verified Windows CPU reference (December 2026)

The local reference uses Python 3.8.20, PyTorch 2.4.1+cpu, Lightning 2.3.0 and 12 logical CPU cores. The fixed 22/1/14 split, color-tolerant patch generation, CPU training, checkpoint loading, full/eroded inference, overlay generation and area statistics have all been exercised successfully. Specifically:

| Experiment | Runtime profile | Result |
| --- | --- | --- |
| Earlier small demo | 8 base patches, 1 epoch, batch 1, 0 workers, mosaic disabled | Training, independent test inference and overlays succeeded |
| Earlier CPU pilot | 100 base patches, 5 epochs, batch 1, 0 workers, mosaic disabled | All epochs completed; final validation mIoU 54.61%, F1 70.21%, OA 69.98% |
| Baseline and batch sweep | Batch 1, 2, 4 and 8, 0 workers, mosaic disabled | Short probes passed |
| Multiprocessing probe | Batch 1, 4 workers, mosaic disabled | VS Code window OOM |
| Forced mosaic probe | Batch 1, 0 workers, mosaic 1.0 | Four optimizer steps passed |
| Combined full-config probe | Train/val batch 8, 0 workers, no pinning, mosaic 0.25 | 20 optimizer steps and limited validation passed |

The earlier demo and pilot were different small-stage experiments, not runs of the new shared 1/3/45-epoch workflow. Their scores are not full benchmark scores. The new staged defaults reproduce the successful combined Windows profile, and the configuration has been checked with regression tests and simulated model integration. A full 45-epoch benchmark, new-stage real-model run and general CUDA/Linux capacity have not been established by these earlier tests alone. Run the demo and pilot on your own machine to validate the selected profile.

The reference demo's test run counted exactly 504,000,000 valid full-reference pixels and 467,862,855 eroded-reference pixels. This confirms exclusion of the artificial padding for that run. It is not a claim about final model accuracy.

### Record each experiment

Keep these details with your results: the exact source revision (`git -C geoseg rev-parse HEAD`), Python/PyTorch/Lightning and package versions, the two manifests, any replacement source masks, the selected color tolerance, printed runtime settings, the stage and checkpoint path, validation results, final `metrics.json` and overlay/statistics outputs. Record TTA and all training protocol changes. Fixed tile IDs and subset selection do not guarantee bitwise reproducibility across hardware and libraries.

For example, save a package inventory of a working environment outside the Git repository:

```bash
python -m pip freeze
conda env export --no-builds
```

Review these outputs and save an environment specification if distributing a tested environment. Remove machine-specific prefixes, local package paths and credentials before publishing it. The installation instructions in section 3 are sufficient to attempt setup, but an exported, validated environment is preferable for exact reproduction.

### Comparing with upstream GeoSeg

The original [GeoSeg README](https://github.com/WangLibo1995/GeoSeg) reports UNetFormer Potsdam results of F1 92.64%, OA 91.19% and mIoU 86.52%. These are upstream reference values, not results from this adaptation. This project uses an explicitly separated validation tile, full and eroded references, ignore-index padding and a documented training-label color workaround. Batch-size overrides, augmentation, random training, model/library versions and checkpoint selection may also differ from the upstream run. Report both full and eroded scores for the selected final checkpoint and explain these methodological differences. Do not claim an exact reproduction until the complete experiment has been run and checked.

## 12. Other datasets, models and custom aerial imagery

The main supported and locally exercised workflow in this adaptation is Potsdam with UNetFormer. The original GeoSeg toolbox also includes models and preprocessing tools for other remote-sensing tasks. The examples below retain the upstream command conventions with the lowercase checkout path used throughout this README. They are optional; they are not required to complete the Potsdam setup.

### Datasets and architectures

| Dataset | Official source / project | Notes |
| --- | --- | --- |
| Potsdam | [ISPRS](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx) | Full adapted workflow in sections 4–11. |
| Vaihingen | [ISPRS](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx) | Different aerial-image dataset and preprocessing. |
| UAVid | [UAVid](https://uavid.nl/) | UAV imagery; use the corresponding dataset and inference code. |
| LoveDA | [LoveDA project](https://github.com/Junjue-Wang/LoveDA) | Urban and rural land-cover data; convert masks before training. |
| OpenEarthMap | [OpenEarthMap](https://open-earth-map.org/) | Listed by upstream GeoSeg; a complete adapted setup is not validated here. |

Upstream architectures include UNetFormer, DC-Swin, BANet, MANet, ABCNet, A2FPN and PyramidMamba. The available configurations are organized under `config/<dataset>/`. The shared Potsdam runtime policy applies only to the three UNetFormer configurations described above; do not assume that it applies to every upstream architecture or dataset. Inspect the selected configuration for its dataset paths, class definitions, checkpoint names, loader sizes, device settings and dependencies.

If another architecture requires local pretrained backbone weights, use the links in the [upstream GeoSeg repository](https://github.com/WangLibo1995/GeoSeg#pretrained-weights-of-backbones) and put the weights in `analysis/airs/pretrain_weights/` using the expected filenames. The Potsdam UNetFormer workflow normally obtains its backbone weights through timm instead.

Only for Mamba-based architectures, the upstream project also calls for `causal-conv1d` and `mamba-ssm`. Install these in a separate environment with compatible PyTorch, Python, CUDA and build tools; Windows/CPU support is not assumed. See the [Mamba project](https://github.com/state-spaces/mamba) for its installation requirements. A typical supported Linux CUDA environment can use:

```bash
python -m pip install 'causal-conv1d>=1.4.0'
python -m pip install mamba-ssm
```

### General data organization and preprocessing

For a different labeled dataset, download the source data according to its access conditions, retain the original files, and place the prepared data under `analysis/airs/data/<dataset>/` according to the selected dataset class. Define independent training, validation and test splits before patch extraction. The class palette, patch geometry and label-ignore convention may differ from Potsdam.

The following are optional upstream preprocessing examples, not part of the verified Windows Potsdam benchmark. Run them from `analysis/airs/`. Check the respective script's `--help` and configuration paths before use. Some upstream preprocessing tools still require their original directory names and mask formats.

**Vaihingen:** arrange original images and full masks in `data/vaihingen/train_images/`, `train_masks/`, `test_images/`, `test_masks/` and eroded test masks in `test_masks_eroded/`. Reserve validation tiles from training separately if you require an independent final test result.

```bash
python geoseg/tools/vaihingen_patch_split.py --img-dir data/vaihingen/train_images --mask-dir data/vaihingen/train_masks --output-img-dir data/vaihingen/train/images_1024 --output-mask-dir data/vaihingen/train/masks_1024 --mode train --split-size 1024 --stride 512
python geoseg/tools/vaihingen_patch_split.py --img-dir data/vaihingen/test_images --mask-dir data/vaihingen/test_masks_eroded --output-img-dir data/vaihingen/test/images_1024 --output-mask-dir data/vaihingen/test/masks_1024 --mode val --split-size 1024 --stride 1024 --eroded
python geoseg/tools/vaihingen_patch_split.py --img-dir data/vaihingen/test_images --mask-dir data/vaihingen/test_masks --output-img-dir data/vaihingen/test/images_1024 --output-mask-dir data/vaihingen/test/masks_1024_rgb --mode val --split-size 1024 --stride 1024 --gt
```

**UAVid:** keep the extracted sequences under `data/uavid/uavid_train/`, `uavid_val/` and `uavid_test/` and generate image/mask patches from the training and validation sequences:

```bash
python geoseg/tools/uavid_patch_split.py --input-dir data/uavid/uavid_train --output-img-dir data/uavid/train/images --output-mask-dir data/uavid/train/masks --mode train --split-size-h 1024 --split-size-w 1024 --stride-h 1024 --stride-w 1024
python geoseg/tools/uavid_patch_split.py --input-dir data/uavid/uavid_val --output-img-dir data/uavid/val/images --output-mask-dir data/uavid/val/masks --mode val --split-size-h 1024 --split-size-w 1024 --stride-h 1024 --stride-w 1024
```

Some upstream configurations expect a combined `train_val/` training set. If training on the combined set for an official submission, define a separate validation policy rather than using the same samples for both checkpoint selection and evaluation. The combined source directory and corresponding preprocessing command are:

```bash
python geoseg/tools/uavid_patch_split.py --input-dir data/uavid/uavid_train_val --output-img-dir data/uavid/train_val/images --output-mask-dir data/uavid/train_val/masks --mode train --split-size-h 1024 --split-size-w 1024 --stride-h 1024 --stride-w 1024
```

**LoveDA:** preserve the original `data/LoveDA/Train/Urban/`, `Train/Rural/`, `Val/Urban/` and `Val/Rural/` folders with `images_png/` and `masks_png/`. Produce the converted training and validation labels:

```bash
python geoseg/tools/loveda_mask_convert.py --mask-dir data/LoveDA/Train/Rural/masks_png --output-mask-dir data/LoveDA/Train/Rural/masks_png_convert
python geoseg/tools/loveda_mask_convert.py --mask-dir data/LoveDA/Train/Urban/masks_png --output-mask-dir data/LoveDA/Train/Urban/masks_png_convert
python geoseg/tools/loveda_mask_convert.py --mask-dir data/LoveDA/Val/Rural/masks_png --output-mask-dir data/LoveDA/Val/Rural/masks_png_convert
python geoseg/tools/loveda_mask_convert.py --mask-dir data/LoveDA/Val/Urban/masks_png --output-mask-dir data/LoveDA/Val/Urban/masks_png_convert
```

### General training and testing

The shared training entry point selects its model and dataset through `-c`. For example, after preparing the relevant dataset and checking the local config:

```bash
python geoseg/train_supervision.py -c geoseg/config/uavid/unetformer.py
```

For upstream test tools, `-c` identifies the configuration, `-o` the output directory, `--rgb` requests color masks when supported, and `-t` selects test-time augmentation. Example upstream commands for trained models:

```bash
python geoseg/vaihingen_test.py -c geoseg/config/vaihingen/dcswin.py -o fig_results/vaihingen/dcswin --rgb -t d4
python geoseg/loveda_test.py -c geoseg/config/loveda/dcswin.py -o fig_results/loveda/dcswin_test -t d4
python geoseg/inference_uavid.py -i data/uavid/uavid_test -c geoseg/config/uavid/unetformer.py -o fig_results/uavid/unetformer_r18 -t lr -ph 1152 -pw 1024 -b 2 -d uavid
```

For Potsdam, prefer the staged workflow and `potsdam_benchmark_test.py` in sections 6–8 rather than the legacy `potsdam_test.py`. Other Potsdam model configurations may require explicit validation/test path changes and a distinct checkpoint name before they can be used with the independent benchmark. Older test and inference scripts may assume CUDA; CPU portability is not verified for them. The Potsdam dual-reference evaluator is not a general evaluator for every dataset.

### Applying a trained model to large aerial images or Kiel

GeoSeg includes `inference_huge_image.py` for patch-based inference on large images. The upstream example below assumes a trained Vaihingen DC-Swin model:

```bash
python geoseg/inference_huge_image.py -i data/vaihingen/test_images -c geoseg/config/vaihingen/dcswin.py -o fig_results/vaihingen/dcswin_huge -t lr -ph 512 -pw 512 -b 2 -d pv
```

This is a starting point for investigating transfer to new aerial imagery, not a verified end-to-end Kiel inference pipeline. Do not feed unlabeled Kiel images into `prepare_potsdam.py` or `potsdam_benchmark_test.py`; those tools require the fixed labeled benchmark. For city-scale inference, select the trained model and exact checkpoint, check its RGB input format and normalization, verify the inference script's device support, and choose a suitable patch size, overlap and stitching policy. Preserve the source coordinate reference system and affine transform, use the actual ground resolution, exclude invalid/padded areas, and validate predictions against independent local reference data. Potsdam's 5 cm resolution and class definitions must not be assumed for another dataset.

## 13. References and license

This adaptation builds on the original work of the GeoSeg authors. Cite the upstream project and the model/dataset publications relevant to your experiment.

- [Original GeoSeg repository](https://github.com/WangLibo1995/GeoSeg) — model implementations, other dataset workflows and upstream reference results.
- [UNetFormer: A UNet-like transformer for efficient semantic segmentation of remote sensing urban scene imagery](https://arxiv.org/abs/2109.08937) — model publication; see the [accepted manuscript](https://www.research.lancs.ac.uk/portal/services/downloadRegister/359582221/UNetFormer_accepted.pdf) for the split described in section 4.
- [ISPRS Potsdam benchmark](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) — imagery, annotation and benchmark background.
- [ISPRS semantic labeling evaluation](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx) — reference evaluation convention.
- [TorchGeo issue #1727](https://github.com/torchgeo/torchgeo/issues/1727) — reported Potsdam `4_12` label issue.
- [PyTorch](https://pytorch.org/), [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/), [timm](https://github.com/huggingface/pytorch-image-models), [Albumentations](https://albumentations.ai/), [ttach](https://github.com/qubvel/ttach) and the other open-source projects acknowledged by upstream GeoSeg.

The original GeoSeg project is licensed under GPL-3.0. See the repository's [LICENSE](LICENSE) for the applicable code license. The ISPRS imagery, third-party datasets and pretrained weights are subject to their own conditions; a public code repository does not automatically grant redistribution rights for those assets.
