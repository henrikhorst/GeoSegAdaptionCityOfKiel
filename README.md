# GeoSeg Adaptation for the City of Kiel

Based on [GeoSeg](https://github.com/WangLibo1995/GeoSeg) (version 2.0). This repository adapts semantic segmentation of aerial imagery to the needs of municipalities, with a focus on an accessible workflow for ISPRS Potsdam, land-cover classification and area statistics.

GeoSeg uses PyTorch, PyTorch Lightning and timm. It provides shared training and evaluation scripts, CNN and transformer architectures, multi-scale processing and inference on large remote-sensing images.

## Quick start: ISPRS Potsdam

### 1. Project layout and working directory

The following instructions assume that the repository is checked out as `geoseg` (lowercase) inside `analysis/airs/`. The original dataset is stored outside the repository in `analysis/datasets/Potsdam/`.

```text
analysis/
├── airs/                         # Working directory for all commands below
│   ├── geoseg/                   # This Git repository
│   │   ├── README.md
│   │   ├── requirements.txt
│   │   ├── prepare_potsdam.py
│   │   ├── train_supervision.py
│   │   ├── potsdam_test.py       # Legacy single-reference evaluation
│   │   ├── potsdam_benchmark_test.py
│   │   ├── create_potsdam_overlays.py
│   │   ├── config/
│   │   ├── geoseg/               # Python package
│   │   └── tools/                # Includes potsdam_benchmark_patches.py
│   ├── data/                     # Prepared datasets (generated)
│   ├── pretrain_weights/          # Optional backbone weights
│   ├── model_weights/             # Training checkpoints (generated)
│   ├── lightning_logs/            # Training logs (generated)
│   └── fig_results/              # Predictions and visualizations (generated)
└── datasets/
    └── Potsdam/                  # Original extracted Potsdam dataset
        ├── RGB/                  # Example subfolder name
        │   └── top_potsdam_2_10_RGB.tif
        ├── Labels/               # Full references
        │   └── top_potsdam_2_10_label.tif
        └── Labels_noBoundary/     # Eroded references
            └── top_potsdam_2_13_label_noBoundary.tif
```

If the repository has not yet been cloned, run the following from the `analysis/` directory:

```bash
mkdir -p airs
cd airs
git clone https://github.com/henrikhorst/GeoSegAdaptionCityOfKiel.git geoseg
```

If the repository already exists, simply change into `analysis/airs/`. For example, from `analysis/`:

```bash
cd airs
```

**Keep `analysis/airs/` as your working directory for all following commands.** Paths in the scripts and model configurations are resolved relative to the current working directory, not the directory of the Python script. On Linux, `geoseg` and `GeoSeg` are different names.

From `analysis/airs/`, the source dataset is `../datasets/Potsdam`, the repository is `geoseg`, and prepared data belongs in `data/potsdam`. Do not change into the repository directory before training unless you also adjust all relevant data and output paths.

### 2. Install the environment

The initial dataset preparation script only uses the Python standard library. The subsequent patch generation, training, evaluation and visualization require the project dependencies.

If your existing environment runs GeoSeg with Python 3.8.20, keep it; do not upgrade Python, PyTorch or CUDA just for the benchmark update. The new Python scripts use Python 3.8-compatible syntax and standard-library APIs. Actual compatibility with installed third-party packages must be checked locally. Python 3.8 is end-of-life; for a new environment, prefer a supported Python version compatible with the GeoSeg dependencies. For example, create a separate Conda environment from `analysis/airs/`:

```bash
conda create -n airs python=3.10
conda activate airs
```

Install PyTorch and torchvision for your system. For example, the original project uses CUDA 11.8 wheels:

```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r geoseg/requirements.txt
```

Select a PyTorch build compatible with your GPU driver and operating system using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). The example above is not a tested dependency lockfile. Some dependencies in `requirements.txt` are unpinned. In particular, the patch scripts use Albumentations 1.x-style APIs; check compatibility before using Albumentations 2.x. If necessary, install a compatible 1.x release:

```bash
python -m pip install 'albumentations<2'
```

For Mamba-based models only, install the additional packages in a compatible CUDA/PyTorch environment:

```bash
python -m pip install 'causal-conv1d>=1.4.0'
python -m pip install mamba-ssm
```

These extra packages are not required for the Potsdam preparation script or UNetFormer.

### 3. Download and prepare the original Potsdam tiles

Download the extracted Potsdam RGB orthophotos, full ground-truth labels and official `noBoundary` reference labels from the [ISPRS benchmark download page](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/default.aspx). All 37 tiles used by this experiment must have RGB and full labels; the 14 test tiles must also have the official eroded labels. The excluded tile `7_10` is not required. Do not mix multiple copies of the same tile in the input directories.

Example filenames (nested folders are supported):

```text
../datasets/Potsdam/RGB/top_potsdam_2_10_RGB.tif
../datasets/Potsdam/Labels/top_potsdam_2_10_label.tif
../datasets/Potsdam/Labels/top_potsdam_2_13_label.tif
../datasets/Potsdam/Labels_noBoundary/top_potsdam_2_13_label_noBoundary.tif
```

Both `.tif` and `.tiff` input suffixes are recognized. The preparation script copies the files without changing pixel values. It **never substitutes eroded labels for full labels** and does not compute erosion itself. See the [ISPRS evaluation protocol](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx) for the distinction: the eroded reference excludes uncertain object-boundary pixels using the official three-pixel-radius erosion.

#### Fixed experimental split

This workflow follows section 4.1.1 of the [accepted UNetFormer manuscript](https://www.research.lancs.ac.uk/portal/services/downloadRegister/359582221/UNetFormer_accepted.pdf), rather than randomly splitting all 38 tiles.

| Split | Tiles | Label variant | Purpose |
| --- | ---: | --- | --- |
| Training | 22 | Full | Fit the model |
| Validation | 1 (`2_10`) | Full | Select the best checkpoint using `val_F1` |
| Test | 14 | Full and eroded | Final independent evaluation |
| Excluded | 1 (`7_10`) | — | Known annotation errors in the original protocol |

The test tile IDs are `2_13`, `2_14`, `3_13`, `3_14`, `4_13`, `4_14`, `4_15`, `5_13`, `5_14`, `5_15`, `6_13`, `6_14`, `6_15`, `7_13`. All remaining official training tiles except `2_10` and `7_10` form the training set. Splitting occurs before cropping or augmentation. The test tiles must not be used for training, checkpoint selection or hyperparameter tuning.

#### Prepare the dataset

All commands below are run from `analysis/airs/`. If `data/potsdam/` already contains an earlier experiment, archive the entire directory first (including patches), for example:

```bash
# Only if data/potsdam already exists:
mv data/potsdam "data/potsdam_legacy_$(date +%Y%m%d_%H%M%S)"
```

Preview the preparation without copying anything:

```bash
python geoseg/prepare_potsdam.py \
    --source ../datasets/Potsdam \
    --output data/potsdam \
    --dry-run
```

Then prepare the data:

```bash
python geoseg/prepare_potsdam.py \
    --source ../datasets/Potsdam \
    --output data/potsdam
```

Alternatively, specify two directories with `--images-dir` and `--labels-dir`. The labels directory must contain **both** variants, possibly in subdirectories. Use either `--source` or both separate directory arguments.

From `analysis/airs/geoseg/`, the equivalent preparation command is:

```bash
python prepare_potsdam.py \
    --source ../../datasets/Potsdam \
    --output ../data/potsdam
```

Return to `analysis/airs/` (`cd ..`) before running the remaining commands.

The script fails before copying if a required tile or label variant is missing, if a recognized tile ID is unknown, or if duplicate files are discovered. It refuses to overwrite an existing output directory to avoid mixing old and new splits. The old random-split options (`--seed`, `--val-fraction`, `--max-tiles`, `--expected-tiles`, `--allow-unmatched`, `--overwrite`) are deliberately not part of this strict benchmark command. The source data is not changed. The `split_manifest.json` file lists original paths and tile assignments.

### 4. Generate aligned training, validation and test patches

Use the benchmark-specific patch tool with color-tolerance support (NumPy and Pillow are required). All commands are run from `analysis/airs/`. The version of `tools/potsdam_benchmark_patches.py` used here must support `--color-tolerance` and `--check-labels` (check with `--help` if necessary).

#### Known Potsdam annotation color deviations

Some versions of the official Potsdam annotations contain RGB values that do not exactly match the ISPRS class palette. In particular, [TorchGeo issue #1727](https://github.com/torchgeo/torchgeo/issues/1727) reports that `top_potsdam_4_12_label.tif` from `5_Labels_all.zip` is an overlay rather than a pure segmentation mask, and that the alternative `5_Labels_for_participants.zip` contains a proper label mask for this tile.

For simplicity, this project's current workflow **keeps the existing source TIFFs and the fixed benchmark split unchanged**. No additional downloads or replacement tiles are required for the locally verified input dataset. Instead, the patch tool maps near-palette annotation colors to class indices during patch generation using an explicit tolerance of 64 per RGB channel.

For example, RGB `(2, 2, 214)` is mapped to the building class (blue, `(0, 0, 255)`), and `(2, 215, 214)` is mapped to low vegetation (cyan, `(0, 255, 255)`). Exact palette colors are preserved. Each channel must be within 64 intensity levels of the corresponding official color component; colors outside the tolerance and colors near the unused magenta palette entry still cause an error. The default without `--color-tolerance` is strict matching (tolerance `0`). This is a label-decoding step, not an image enhancement or a modification of the original TIFFs.

The local read-only label check reported the following deviations:

| Full training label | Pixels requiring color correction | Share of tile | Maximum per-channel deviation |
| --- | ---: | ---: | ---: |
| `top_potsdam_4_12_label.tif` | 36,000,000 / 36,000,000 | 100% | 42 |
| `top_potsdam_6_7_label.tif` | 246,304 / 36,000,000 | 0.6842% | 3 |
| All other 49 masks | 0 | 0% | 0 |
| **Total (51 masks)** | **36,246,304 / 1,836,000,000** | **1.9742% of all checked pixels** | **42** |

Only two training masks required tolerant decoding in the checked dataset; neither had corrected pixels mapped to the ignore class. The validation mask and all 28 test masks (14 full and 14 eroded) already matched the official palette exactly. These counts describe the local source files, not necessarily every Potsdam download.

**Scientific limitation:** A successful color check establishes that pixels can be assigned to palette classes, not that the annotations are semantically correct. In particular, the tolerant conversion of the reported overlay for `4_12` is a pragmatic workaround, not a verified reconstruction of the original ground truth. The workaround may affect model training and therefore both final evaluation scores. It does not alter the validation or test ground truth in the observed dataset. Report the tolerance and the affected tiles when comparing results with upstream GeoSeg or UNetFormer. Replacing the suspect training masks with verified official references and regenerating the patches is an optional alternative for a stricter reproduction, not a requirement for this workflow.

#### 4a. Check all labels before generating patches

```bash
python geoseg/tools/potsdam_benchmark_patches.py --data-root data/potsdam --color-tolerance 64 --check-labels
```

The preflight checks all 51 required masks (22 training, 1 validation, 14 full test and 14 eroded test), verifies image/mask dimensions and agreement between the two test references outside ignored pixels, and reports the number of pixels requiring correction. It does not write patches or modify files. The expected summary for the checked local dataset is:

```text
Label check passed: 51 masks, 36,246,304 / 1,836,000,000 pixels need color correction. No files written.
```

If you use different source files, review any additional corrected pixels before proceeding, especially in the validation or test masks. Investigate errors rather than simply increasing the tolerance. For verified source masks with exact palette colors, strict matching with `--color-tolerance 0` is also supported.

#### 4b. Generate patches using the same tolerance

After the label check succeeds, run:

```bash
python geoseg/tools/potsdam_benchmark_patches.py --data-root data/potsdam --color-tolerance 64
```

Use the same tolerance for both commands. There is no need to run `prepare_potsdam.py` again or replace any source TIFFs. If the patches have already been generated successfully with tolerance 64 and the expected split, continue to training in step 5 instead of rerunning patch generation.

This produces the same file naming and class-index conventions as GeoSeg. The patch size and stride are both 1024 pixels. For training, the tool retains the upstream original, horizontal-flip and vertical-flip whole-tile variants. Validation and test patches are not augmented. Full and eroded test masks are cropped on exactly the same grid as their shared RGB image patches. The tool validates dimensions, recognized annotation colors, and agreement between the two test references wherever the eroded reference is not ignored.

The new patch tool intentionally differs from the original in its handling of padding: it converts source annotations to class indices first, then pads labels with ignore index `6` rather than treating artificial borders as a regular class. It rejects annotation colors that cannot be matched to the palette within the explicitly selected tolerance rather than silently assigning them to class `0`. Black annotation pixels (official ignored boundaries or no-data) also map to index `6`. No erosion is performed by the patch tool, and no `--eroded` flag is necessary because both variants are processed together. The original `tools/potsdam_patch_split.py` remains available for legacy workflows; do not mix its outputs into the new benchmark directories.

Expected layout:

```text
data/potsdam/
├── train_images/          # 22 original-size RGB TIFFs
├── train_masks/           # 22 full labels
├── val_images/            # 1 RGB TIFF (2_10)
├── val_masks/             # 1 full label
├── test_images/           # 14 RGB TIFFs
├── test_masks/            # 14 full labels
├── test_masks_eroded/     # 14 original *_label_noBoundary.tif files
├── split_manifest.json
├── patch_manifest.json
├── train/
│   ├── images_1024/       # 2376 image patches with whole-tile flips
│   └── masks_1024/        # Class-index PNG masks
├── val/
│   ├── images_1024/       # 36 unaugmented patches
│   └── masks_1024/        # Full class-index masks
└── test/
    ├── images_1024/       # 504 unaugmented patches, shared by both references
    ├── masks_1024/        # Full class-index masks
    ├── masks_1024_eroded/ # Eroded class-index masks
    └── masks_1024_rgb/    # Full color ground truth for visualization
```

Patch counts assume standard 6000 × 6000 Potsdam tiles (2,916 image patches in total). `patch_manifest.json` records actual dimensions and patch counts, the selected tolerance under `color_policy`, and per-tile `label_color_stats` (corrected-pixel counts and fractions, maximum channel deviation, and corrected counts by class). Keep `split_manifest.json` and `patch_manifest.json` with the experiment results for reproducibility. The tool refuses to mix patches with an existing run. To regenerate, archive `train/`, `val/`, `test/` and `patch_manifest.json` together, leaving the prepared raw tiles and `split_manifest.json` intact. Allow sufficient free disk space for copied TIFFs and generated patches.

### 5. Train UNetFormer on Potsdam

The updated [config/potsdam/unetformer.py](config/potsdam/unetformer.py) must explicitly use `data/potsdam/train/`, `data/potsdam/val/` and `data/potsdam/test/` for the three separate datasets. `test_dataset` uses `test/masks_1024` (full labels); the evaluation script reads the eroded reference separately. The training and validation loaders remain unchanged except for the dataset paths. The original random-split checkpoint must not be reused, because it may have seen official test tiles during training.

From `analysis/airs/`:

```bash
python geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer.py
```

Start a fresh run (`pretrained_ckpt_path = None`, `resume_ckpt_path = None`; ordinary backbone pretraining is still supported). Adjust the batch size or device settings if needed. The supplied config migration adds `-benchmark` to the experiment/checkpoint name so older runs are not overwritten or selected by accident. For the standard UNetFormer configuration, the expected checkpoint is:

```text
model_weights/potsdam/unetformer-r18-768crop-ms-e45-benchmark/unetformer-r18-768crop-ms-e45-benchmark.ckpt
```

Lightning may add version suffixes. Use the actual best validation checkpoint, not a checkpoint chosen by inspecting test scores. If your local configuration has a different experiment name, use that name. UNetFormer uses a pretrained timm backbone by default; ensure the weights are available or configure the model accordingly for offline execution.

Only the UNetFormer Potsdam config is migrated by this update. Adapt the data roots and checkpoint names of other Potsdam model configs before using them in this benchmark.

### 6. Evaluate both mask variants on the same test predictions

Run the new evaluator from `analysis/airs/`:

```bash
python geoseg/potsdam_benchmark_test.py \
    -c geoseg/config/potsdam/unetformer.py \
    -o fig_results/potsdam/unetformer_benchmark \
    --rgb -t lr
```

The evaluator loads the checkpoint once and runs inference once over each test patch (with the selected TTA). It accumulates two independent confusion matrices from **the same predictions**, using the full and eroded reference respectively. There is only one prediction directory. If the checkpoint filename differs from the config, specify `--checkpoint path/to/best.ckpt`. Use `--device cpu` for CPU inference, `--device cuda:0` for an explicit GPU, or omit it for automatic selection. `--batch-size` and `--workers` can be adjusted. Omit `-t lr` to disable TTA or use `-t d4` to reproduce the upstream multiscale TTA option.

The output includes PNG predictions and `metrics.json`, with both `full` and `eroded` results: F1, mIoU, overall accuracy, per-class scores, valid-pixel counts and confusion matrices. Values in the JSON file are fractions between 0 and 1. Multiply by 100 for percentages.

- The **eroded** results use the reference with uncertain boundaries removed, as in the original GeoSeg README.
- The **full** results include the annotated boundaries and are especially relevant for evaluating area estimates and detailed shapes in the Kiel application.
- Ignore index `6` is excluded from all metrics, including padded pixels. Macro F1/mIoU use the five foreground classes (excluding `Clutter`); overall accuracy includes all six regular classes. This follows the aggregation convention of the upstream GeoSeg test script.

The evaluator validates the benchmark manifest, split paths and patch names and fails on stale or mismatched test masks. It refuses to overwrite an existing result directory. The old `potsdam_test.py` remains available for legacy use; with the updated config it would evaluate only the full reference. Use `potsdam_benchmark_test.py` for the two-reference benchmark.

This protocol is closer to the published UNetFormer setup, but exact numerical reproduction is not guaranteed: padding treatment, the explicit color-tolerance workaround for training masks `4_12` and `6_7` (see step 4), random training, validation-mask choice, dependencies and checkpoint selection may differ from the original run. The two test scores are not automatically transferable to real Kiel imagery.

### 7. Create overlays and area statistics (optional)

After evaluating, use the existing overlay script to combine the color-coded prediction masks with their corresponding aerial image patches:

```bash
python geoseg/create_potsdam_overlays.py \
    --masks fig_results/potsdam/unetformer_benchmark \
    --images data/potsdam/test/images_1024 \
    --original-images data/potsdam/test_images \
    --output fig_results/potsdam/unetformer_benchmark/overlays \
    --pixel-size 0.05 --stride 1024
```

The output includes annotated PNG overlays and `flaechenstatistik.csv`, with percentages and estimated areas per class and patch. The Potsdam ground sampling distance is 0.05 m/pixel. The existing overlay script accounts for padding at the bottom and right edges of the original tiles when calculating the statistics. For other aerial imagery, supply the correct pixel size and adjust the patch geometry as necessary. These statistics use predictions, not eroded ground-truth masks, and are not independently verified survey measurements.

### 8. Run the lightweight regression tests (optional)

From `analysis/airs/`, with NumPy and Pillow installed:

```bash
python -m unittest discover -s geoseg/tests -p test_potsdam_benchmark.py
```

The tests generate miniature synthetic RGB and label TIFFs for the complete tile list, and check disjoint splits, missing/duplicate files, correct padding, aligned full/eroded patches, stale-output protection and metric calculations. An optional CPU smoke test also uses a simulated PyTorch model to check that one set of predictions is evaluated against both references (skipped if PyTorch or tqdm is unavailable). These tests do not train a neural network or require a GPU. A real-data training and evaluation run is still necessary to validate the complete environment.

## Other supported datasets and models

The original GeoSeg workflows remain available for other datasets. Unless explicitly stated otherwise, commands in the remainder of this README also assume the working directory is `analysis/airs/` and the repository folder is called `geoseg`.

### Datasets

- [ISPRS Vaihingen and Potsdam](https://www.isprs.org/education/benchmarks/UrbanSemLab/default.aspx)
- [UAVid](https://uavid.nl/)
- [LoveDA](https://codalab.lisn.upsaclay.fr/competitions/421)
- [OpenEarthMap](https://open-earth-map.org/)

Obtain the datasets from their official sources and follow their respective terms of use. For datasets other than Potsdam, prepare the required splits separately.

### Networks

| Architecture family | Models |
| --- | --- |
| Mamba | [PyramidMamba](https://arxiv.org/abs/2406.10828) |
| Transformer | [UNetFormer](https://www.sciencedirect.com/science/article/pii/S0924271622001654), [DC-Swin](https://ieeexplore.ieee.org/abstract/document/9681903), [BANet](https://www.mdpi.com/2072-4292/13/16/3065) |
| CNN | [MANet](https://ieeexplore.ieee.org/abstract/document/9487010), [ABCNet](https://www.sciencedirect.com/science/article/pii/S0924271621002379), [A2FPN](https://www.tandfonline.com/doi/full/10.1080/01431161.2022.2030071) |

GeoSeg v2 introduced PyTorch 2 and Lightning 2 support, including multi-GPU training. See [config/loveda/dcswin.py](config/loveda/dcswin.py) for an example of a model configuration.

### Backbone weights

Pretrained weights linked by the upstream project:

- [Google Drive](https://drive.google.com/drive/folders/1ELpFKONJZbXmwB5WCXG7w42eHtrXzyPn?usp=sharing)
- [Baidu Disk](https://pan.baidu.com/s/1foJkxeUZwVi5SnKNpn6hfg) (access code: `1234`)

Some models expect local pretrained files under `pretrain_weights/`; others retrieve weights through timm. Inspect the selected model and configuration before starting a run.

### Folder layout for other datasets

```text
data/
├── LoveDA/
│   ├── Train/
│   │   ├── Urban/
│   │   │   ├── images_png/
│   │   │   ├── masks_png/
│   │   │   ├── masks_png_convert/
│   │   │   └── masks_png_convert_rgb/
│   │   └── Rural/              # Same structure as Urban
│   ├── Val/                    # Same structure as Train
│   ├── Test/
│   └── train_val/              # Combined Train and Val
├── uavid/
│   ├── uavid_train/
│   ├── uavid_val/
│   ├── uavid_test/
│   ├── uavid_train_val/        # Combined raw train and val
│   ├── train/                  # Processed
│   ├── val/                    # Processed
│   └── train_val/              # Processed combined split
└── vaihingen/
    ├── train_images/
    ├── train_masks/
    ├── test_images/
    ├── test_masks/
    ├── test_masks_eroded/
    ├── train/
    └── test/
```

### Vaihingen preprocessing

Training:

```bash
python geoseg/tools/vaihingen_patch_split.py \
    --img-dir data/vaihingen/train_images \
    --mask-dir data/vaihingen/train_masks \
    --output-img-dir data/vaihingen/train/images_1024 \
    --output-mask-dir data/vaihingen/train/masks_1024 \
    --mode train --split-size 1024 --stride 512
```

Evaluation (for manually prepared eroded labels):

```bash
python geoseg/tools/vaihingen_patch_split.py \
    --img-dir data/vaihingen/test_images \
    --mask-dir data/vaihingen/test_masks_eroded \
    --output-img-dir data/vaihingen/test/images_1024 \
    --output-mask-dir data/vaihingen/test/masks_1024 \
    --mode val --split-size 1024 --stride 1024 --eroded
```

Optional color ground truth:

```bash
python geoseg/tools/vaihingen_patch_split.py \
    --img-dir data/vaihingen/test_images \
    --mask-dir data/vaihingen/test_masks \
    --output-img-dir data/vaihingen/test/images_1024 \
    --output-mask-dir data/vaihingen/test/masks_1024_rgb \
    --mode val --split-size 1024 --stride 1024 --gt
```

When defining a local validation split, reserve whole original images before patch extraction.

### UAVid preprocessing

Combined training and validation split:

```bash
python geoseg/tools/uavid_patch_split.py \
    --input-dir data/uavid/uavid_train_val \
    --output-img-dir data/uavid/train_val/images \
    --output-mask-dir data/uavid/train_val/masks \
    --mode train --split-size-h 1024 --split-size-w 1024 \
    --stride-h 1024 --stride-w 1024
```

Training split:

```bash
python geoseg/tools/uavid_patch_split.py \
    --input-dir data/uavid/uavid_train \
    --output-img-dir data/uavid/train/images \
    --output-mask-dir data/uavid/train/masks \
    --mode train --split-size-h 1024 --split-size-w 1024 \
    --stride-h 1024 --stride-w 1024
```

Validation split:

```bash
python geoseg/tools/uavid_patch_split.py \
    --input-dir data/uavid/uavid_val \
    --output-img-dir data/uavid/val/images \
    --output-mask-dir data/uavid/val/masks \
    --mode val --split-size-h 1024 --split-size-w 1024 \
    --stride-h 1024 --stride-w 1024
```

### LoveDA preprocessing

```bash
python geoseg/tools/loveda_mask_convert.py --mask-dir data/LoveDA/Train/Rural/masks_png --output-mask-dir data/LoveDA/Train/Rural/masks_png_convert
python geoseg/tools/loveda_mask_convert.py --mask-dir data/LoveDA/Train/Urban/masks_png --output-mask-dir data/LoveDA/Train/Urban/masks_png_convert
python geoseg/tools/loveda_mask_convert.py --mask-dir data/LoveDA/Val/Rural/masks_png --output-mask-dir data/LoveDA/Val/Rural/masks_png_convert
python geoseg/tools/loveda_mask_convert.py --mask-dir data/LoveDA/Val/Urban/masks_png --output-mask-dir data/LoveDA/Val/Urban/masks_png_convert
```

## General training and evaluation

Use `-c` to select the model and dataset configuration. For example, train UNetFormer on UAVid:

```bash
python geoseg/train_supervision.py -c geoseg/config/uavid/unetformer.py
```

For evaluation, `-o` selects the output directory, `--rgb` requests color masks where supported, and `-t` selects test-time augmentation (`lr` or `d4`; omit the flag for no TTA). Use the configuration and checkpoint corresponding to the model you trained.

Vaihingen:

```bash
python geoseg/vaihingen_test.py -c geoseg/config/vaihingen/dcswin.py -o fig_results/vaihingen/dcswin --rgb -t d4
```

Potsdam with DC-Swin (legacy single-reference evaluation; for the fixed benchmark, first adapt its config to separate train/val/test as above, and use `potsdam_benchmark_test.py`):

```bash
python geoseg/potsdam_test.py -c geoseg/config/potsdam/dcswin.py -o fig_results/potsdam/dcswin --rgb -t lr
```

LoveDA ([benchmark](https://codalab.lisn.upsaclay.fr/competitions/421)):

```bash
python geoseg/loveda_test.py -c geoseg/config/loveda/dcswin.py -o fig_results/loveda/dcswin_test -t d4
```

UAVid ([benchmark](https://codalab.lisn.upsaclay.fr/competitions/7302)):

```bash
python geoseg/inference_uavid.py \
    -i data/uavid/uavid_test \
    -c geoseg/config/uavid/unetformer.py \
    -o fig_results/uavid/unetformer_r18 \
    -t lr -ph 1152 -pw 1024 -b 2 -d uavid
```

## Inference on large remote-sensing images

For example, use the large-image inference script with a trained Vaihingen model:

```bash
python geoseg/inference_huge_image.py \
    -i data/vaihingen/test_images \
    -c geoseg/config/vaihingen/dcswin.py \
    -o fig_results/vaihingen/dcswin_huge \
    -t lr -ph 512 -pw 512 -b 2 -d pv
```

<img src="vai.png" width="30%" alt="Vaihingen segmentation example"/> <img src="pot.png" width="35.5%" alt="Potsdam segmentation example"/>

## Upstream reference results

These numbers are inherited from the original GeoSeg README (in percent). They are reference results, **not measurements from the new local benchmark run**. Different splits, label variants, training-label color decoding, padding and stochastic training can lead to different scores.

| Model | Dataset | F1 | OA | mIoU |
| --- | --- | ---: | ---: | ---: |
| UNetFormer | UAVid | - | - | 67.63 |
| UNetFormer | Vaihingen | 90.30 | 91.10 | 82.54 |
| UNetFormer | Potsdam | 92.64 | 91.19 | 86.52 |
| UNetFormer | LoveDA | - | - | 52.97 |
| FT-UNetFormer | Vaihingen | 91.17 | 91.74 | 83.98 |
| FT-UNetFormer | Potsdam | 93.22 | 91.87 | 87.50 |

## Citation and acknowledgements

Please cite the upstream [GeoSeg project](https://github.com/WangLibo1995/GeoSeg) and the original publications for the models used in your work:

- [UNetFormer](https://www.sciencedirect.com/science/article/pii/S0924271622001654)
- [DC-Swin](https://ieeexplore.ieee.org/abstract/document/9681903)
- [BANet](https://www.mdpi.com/2072-4292/13/16/3065)
- [ABCNet](https://www.sciencedirect.com/science/article/pii/S0924271621002379)
- [MANet](https://ieeexplore.ieee.org/abstract/document/9487010)
- [A2FPN](https://www.tandfonline.com/doi/full/10.1080/01431161.2022.2030071)
- [PyramidMamba](https://arxiv.org/abs/2406.10828)

Credit to the original GeoSeg author ([Libo Wang](https://WangLibo1995.github.io)) and supporting open-source projects: [PyTorch Lightning](https://www.pytorchlightning.ai/), [timm](https://github.com/rwightman/pytorch-image-models), [pytorch-toolbelt](https://github.com/BloodAxe/pytorch-toolbelt), [ttach](https://github.com/qubvel/ttach), [Catalyst](https://github.com/catalyst-team/catalyst) and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation).

## License

See [LICENSE](LICENSE) (GPL-3.0). The datasets and any third-party weights are subject to their own terms.
