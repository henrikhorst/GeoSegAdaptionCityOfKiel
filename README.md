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
│   │   ├── potsdam_test.py
│   │   ├── create_potsdam_overlays.py
│   │   ├── config/
│   │   ├── geoseg/               # Python package
│   │   └── tools/
│   ├── data/                     # Prepared datasets (generated)
│   ├── pretrain_weights/          # Optional backbone weights
│   ├── model_weights/             # Training checkpoints (generated)
│   ├── lightning_logs/            # Training logs (generated)
│   └── fig_results/              # Predictions and visualizations (generated)
└── datasets/
    └── Potsdam/                  # Original extracted Potsdam dataset
        ├── RGB/                  # Example subfolder name
        │   └── top_potsdam_2_10_RGB.tif
        └── Labels/               # Example subfolder name
            └── top_potsdam_2_10_label.tif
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

For example, create a Conda environment from `analysis/airs/`:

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

Download the RGB orthophotos and their corresponding semantic ground-truth labels from the [official ISPRS benchmark website](https://www.isprs.org/education/benchmarks/UrbanSemLab/default.aspx). Extract the archives into `analysis/datasets/Potsdam/` before running the script. ZIP files are not processed directly.

Files must follow the ISPRS tile naming convention, for example:

```text
top_potsdam_2_10_RGB.tif
top_potsdam_2_10_label.tif
```

Labels named `top_potsdam_2_10_label_noBoundary.tif` are also accepted, as are `.tiff` extensions. If both label variants exist for a tile, the regular label is preferred. The script does not erode labels or otherwise change their pixel values.

The RGB files and labels may be located in separate or nested subdirectories; the script searches recursively and pairs files by tile ID. The example subfolder names `RGB` and `Labels` above are not required.

#### Option A: Use a common dataset directory (recommended for the layout above)

From `analysis/airs/`, run:

```bash
python geoseg/prepare_potsdam.py \
    --source ../datasets/Potsdam \
    --output data/potsdam \
    --expected-tiles 38
```

Use `--expected-tiles 38` only if you have all 38 matching RGB/label pairs. If you have a different complete labeled subset, omit the option or set it to the correct number (e.g. `--expected-tiles 24`). At least two pairs are required.

#### Option B: Provide separate input directories

If the RGB images and labels are stored in known separate folders, you can instead run:

```bash
python geoseg/prepare_potsdam.py \
    --images-dir ../datasets/Potsdam/RGB \
    --labels-dir ../datasets/Potsdam/Labels \
    --output data/potsdam \
    --expected-tiles 38
```

Replace `RGB` and `Labels` with the actual folder names. Use either `--source` or both separate directory options, not a combination of the two.

#### Optional: Run the preparation script from inside the repository

If your terminal is already in `analysis/airs/geoseg/`, the equivalent preparation command is:

```bash
python prepare_potsdam.py \
    --source ../../datasets/Potsdam \
    --output ../data/potsdam \
    --expected-tiles 38
```

Then return to `analysis/airs/` using `cd ..` before proceeding. Both preparation commands write to exactly the same output directory, `analysis/airs/data/potsdam/`.

#### What the preparation script does

- Matches RGB orthophotos and corresponding label TIFFs by their tile IDs.
- Splits the original tiles before any patch extraction or augmentation. This prevents patches from a single original tile from being assigned to both training and validation.
- Defaults to a validation fraction of 0.20 and random seed 42. With 38 pairs, this produces 30 training tiles and 8 validation tiles.
- Copies the selected TIFFs into the appropriate folders; the original dataset is not modified.
- Standardizes copied filenames to `*_RGB.tif` and `*_label.tif`, regardless of whether a source label had a `_noBoundary` suffix.
- Records the split and original file paths in `split_manifest.json` for reproducibility.

Expected output:

```text
analysis/airs/data/potsdam/
├── train_images/          # 30 RGB TIFFs
├── train_masks/           # 30 label TIFFs
├── test_images/           # 8 RGB TIFFs
├── test_masks/            # 8 label TIFFs
└── split_manifest.json
```

**Important:** In this repository, the directories named `test_*` are used for the locally held-out validation tiles. This split is not the independent official ISPRS benchmark test set. Adjacent original tiles may still share spatial context, and results from this split should not be presented as official benchmark scores.

#### Preparation options and troubleshooting

| Option | Purpose |
| --- | --- |
| `--val-fraction 0.20` | Proportion of matched tiles assigned to validation. |
| `--seed 42` | Random seed for the tile split. |
| `--expected-tiles 38` | Fail if the number of selected matching pairs differs from the specified value. |
| `--max-tiles N` | Use only the first N matched tiles in sorted order before splitting (0 means all). Useful for a small trial run; adjust or omit `--expected-tiles` accordingly. |
| `--allow-unmatched` | Ignore unmatched files and process only paired tiles. Use deliberately when the dataset includes unlabeled images. |
| `--overwrite` | Replace prepared TIFFs and the split manifest in an existing output directory. |

By default, unmatched images or labels cause an error. Duplicate RGB tiles and duplicate label files of the same variant also cause an error; remove duplicate copies or narrow the input directories. The script checks filenames and matching IDs, not the actual image contents, dimensions or label colors.

For a complete list of parameters:

```bash
python geoseg/prepare_potsdam.py --help
```

If you change the split or regenerate the prepared TIFFs, use a fresh output directory or explicitly add `--overwrite`. **Previously generated patch directories are not removed automatically.** Remove or archive the old `data/potsdam/train/` and `data/potsdam/test/` patch directories before regenerating them. Otherwise stale patches can contaminate the split. Old predictions and overlays should also be kept separate from results for the new split. Do not remove the original dataset in `../datasets/Potsdam/`.

### 4. Generate the training and validation patches

Run the following commands from `analysis/airs/` after activating the environment and preparing the original tiles. The patch size and stride are both 1024 pixels. Training mode applies additional augmentation; validation mode is used for the held-out tiles.

**Training patches:**

```bash
python geoseg/tools/potsdam_patch_split.py \
    --img-dir data/potsdam/train_images \
    --mask-dir data/potsdam/train_masks \
    --output-img-dir data/potsdam/train/images_1024 \
    --output-mask-dir data/potsdam/train/masks_1024 \
    --mode train --split-size 1024 --stride 1024 --rgb-image
```

**Validation patches:**

```bash
python geoseg/tools/potsdam_patch_split.py \
    --img-dir data/potsdam/test_images \
    --mask-dir data/potsdam/test_masks \
    --output-img-dir data/potsdam/test/images_1024 \
    --output-mask-dir data/potsdam/test/masks_1024 \
    --mode val --split-size 1024 --stride 1024 --rgb-image
```

**Do not use `--eroded` with files generated by `prepare_potsdam.py`.** That flag tells the patch script to look for filenames ending in `_label_noBoundary.tif`, whereas the preparation script always normalizes the output to `_label.tif`. Likewise, no `test_masks_eroded/` folder is created or required by this workflow.

Optional: generate color-coded ground-truth masks for visual inspection. These are not the class-index masks used for training or validation.

```bash
python geoseg/tools/potsdam_patch_split.py \
    --img-dir data/potsdam/test_images \
    --mask-dir data/potsdam/test_masks \
    --output-img-dir data/potsdam/test/images_1024 \
    --output-mask-dir data/potsdam/test/masks_1024_rgb \
    --mode val --split-size 1024 --stride 1024 --gt --rgb-image
```

After patch generation, the data layout should look like this:

```text
data/potsdam/
├── train_images/           # Original-size RGB tiles
├── train_masks/            # Original-size label tiles
├── test_images/            # Original-size validation RGB tiles
├── test_masks/             # Original-size validation labels
├── split_manifest.json
├── train/
│   ├── images_1024/        # RGB image patches (.tif)
│   └── masks_1024/         # Class-index masks (.png)
└── test/
    ├── images_1024/        # RGB validation patches (.tif)
    ├── masks_1024/         # Class-index validation masks (.png)
    └── masks_1024_rgb/     # Optional visualization masks
```

Confirm that each image patch in the training and validation directories has a corresponding class-index mask with the same filename stem. Keep the 1024-pixel output layout unless you also adapt the dataset configuration.

### 5. Train UNetFormer on Potsdam

The example configuration is [config/potsdam/unetformer.py](config/potsdam/unetformer.py). It loads the training patches from `data/potsdam/train/` and the validation patches from `data/potsdam/test/`, so no dataset path changes are necessary for the layout above.

From `analysis/airs/`:

```bash
python geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer.py
```

The configuration controls the model, number of epochs, batch sizes, GPU selection, learning rate, checkpoint name and logging. Adjust the batch sizes or device configuration if required by your hardware. UNetFormer uses a pretrained timm backbone by default; ensure the weights are available or configure the model accordingly for offline execution.

Checkpoints are saved under `model_weights/potsdam/`, and CSV training logs under `lightning_logs/potsdam/`. For this configuration the expected checkpoint is:

```text
model_weights/potsdam/unetformer-r18-768crop-ms-e45/unetformer-r18-768crop-ms-e45.ckpt
```

A `last.ckpt` may also be available. The best checkpoint is selected using validation F1. When rerunning training, check the exact checkpoint filename, including possible version suffixes, and ensure the configuration's `test_weights_name` identifies the checkpoint you want to evaluate (without `.ckpt`).

### 6. Evaluate and save predictions

Use the same model configuration as during training:

```bash
python geoseg/potsdam_test.py \
    -c geoseg/config/potsdam/unetformer.py \
    -o fig_results/potsdam/unetformer_demo \
    --rgb -t lr
```

This evaluates the held-out validation patches and saves predicted segmentation masks as PNG files. `--rgb` enables color-coded output. Omit `-t lr` to disable test-time augmentation, or use `-t d4` for the alternative D4 transformations.

If you select a checkpoint using this validation split and subsequently evaluate on it, the results are validation results, not an independent test estimate. For an independent evaluation, reserve a separate test dataset and adapt the evaluation configuration.

### 7. Create overlays and area statistics (optional)

After generating predictions, use the repository's overlay script to combine the segmentation masks with the corresponding aerial image patches:

```bash
python geoseg/create_potsdam_overlays.py \
    --masks fig_results/potsdam/unetformer_demo \
    --images data/potsdam/test/images_1024 \
    --original-images data/potsdam/test_images \
    --output fig_results/potsdam/unetformer_demo/overlays \
    --pixel-size 0.05 --stride 1024
```

The output includes annotated PNG overlays and `flaechenstatistik.csv`, with percentages and estimated areas per class and patch. The Potsdam ground sampling distance is 0.05 m/pixel. The script accounts for padding at the bottom and right edges of the original tiles when calculating the statistics. For other aerial imagery, supply the correct pixel size and adjust the patch geometry as necessary. These statistics are based on predicted classes and are not independently verified survey measurements.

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

Potsdam with DC-Swin (after training that model):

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

These numbers are inherited from the original GeoSeg README (in percent). They are reference results, **not measurements from the custom 80/20 Potsdam split in this README**. Different splits, label variants and stochastic training can lead to different scores.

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
