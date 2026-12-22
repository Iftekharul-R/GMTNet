# Dataset Preparation

Download the original datasets from their official providers and organize them as described below.

## 1. LoveDA

Native GSD: 0.30 m/pixel.

The original LoveDA directory structure is retained.

```text
data/LoveDA/
├── Train/
│   ├── Urban/
│   │   ├── images_png/
│   │   └── masks_png/
│   └── Rural/
│       ├── images_png/
│       └── masks_png/
├── Val/
│   ├── Urban/
│   │   ├── images_png/
│   │   └── masks_png/
│   └── Rural/
│       ├── images_png/
│       └── masks_png/
└── Test/
    ├── Urban/
    │   └── images_png/
    └── Rural/
        └── images_png/
```

Expected image counts:

| Split | Images |
|:---|---:|
| Train | 2522 |
| Validation | 1669 |
| Official test | 1796 |

The official LoveDA test labels are not publicly provided with the test images.

The LoveDA dataset loader handles conversion from the original dataset labels to the training label representation.

## 2. ISPRS Potsdam

Native GSD: 0.05 m/pixel.

The experiments use three-channel RGB orthophotos without DSM or nDSM.

### Tile partitions

Training:

```text
2_11, 2_12,
3_10, 3_11, 3_12,
4_10, 4_11, 4_12,
5_10, 5_11, 5_12,
6_7, 6_8, 6_9, 6_10, 6_11, 6_12,
7_7, 7_8, 7_9, 7_11, 7_12
```

Validation:

```text
2_10
```

Testing:

```text
2_13, 2_14,
3_13, 3_14,
4_13, 4_14, 4_15,
5_13, 5_14, 5_15,
6_13, 6_14, 6_15,
7_13
```

The partitions are disjoint at tile level.

### Original dataset structure

```text
data/potsdam/
├── 2_Ortho_RGB/
│   └── 2_Ortho_RGB/
└── 5_Labels_all_noBoundary/
```

Prepare the raw tile partitions:

```bash
python tools/prepare_potsdam_umformer_rgb_split.py \
    --data-root data/potsdam
```

Generate the training patches:

```bash
python tools/potsdam_patch_split.py \
    --img-dir data/potsdam/raw_split/train/images \
    --mask-dir data/potsdam/raw_split/train/masks \
    --output-img-dir data/potsdam/train/images_1024 \
    --output-mask-dir data/potsdam/train/masks_1024 \
    --rgb-image \
    --eroded \
    --mode train \
    --split-size 1024 \
    --stride 1024
```

Generate the validation and test patches:

```bash
for split in val test
do
    python tools/potsdam_patch_split.py \
        --img-dir data/potsdam/raw_split/${split}/images \
        --mask-dir data/potsdam/raw_split/${split}/masks \
        --output-img-dir data/potsdam/${split}/images_1024 \
        --output-mask-dir data/potsdam/${split}/masks_1024 \
        --rgb-image \
        --eroded \
        --mode ${split} \
        --val-scale 1.0 \
        --split-size 1024 \
        --stride 1024
done
```

Expected prepared dataset:

| Split | Tiles | Patches |
|:---|---:|---:|
| Train | 22 | 2376 |
| Validation | 1 | 36 |
| Test | 14 | 504 |

The training patch-generation utility includes original and flipped image variants.

## 3. ISPRS Vaihingen

Native GSD: 0.09 m/pixel.

The experiments use three-band TOP imagery without DSM or nDSM.

### Tile partitions

Training:

```text
1, 3, 5, 7, 11, 13, 15, 17,
21, 23, 26, 28, 32, 34, 37
```

Validation:

```text
30
```

Testing:

```text
2, 4, 6, 8, 10, 12, 14, 16,
20, 22, 24, 27, 29, 31, 33, 35, 38
```

Arrange the original tiles and their corresponding labels into disjoint training, validation, and test directories.

The supplied preprocessing utility is:

```bash
python tools/vaihingen_patch_split.py --help
```

It supports patch generation, overlapping training patches, geometric augmentation, and complete or boundary-eroded masks.

The reference prepared datasets contain:

| Split | Tiles | Patches |
|:---|---:|---:|
| Train | 15 | 696 |
| Validation | 1 | 6 |
| Test | 17 | 113 |

Use 1024 × 1024 prepared patches and retain the native image resolution for evaluation.

The exact historical Vaihingen preprocessing command was not retained in the available command record. When regenerating the data, verify patch counts, tile membership, mask variants, and augmentation settings against the reference protocol before training.

## Final ISPRS Directory Structure

Both ISPRS datasets should have the following structure:

```text
data/
├── potsdam/
│   ├── train/
│   │   ├── images_1024/
│   │   └── masks_1024/
│   ├── val/
│   │   ├── images_1024/
│   │   └── masks_1024/
│   └── test/
│       ├── images_1024/
│       └── masks_1024/
└── vaihingen/
    ├── train/
    │   ├── images_1024/
    │   └── masks_1024/
    ├── val/
    │   ├── images_1024/
    │   └── masks_1024/
    └── test/
        ├── images_1024/
        └── masks_1024/
```

The image patches use TIFF format. The training masks use single-channel PNG class indices. Images and masks must have matching filename stems.

## ISPRS Class Labels

| Index | Class |
|---:|:---|
| 0 | Impervious surface |
| 1 | Building |
| 2 | Low vegetation |
| 3 | Tree |
| 4 | Car |
| 5 | Clutter |
| 6 | Ignored label |

Clutter is excluded from the reported ISPRS mean IoU and mean F1 calculations.

Do not convert the indexed training masks into RGB visualization masks before loading them for training.

## Ground Sampling Distance

Use the following nominal GSD values:

- LoveDA: 0.30 m/pixel
- Potsdam: 0.05 m/pixel
- Vaihingen: 0.09 m/pixel

Online resizing is handled by the dataset loaders, which synchronize the effective GSD with the sampled resizing factor.

The original datasets are not redistributed through this repository.
