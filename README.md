# GMTNet: Shared Ground-Measure Transport for Physically Consistent Cross-Scale Remote-Sensing Segmentation

Official implementation of **GMTNet**, a GSD-aware framework for physically consistent hierarchical semantic segmentation of remote-sensing images.

## Overview

Conventional hierarchical segmentation networks transfer features across discrete pixel lattices without explicitly accounting for their corresponding physical ground supports. Consequently, identical spatial operations may represent different ground extents when the ground sampling distance (GSD) changes.

GMTNet introduces shared ground-measure transport to construct physically conditioned correspondences across adjacent feature stages. The learned transport plans are reused across hierarchical feature extraction, multi-scale aggregation, and coarse-to-fine semantic reconstruction.

The main components of GMTNet are:

- **Ground-Measure Transport (GMT):** GSD-conditioned construction of adjacent-stage correspondences through adaptive physical-support geometry.
- **Ground-Measure Pyramid (GMP):** Hierarchical feature aggregation using learned transport-based restriction.
- **Reciprocal Decoder:** Coarse-to-fine semantic reconstruction through normalized-transpose prolongation of the shared transport plans.

GMTNet supports ResNet-18, RepViT-M2.3, and Swin-S as hierarchical backbone architectures.

## Motivation

<p align="center">
  <img src="Figures/Motivation.png" width="95%">
</p>

## Network Architecture

<p align="center">
  <img src="Figures/Architecture.png" width="100%">
</p>

## Quantitative Results

The following table summarizes the mean mIoU (%) reported in the manuscript.

| Method | Backbone | LoveDA (Val) | Potsdam (Test) | Vaihingen (Test) |
|:---|:---:|:---:|:---:|:---:|
| GMTNet-R18 | ResNet-18 | 53.43 | 85.74 | 83.40 |
| GMTNet-RepViT | RepViT-M2.3 | **54.27** | 85.69 | 83.06 |
| GMTNet-Swin | Swin-S | 54.07 | **86.57** | **83.68** |

The reported values are averages across independent training runs. The downloadable checkpoints correspond to individual trained models and may therefore produce slightly different results.

## Qualitative Results

<p align="center">
  <img src="Figures/Qualitative_Results.png" width="100%">
</p>

## Installation

The reference implementation was developed and tested with:

- Python 3.10.19
- PyTorch 2.1.2
- CUDA 12.1
- PyTorch Lightning 2.1.3
- torchvision 0.16.2
- timm 1.0.22

Clone the repository or download its source code, and enter the project directory.

Create a Python environment:

```bash
conda create -n gmtnet python=3.10.19 -y
conda activate gmtnet
```

Install PyTorch for CUDA 12.1:

```bash
pip install torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cu121
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Use an appropriate PyTorch installation for your hardware and CUDA environment.

## Dataset Preparation

GMTNet is evaluated on three remote-sensing semantic segmentation benchmarks.

| Dataset | Native GSD (m/pixel) | Train | Validation | Test |
|:---|:---:|---:|---:|---:|
| LoveDA | 0.30 | 2522 | 1669 | 1796 |
| ISPRS Potsdam | 0.05 | 2376 | 36 | 504 |
| ISPRS Vaihingen | 0.09 | 696 | 6 | 113 |

LoveDA counts correspond to images. Potsdam and Vaihingen counts correspond to prepared image-mask patches.

Please download the original datasets from their official providers and follow the instructions in [Dataset Preparation](data/README.md).

The dataset loaders update the supplied GSD according to the sampled geometric resizing factor during training.

## Pretrained Backbones

Download the corresponding pretrained backbone checkpoint
before training or evaluating GMTNet.

| Backbone | Pretrained Checkpoint | Download |
|:---|:---|:---:|
| ResNet-18 | `resnet18.fb_swsl_ig1b_ft_in1k.pth` | [Google Drive](https://drive.google.com/file/d/1exGeHMWiQlcS92E1tn-PojYXx4By9CrL/view?usp=sharing) |
| RepViT-M2.3 | `repvit_m2_3_450e_timm_converted.pth` | [Google Drive](https://drive.google.com/file/d/1TRsjoSgRBk6SXEMT6obaidIE1f-Va7pm/view?usp=sharing) |
| Swin-S | `stseg_small.pth` | [Google Drive](https://drive.google.com/file/d/11CUHVlvwNbpiINL9OTiIFMNKpGKg3dt_/view?usp=sharing) |

Place the downloaded checkpoint files in the following
directory without changing their filenames:

```text
pretrain_weights/
├── resnet18.fb_swsl_ig1b_ft_in1k.pth
├── repvit_m2_3_450e_timm_converted.pth
└── stseg_small.pth
```

- **ResNet-18:** Semi-weakly supervised pretrained checkpoint.
- **RepViT-M2.3:** Converted 450-epoch pretrained checkpoint
  compatible with the reference timm implementation.
- **Swin-S:** DC-Swin backbone initialization used in our
  experiments.

All three backbone checkpoints have been verified with
their corresponding GMTNet implementations.

See [Pretrained Backbone Instructions](pretrain_weights/README.md)
for additional information and checkpoint integrity verification.

The original pretrained weights remain subject to their
respective licensing and redistribution terms.

## Model Zoo

The trained GMTNet checkpoints for LoveDA, ISPRS Potsdam,
and ISPRS Vaihingen are available through Google Drive.

| Model | Backbone | LoveDA | Potsdam | Vaihingen |
|:---|:---|:---:|:---:|:---:|
| GMTNet-R18 | ResNet-18 | [Google Drive](https://drive.google.com/drive/folders/1M2_34sMx8fRvtfP-uj1lcxuH28aBQBmL?usp=sharing) | [Google Drive](https://drive.google.com/drive/folders/1pMG2-3rOUea3IzbW6opP6NmNDXibezvT?usp=sharing) | [Google Drive](https://drive.google.com/drive/folders/1gyQZepE4qUOn0QGDaE9q8MLSRYrheCWF?usp=sharing) |
| GMTNet-RepViT | RepViT-M2.3 | [Google Drive](https://drive.google.com/drive/folders/1irw90Igne_t_izqzpFGHpPq6EQNXV0bR?usp=sharing) | [Google Drive](https://drive.google.com/drive/folders/1uylFg4aiv2xNRV5jTHHNUuPVAWyl8Jd1?usp=sharing) | [Google Drive](https://drive.google.com/drive/folders/1P2lvg4wjhaLh3dvBsPOR1ggYog634xr7?usp=sharing) |
| GMTNet-Swin | Swin-S | [Google Drive](https://drive.google.com/drive/folders/1-k9qehmr7uGBqm_8H5oVV6_ezSK57_aV?usp=sharing) | [Google Drive](https://drive.google.com/drive/folders/1puaqKdUhQayge1NPgnJLJJ0VlqOfPUqX?usp=sharing) | [Google Drive](https://drive.google.com/drive/folders/1mmJCdsjgVdQGmwRCd22lASFvEgYuaj5n?usp=sharing) |

One trained checkpoint is provided for each dataset and
backbone combination.

See [Trained Model Instructions](model_weights/README.md) for the required directory structure.

## Training

All commands should be executed from the root directory of the repository.

### LoveDA

```bash
python train_supervision.py -c config/LoveDA/gmtnet.py --seed 42
```

### Potsdam

```bash
python train_supervision.py -c config/potsdam/gmtnet.py --seed 42
```

### Vaihingen

```bash
python train_supervision.py -c config/vaihingen/gmtnet.py --seed 42
```

To train GMTNet with an alternative backbone, use the corresponding configuration file:

| Backbone | Configuration filename |
|:---|:---|
| ResNet-18 | gmtnet.py |
| RepViT-M2.3 | gmtnet_repvit_m2_3.py |
| Swin-S | gmtnet_swin_small.py |

Dataset-specific batch sizes, augmentation policies, learning rates, optimization schedules, and native GSD values are defined within the configuration files.

The public configurations use maximum validation mF1 for checkpoint selection. Use a separate experiment name and output directory when conducting additional training runs to avoid mixing checkpoints.

## Evaluation

Download the required trained model and pretrained backbone before evaluation.

The following commands disable test-time augmentation.

### LoveDA validation

```bash
python loveda_test.py \
    -c config/LoveDA/gmtnet.py \
    --checkpoint model_weights/LoveDA/gmtnet-r18-loveda-512-e105/gmtnet-r18-loveda-512-e105.ckpt \
    -o outputs/LoveDA \
    -t None \
    --domain combined \
    --rgb
```

For separate Urban and Rural validation evaluations, use `--domain urban` or `--domain rural`, respectively.

The labeled validation evaluation is distinct from the official hidden-label LoveDA test-server protocol.

### Potsdam test

```bash
python potsdam_test.py \
    -c config/potsdam/gmtnet.py \
    -o outputs/potsdam \
    -t None \
    --rgb
```

### Vaihingen test

```bash
python vaihingen_test.py \
    -c config/vaihingen/gmtnet.py \
    -o outputs/vaihingen \
    -t None \
    --rgb
```

For RepViT-M2.3 and Swin-S, replace the configuration filename with the corresponding backbone configuration. For LoveDA, also provide its corresponding checkpoint path explicitly.

## Physical-Scale Conditioning

GMTNet accepts the ground sampling distance in meters per pixel.

For an image resized by a spatial scale factor r, the synchronized effective GSD is:

```text
g_effective = g_native / r
```

The model supports per-sample GSD metadata, allowing its physical-support geometry to operate in metric ground coordinates.

## Repository Structure

```text
GMTNet/
├── config/
│   ├── LoveDA/
│   ├── potsdam/
│   └── vaihingen/
├── geoseg/
│   ├── datasets/
│   ├── losses/
│   └── models/
├── tools/
├── Figures/
├── data/
├── pretrain_weights/
├── model_weights/
├── train_supervision.py
├── loveda_test.py
├── potsdam_test.py
├── vaihingen_test.py
└── requirements.txt
```

## Reproducibility

The public repository contains the three principal GMTNet backbone implementations and their dataset-specific configurations.

All released trained checkpoints have been verified through strict state-dictionary loading and forward inference using the reference software environment.

SHA-256 checksum files are provided with the downloadable weights to verify file integrity.

## Acknowledgments

We acknowledge the open-source GeoSeg framework and the developers of the ResNet, RepViT, Swin Transformer, and DC-Swin implementations used in this work.

We also thank the LoveDA and ISPRS benchmark providers for making their remote-sensing datasets available to the research community.

## Citation

Bibliographic information will be updated when the manuscript becomes publicly available.
