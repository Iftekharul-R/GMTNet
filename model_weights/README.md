# Trained GMTNet Checkpoints

Download the trained GMTNet models using the model zoo links in the main README.

Preserve the following directory structure:

```text
model_weights/
├── LoveDA/
│   ├── gmtnet-r18-loveda-512-e105/
│   │   └── gmtnet-r18-loveda-512-e105.ckpt
│   ├── gmtnet-repvit-m2-3-loveda-512-e105/
│   │   └── gmtnet-repvit-m2-3-loveda-512-e105.ckpt
│   └── gmtnet-swin-small-loveda-512-e105/
│       └── gmtnet-swin-small-loveda-512-e105.ckpt
├── potsdam/
│   ├── gmtnet-r18-potsdam-512-e105/
│   │   └── gmtnet-r18-potsdam-512-e105.ckpt
│   ├── gmtnet-repvit-m2-3-potsdam-512-e105/
│   │   └── gmtnet-repvit-m2-3-potsdam-512-e105.ckpt
│   └── gmtnet-swin-small-potsdam-512-e105/
│       └── gmtnet-swin-small-potsdam-512-e105.ckpt
├── vaihingen/
│   ├── gmtnet-r18-vaihingen-512-crop-ms-e105/
│   │   └── gmtnet-r18-vaihingen-512-crop-ms-e105.ckpt
│   ├── gmtnet-repvit-m2-3-vaihingen-512-crop-ms-e105/
│   │   └── gmtnet-repvit-m2-3-vaihingen-512-crop-ms-e105.ckpt
│   └── gmtnet-swin-small-vaihingen-512-crop-ms-e105/
│       └── gmtnet-swin-small-vaihingen-512-crop-ms-e105.ckpt
└── SHA256SUMS.txt
```

One individual trained model is distributed for each dataset and backbone combination.

The filenames have been generalized for release without modifying the original checkpoint contents.

The released files have passed strict model-state loading and synthetic forward inference verification.

The historical RepViT checkpoints for Potsdam and Vaihingen contain validation-mIoU checkpoint-selection metadata. The public training configurations standardize checkpoint selection to validation mF1.

Individual checkpoint results should not be interpreted as multi-run averages. Refer to the manuscript for aggregate experimental results.

To verify all nine downloaded checkpoints:

```bash
cd model_weights
sha256sum -c SHA256SUMS.txt
```

Only load PyTorch checkpoint files obtained from trusted sources.
