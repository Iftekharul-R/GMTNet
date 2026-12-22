# Pretrained Backbone Weights

Download the required pretrained backbone checkpoints using the links in the main repository README.

| Backbone | Required filename |
|:---|:---|
| ResNet-18 | resnet18.fb_swsl_ig1b_ft_in1k.pth |
| RepViT-M2.3 | repvit_m2_3_450e_timm_converted.pth |
| Swin-S | stseg_small.pth |

Place the checkpoint files directly in this directory without changing their filenames.

The ResNet-18 checkpoint corresponds to semi-weakly supervised pretraining.

The RepViT-M2.3 checkpoint is the converted 450-epoch pretrained checkpoint compatible with the reference timm implementation.

The Swin-S checkpoint corresponds to the DC-Swin backbone initialization used in the experiments.

To verify the integrity of the downloaded files:

```bash
cd pretrain_weights
sha256sum -c SHA256SUMS.txt
```

The original pretrained weights remain subject to their respective licensing and redistribution terms.
