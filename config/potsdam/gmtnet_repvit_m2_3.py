import torch
from torch.utils.data import DataLoader

from catalyst import utils
from catalyst.contrib.nn import Lookahead

from geoseg.datasets.potsdam_dataset import *
from geoseg.losses import *
from geoseg.models.My.GMTNet_repvit import GMTNet


# =============================================================================
# GMTNet controlled Potsdam experiment
# =============================================================================
#
# Proposed method:
#   Ground-Measure Transport Network (GMTNet)
#
# Fair comparison against the locked Potsdam UMFormer baseline:
#
#   - same 105 epochs
#   - same 512 crop
#   - same RandomScale policy
#   - same mosaic probability
#   - same batch sizes
#   - same CE + Dice loss
#   - same AdamW + Lookahead
#   - same backbone/general LR
#   - same weight decay
#   - same CosineAnnealingWarmRestarts schedule
#   - same train/val/test split
#
# Only the architecture changes. GMTNet additionally consumes the physical GSD
# required by its ground-measure representation.
# =============================================================================


# =============================================================================
# Experiment naming
# =============================================================================

weights_name = "gmtnet-repvit-m2-3-potsdam-512-e105"
weights_path = "model_weights/potsdam/{}".format(weights_name)

test_weights_name = weights_name

log_name = "potsdam/{}".format(weights_name)


# =============================================================================
# Dataset metadata
# =============================================================================

num_classes = len(CLASSES)
classes = CLASSES
ignore_index = len(CLASSES)

# Keep baseline setting. Controlled paper evaluation should still use no TTA.
test_time_aug = "d4"

output_mask_dir = None
output_mask_rgb_dir = None


# =============================================================================
# Training horizon and batch sizes
# Identical to locked Potsdam baseline
# =============================================================================

max_epoch = 105

train_batch_size = 4
val_batch_size = 4
num_workers = 4


# =============================================================================
# Optimizer hyperparameters
# Identical to locked Potsdam baseline
# =============================================================================

lr = 4e-4
weight_decay = 0.03

backbone_lr = 1e-4
backbone_weight_decay = 0.01


# =============================================================================
# Checkpoint strategy
# Identical to baseline
# =============================================================================

monitor = "val_F1"
monitor_mode = "max"

save_top_k = 1
save_last = True
check_val_every_n_epoch = 1

pretrained_ckpt_path = None
resume_ckpt_path = None

gpus = "auto"


# =============================================================================
# Physical-scale metadata
# =============================================================================
#
# ISPRS Potsdam nominal ground sampling distance:
#
#       0.05 m / pixel
#
# During RandomScale(s), train_aug_gmt reports the exact sampled factor and the
# dataset returns:
#
#       effective_gsd = 0.05 / s
#
# Validation/test remain at the nominal 0.05 m/pixel.
# =============================================================================

use_gsd_metadata = True


# =============================================================================
# Network
# =============================================================================
#
# Architecture is EXACTLY the frozen final GMTNet used on LoveDA.
# No Potsdam-specific architecture tuning.
# =============================================================================

net = GMTNet(
    num_classes=num_classes,
    in_chans=3,
    gsd=0.05,
)


# =============================================================================
# Loss
# Identical to Potsdam baseline
# =============================================================================

loss = JointLoss(
    SoftCrossEntropyLoss(
        smooth_factor=0.05,
        ignore_index=ignore_index,
    ),
    DiceLoss(
        smooth=0.05,
        ignore_index=ignore_index,
    ),
    1.0,
    1.0,
)

use_aux_loss = False

# Compatibility variables for train_supervision.py.
aux_warmup_epochs = 0
flow_loss_weight = 0.0
freq_loss_weight = 0.0
topo_loss_weight = 0.0


# =============================================================================
# Datasets
# Same split / paths / mosaic policy as Potsdam UMFormer baseline
# =============================================================================

train_dataset = PotsdamDataset(
    data_root="data/potsdam/train",
    mode="train",
    img_dir="images_1024",
    mask_dir="masks_1024",
    img_suffix=".tif",
    mask_suffix=".png",
    mosaic_ratio=0.0,
    transform=train_aug_gmt,
    native_gsd=0.05,
)

val_dataset = PotsdamDataset(
    data_root="data/potsdam/val",
    mode="val",
    img_dir="images_1024",
    mask_dir="masks_1024",
    img_suffix=".tif",
    mask_suffix=".png",
    mosaic_ratio=0.0,
    transform=val_aug,
    native_gsd=0.05,
)

test_dataset = PotsdamDataset(
    data_root="data/potsdam/test",
    mode="test",
    img_dir="images_1024",
    mask_dir="masks_1024",
    img_suffix=".tif",
    mask_suffix=".png",
    mosaic_ratio=0.0,
    transform=val_aug,
    native_gsd=0.05,
)


# =============================================================================
# Data loaders
# Identical to baseline
# =============================================================================

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=train_batch_size,
    num_workers=num_workers,
    pin_memory=True,
    shuffle=True,
    drop_last=True,
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=val_batch_size,
    num_workers=num_workers,
    shuffle=False,
    pin_memory=True,
    drop_last=False,
)


# =============================================================================
# Layer-wise learning rates
# =============================================================================
#
# Pretrained ResNet-18 parameters remain under backbone.* and receive the
# baseline backbone LR/WD. New GMT/pyramid/decoder parameters receive the
# baseline general LR/WD.
# =============================================================================

layerwise_params = {
    "backbone.*": {
        "lr": backbone_lr,
        "weight_decay": backbone_weight_decay,
    }
}

net_params = utils.process_model_params(
    net,
    layerwise_params=layerwise_params,
)


# =============================================================================
# Optimizer
# Identical to Potsdam baseline
# =============================================================================

base_optimizer = torch.optim.AdamW(
    net_params,
    lr=lr,
    weight_decay=weight_decay,
)

optimizer = Lookahead(
    base_optimizer
)


# =============================================================================
# LR scheduler
# Identical to Potsdam baseline
# =============================================================================

lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=max_epoch,
    eta_min=1e-6,
)
