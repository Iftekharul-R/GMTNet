import os
import random

import numpy as np
import torch
import torch.multiprocessing

from torch.utils.data import DataLoader

from catalyst import utils
from catalyst.contrib.nn import Lookahead

from geoseg.datasets.vaihingen_dataset import *
from geoseg.losses import *
from geoseg.models.My.GMTNet_swin import GMTNet


# =============================================================================
# Reproducibility
# =============================================================================

SEED = 42
seed = SEED


def seed_everything(seed_value):

    os.environ[
        "PYTHONHASHSEED"
    ] = str(seed_value)

    random.seed(
        seed_value
    )

    np.random.seed(
        seed_value
    )

    torch.manual_seed(
        seed_value
    )

    torch.cuda.manual_seed(
        seed_value
    )

    torch.cuda.manual_seed_all(
        seed_value
    )

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):

    worker_seed = (
        torch.initial_seed()
        % (2 ** 32)
    )

    np.random.seed(
        worker_seed
    )

    random.seed(
        worker_seed
    )


seed_everything(
    SEED
)


train_generator = torch.Generator()

train_generator.manual_seed(
    SEED
)


val_generator = torch.Generator()

val_generator.manual_seed(
    SEED + 1000
)


torch.multiprocessing.set_sharing_strategy(
    "file_system"
)


# =============================================================================
# Experiment naming
# =============================================================================

weights_name = (
    "gmtnet-swin-small-vaihingen-512-crop-ms-e105"
)

weights_path = (
    "model_weights/vaihingen/{}"
    .format(weights_name)
)

test_weights_name = weights_name

log_name = (
    "vaihingen/{}"
    .format(weights_name)
)


# =============================================================================
# Dataset metadata
# =============================================================================

num_classes = len(
    CLASSES
)

classes = CLASSES

ignore_index = len(
    CLASSES
)


# Controlled final evaluation uses CLI:
#
#     -t 'None'
#
test_time_aug = "None"

output_mask_dir = None
output_mask_rgb_dir = None


# =============================================================================
# Training protocol
#
# IDENTICAL to the frozen Vaihingen UMFormer baseline.
# =============================================================================

max_epoch = 105

train_batch_size = 8
val_batch_size = 8

num_workers = 4


# =============================================================================
# Optimizer hyperparameters
#
# IDENTICAL to Vaihingen UMFormer.
# =============================================================================

lr = 6e-4

weight_decay = 0.01

backbone_lr = 6e-5

backbone_weight_decay = 0.01


# =============================================================================
# Checkpoint strategy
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
#
# ISPRS Vaihingen:
#
#       native GSD = 0.09 m / pixel
#
# During RandomScale(s):
#
#       effective_gsd = 0.09 / s
#
# Validation and test use:
#
#       gsd = 0.09
#
# =============================================================================

use_gsd_metadata = True

native_gsd = 0.09


# =============================================================================
# GMTNet
#
# Same frozen GMTNet architecture as LoveDA and Potsdam.
# Only the dataset's physical GSD changes.
# =============================================================================

net = GMTNet(
    num_classes=num_classes,
    in_chans=3,
    gsd=0.09,
)


# =============================================================================
# Loss
#
# IDENTICAL to Vaihingen UMFormer.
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


# Compatibility variables for train_supervision.py
aux_warmup_epochs = 0

flow_loss_weight = 0.0
freq_loss_weight = 0.0
topo_loss_weight = 0.0


# =============================================================================
# Frozen Vaihingen split
#
# Train:
# 1,3,5,7,11,13,15,17,21,23,26,28,32,34,37
#
# Validation:
# 30
#
# Test:
# 2,4,6,8,10,12,14,16,20,22,24,27,29,31,33,35,38
# =============================================================================


train_dataset = VaihingenDataset(
    data_root="data/vaihingen/train",
    mode="train",
    img_dir="images_1024",
    mask_dir="masks_1024",
    img_suffix=".tif",
    mask_suffix=".png",

    # EXACTLY same as UMFormer baseline.
    mosaic_ratio=0.25,

    # Same augmentation, with only scale metadata returned.
    transform=train_aug_gmt,

    native_gsd=0.09,
)


val_dataset = VaihingenDataset(
    data_root="data/vaihingen/val",
    mode="val",
    img_dir="images_1024",
    mask_dir="masks_1024",
    img_suffix=".tif",
    mask_suffix=".png",
    mosaic_ratio=0.0,
    transform=val_aug,
    native_gsd=0.09,
)


test_dataset = VaihingenDataset(
    data_root="data/vaihingen/test",
    mode="test",
    img_dir="images_1024",
    mask_dir="masks_1024",
    img_suffix=".tif",
    mask_suffix=".png",
    mosaic_ratio=0.0,
    transform=val_aug,
    native_gsd=0.09,
)


# =============================================================================
# DataLoaders
# =============================================================================

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=train_batch_size,
    num_workers=num_workers,
    pin_memory=True,
    shuffle=True,
    drop_last=True,
    worker_init_fn=seed_worker,
    generator=train_generator,
)


val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=val_batch_size,
    num_workers=num_workers,
    shuffle=False,
    pin_memory=True,
    drop_last=False,
    worker_init_fn=seed_worker,
    generator=val_generator,
)


# =============================================================================
# Layer-wise optimization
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
#
# IDENTICAL to Vaihingen baseline.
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
# Learning-rate scheduler
#
# IMPORTANT:
# Vaihingen baseline uses Warm Restarts.
# Do NOT use Potsdam's CosineAnnealingLR here.
# =============================================================================

lr_scheduler = (
    torch.optim.lr_scheduler
    .CosineAnnealingWarmRestarts(
        optimizer,
        T_0=15,
        T_mult=2,
    )
)
