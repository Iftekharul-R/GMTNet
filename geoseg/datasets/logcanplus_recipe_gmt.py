import random

import albumentations as albu
import numpy as np

from PIL import Image
from skimage.filters import gaussian

from geoseg.datasets.transform import (
    RandomCrop,
    RandomScale,
    SmartCropV1,
)


# =============================================================================
# Shared LOGCAN++ transforms
# =============================================================================

def _horizontal_flip(img, mask):
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
    return img, mask


def _vertical_flip(img, mask):
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
    return img, mask


def _random_rotate(img, mask, degree=0.2):
    angle = random.random() * 2.0 * degree - degree

    img = img.rotate(
        angle,
        Image.BILINEAR,
    )

    mask = mask.rotate(
        angle,
        Image.NEAREST,
    )

    return img, mask


def _random_gaussian_blur(img, mask):
    sigma = 0.15 + random.random() * 1.15

    blurred = gaussian(
        np.asarray(img),
        sigma=sigma,
        channel_axis=-1,
    )

    blurred *= 255.0

    img = Image.fromarray(
        blurred.astype(np.uint8)
    )

    return img, mask


def _normalize(img, mask):
    img = np.asarray(img)
    mask = np.asarray(mask)

    aug = albu.Compose(
        [
            albu.Normalize(),
        ]
    )(
        image=img.copy(),
        mask=mask.copy(),
    )

    return aug["image"], aug["mask"]


# =============================================================================
# POTSDAM
#
# LOGCAN++:
#   RandomSizeAndCrop(size=512, crop_nopad=False)
#       default scale_min=0.5
#       default scale_max=2.0
#       pre_size=None
#   HFlip
#   VFlip
#   RandomRotate(degree=0.2)
#   GaussianBlur
#
# Return sampled resize factor so GMTNet receives the physically correct GSD.
# =============================================================================

def potsdam_logcanplus_gmt_aug(img, mask):
    assert img.size == mask.size

    scale_factor = float(
        random.uniform(
            0.5,
            2.0,
        )
    )

    w, h = [
        int(v * scale_factor)
        for v in img.size
    ]

    img = img.resize(
        (w, h),
        Image.BICUBIC,
    )

    mask = mask.resize(
        (w, h),
        Image.NEAREST,
    )

    crop = RandomCrop(
        512,
        ignore_index=6,
        nopad=False,
    )

    img, mask = crop(
        img,
        mask,
    )

    img, mask = _horizontal_flip(
        img,
        mask,
    )

    img, mask = _vertical_flip(
        img,
        mask,
    )

    img, mask = _random_rotate(
        img,
        mask,
        degree=0.2,
    )

    img, mask = _random_gaussian_blur(
        img,
        mask,
    )

    img, mask = _normalize(
        img,
        mask,
    )

    return (
        img,
        mask,
        scale_factor,
    )


# =============================================================================
# VAIHINGEN
#
# LOGCAN++:
#   RandomScale([0.5, 0.75, 1.0, 1.25, 1.5])
#   SmartCropV1(512, max_ratio=.75, ignore=6, nopad=False)
#   HFlip
#   VFlip
#   RandomRotate(degree=0.2)
#   GaussianBlur
# =============================================================================

def vaihingen_logcanplus_gmt_aug(img, mask):
    scale_aug = RandomScale(
        scale_list=[
            0.5,
            0.75,
            1.0,
            1.25,
            1.5,
        ],
        mode="value",
    )

    img, mask = scale_aug(
        img,
        mask,
    )

    scale_factor = float(
        scale_aug.last_scale
    )

    crop = SmartCropV1(
        crop_size=512,
        max_ratio=0.75,
        ignore_index=6,
        nopad=False,
    )

    img, mask = crop(
        img,
        mask,
    )

    img, mask = _horizontal_flip(
        img,
        mask,
    )

    img, mask = _vertical_flip(
        img,
        mask,
    )

    img, mask = _random_rotate(
        img,
        mask,
        degree=0.2,
    )

    img, mask = _random_gaussian_blur(
        img,
        mask,
    )

    img, mask = _normalize(
        img,
        mask,
    )

    return (
        img,
        mask,
        scale_factor,
    )
