import os
import os.path as osp
import random

import albumentations as albu
import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset

from .transform import *


CLASSES = (
    'ImSurf',
    'Building',
    'LowVeg',
    'Tree',
    'Car',
    'Clutter'
)

PALETTE = [
    [255, 255, 255],
    [0, 0, 255],
    [0, 255, 255],
    [0, 255, 0],
    [255, 204, 0],
    [255, 0, 0]
]


ORIGIN_IMG_SIZE = (1024, 1024)
INPUT_IMG_SIZE = (1024, 1024)
TEST_IMG_SIZE = (1024, 1024)


# =============================================================================
# Standard Vaihingen training augmentation
# Used by UMFormer and retained unchanged.
# =============================================================================

def get_training_transform():
    train_transform = [
        albu.RandomRotate90(p=0.5),
        albu.Normalize()
    ]

    return albu.Compose(train_transform)


def train_aug(img, mask):

    crop_aug = Compose([
        RandomScale(
            scale_list=[
                0.5,
                0.75,
                1.0,
                1.25,
                1.5
            ],
            mode='value'
        ),
        SmartCropV1(
            crop_size=512,
            max_ratio=0.75,
            ignore_index=len(CLASSES),
            nopad=False
        )
    ])

    img, mask = crop_aug(
        img,
        mask
    )

    img = np.array(img)
    mask = np.array(mask)

    aug = get_training_transform()(
        image=img.copy(),
        mask=mask.copy()
    )

    img = aug['image']
    mask = aug['mask']

    return img, mask


# =============================================================================
# GMTNet-specific training augmentation
#
# Spatial augmentation is IDENTICAL to train_aug().
#
# GMTNet additionally reads the exact scale sampled by RandomScale so the
# dataset can calculate:
#
#       effective_gsd = native_gsd / scale_factor
#
# For Vaihingen:
#
#       native_gsd = 0.09 m/pixel
#
# Examples:
#
# scale 0.50 -> effective GSD = 0.18 m/pixel
# scale 0.75 -> effective GSD = 0.12 m/pixel
# scale 1.00 -> effective GSD = 0.09 m/pixel
# scale 1.25 -> effective GSD = 0.072 m/pixel
# scale 1.50 -> effective GSD = 0.06 m/pixel
#
# Reading last_scale introduces no new random draw.
# =============================================================================

def train_aug_gmt(img, mask):

    scale_aug = RandomScale(
        scale_list=[
            0.5,
            0.75,
            1.0,
            1.25,
            1.5
        ],
        mode='value'
    )

    crop_aug = Compose([
        scale_aug,
        SmartCropV1(
            crop_size=512,
            max_ratio=0.75,
            ignore_index=len(CLASSES),
            nopad=False
        )
    ])

    img, mask = crop_aug(
        img,
        mask
    )

    scale_factor = float(
        getattr(
            scale_aug,
            "last_scale",
            1.0
        )
    )

    if scale_factor <= 0:
        raise RuntimeError(
            f"Invalid RandomScale factor: {scale_factor}"
        )

    img = np.array(img)
    mask = np.array(mask)

    # Same Rotate90 + Normalize pipeline as baseline.
    aug = get_training_transform()(
        image=img.copy(),
        mask=mask.copy()
    )

    img = aug['image']
    mask = aug['mask']

    return img, mask, scale_factor


# =============================================================================
# Validation/test augmentation
# =============================================================================

def get_val_transform():

    val_transform = [
        albu.Normalize()
    ]

    return albu.Compose(
        val_transform
    )


def val_aug(img, mask):

    img = np.array(img)
    mask = np.array(mask)

    aug = get_val_transform()(
        image=img.copy(),
        mask=mask.copy()
    )

    img = aug['image']
    mask = aug['mask']

    return img, mask


# =============================================================================
# Dataset
# =============================================================================

class VaihingenDataset(Dataset):

    def __init__(
        self,
        data_root='data/vaihingen/test',
        mode='val',
        img_dir='images_1024',
        mask_dir='masks_1024',
        img_suffix='.tif',
        mask_suffix='.png',
        transform=val_aug,
        mosaic_ratio=0.0,
        img_size=ORIGIN_IMG_SIZE,
        native_gsd=None,
    ):

        self.data_root = data_root

        self.img_dir = img_dir
        self.mask_dir = mask_dir

        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix

        self.transform = transform

        self.mode = mode

        self.mosaic_ratio = mosaic_ratio

        self.img_size = img_size

        # -------------------------------------------------------------
        # GMTNet physical-scale metadata
        #
        # native_gsd=None:
        #     Original UMFormer behavior is preserved exactly.
        #
        # native_gsd=<positive float>:
        #     Dataset additionally returns "gsd".
        # -------------------------------------------------------------

        self.native_gsd = (
            None
            if native_gsd is None
            else float(native_gsd)
        )

        if (
            self.native_gsd is not None
            and self.native_gsd <= 0
        ):
            raise ValueError(
                "native_gsd must be positive."
            )

        self.img_ids = self.get_img_ids(
            self.data_root,
            self.img_dir,
            self.mask_dir
        )


    def __getitem__(self, index):

        p_ratio = random.random()

        if (
            p_ratio > self.mosaic_ratio
            or self.mode == 'val'
            or self.mode == 'test'
        ):

            img, mask = self.load_img_and_mask(
                index
            )

        else:

            img, mask = self.load_mosaic_img_and_mask(
                index
            )

        # Validation/test and ordinary transforms use native scale.
        scale_factor = 1.0

        if self.transform:

            transformed = self.transform(
                img,
                mask
            )

            if (
                isinstance(
                    transformed,
                    (tuple, list)
                )
                and len(transformed) == 3
            ):

                img, mask, scale_factor = transformed

            else:

                img, mask = transformed

        scale_factor = float(
            scale_factor
        )

        if scale_factor <= 0:
            raise RuntimeError(
                f"Invalid spatial scale factor: {scale_factor}"
            )

        img = torch.from_numpy(
            img
        ).permute(
            2,
            0,
            1
        ).float()

        mask = torch.from_numpy(
            mask
        ).long()

        img_id = self.img_ids[
            index
        ]

        results = dict(
            img_id=img_id,
            img=img,
            gt_semantic_seg=mask
        )

        # -------------------------------------------------------------
        # Config-gated GMTNet GSD metadata.
        #
        # UMFormer:
        #     native_gsd=None -> no new dictionary key.
        #
        # GMTNet:
        #     native_gsd=0.09
        #
        # effective_gsd = native_gsd / RandomScale factor
        # -------------------------------------------------------------

        if self.native_gsd is not None:

            effective_gsd = (
                self.native_gsd
                / scale_factor
            )

            results["gsd"] = torch.tensor(
                effective_gsd,
                dtype=torch.float32
            )

        return results


    def __len__(self):

        return len(
            self.img_ids
        )


    def get_img_ids(
        self,
        data_root,
        img_dir,
        mask_dir
    ):

        img_filename_list = os.listdir(
            osp.join(
                data_root,
                img_dir
            )
        )

        mask_filename_list = os.listdir(
            osp.join(
                data_root,
                mask_dir
            )
        )

        assert (
            len(img_filename_list)
            == len(mask_filename_list)
        )

        img_ids = [
            str(
                file_name.split('.')[0]
            )
            for file_name
            in mask_filename_list
        ]

        return img_ids


    def load_img_and_mask(
        self,
        index
    ):

        img_id = self.img_ids[
            index
        ]

        img_name = osp.join(
            self.data_root,
            self.img_dir,
            img_id + self.img_suffix
        )

        mask_name = osp.join(
            self.data_root,
            self.mask_dir,
            img_id + self.mask_suffix
        )

        # Vaihingen TOP has three source bands.
        # PIL RGB mode simply keeps a standard 3-channel tensor interface.
        img = Image.open(
            img_name
        ).convert(
            'RGB'
        )

        mask = Image.open(
            mask_name
        ).convert(
            'L'
        )

        return img, mask


    def load_mosaic_img_and_mask(
        self,
        index
    ):

        indexes = [
            index
        ] + [
            random.randint(
                0,
                len(self.img_ids) - 1
            )
            for _ in range(3)
        ]

        img_a, mask_a = self.load_img_and_mask(
            indexes[0]
        )

        img_b, mask_b = self.load_img_and_mask(
            indexes[1]
        )

        img_c, mask_c = self.load_img_and_mask(
            indexes[2]
        )

        img_d, mask_d = self.load_img_and_mask(
            indexes[3]
        )

        img_a = np.array(img_a)
        mask_a = np.array(mask_a)

        img_b = np.array(img_b)
        mask_b = np.array(mask_b)

        img_c = np.array(img_c)
        mask_c = np.array(mask_c)

        img_d = np.array(img_d)
        mask_d = np.array(mask_d)

        h = self.img_size[0]
        w = self.img_size[1]

        start_x = w // 4
        start_y = h // 4

        offset_x = random.randint(
            start_x,
            w - start_x
        )

        offset_y = random.randint(
            start_y,
            h - start_y
        )

        crop_size_a = (
            offset_x,
            offset_y
        )

        crop_size_b = (
            w - offset_x,
            offset_y
        )

        crop_size_c = (
            offset_x,
            h - offset_y
        )

        crop_size_d = (
            w - offset_x,
            h - offset_y
        )

        random_crop_a = albu.RandomCrop(
            width=crop_size_a[0],
            height=crop_size_a[1]
        )

        random_crop_b = albu.RandomCrop(
            width=crop_size_b[0],
            height=crop_size_b[1]
        )

        random_crop_c = albu.RandomCrop(
            width=crop_size_c[0],
            height=crop_size_c[1]
        )

        random_crop_d = albu.RandomCrop(
            width=crop_size_d[0],
            height=crop_size_d[1]
        )

        cropped_a = random_crop_a(
            image=img_a.copy(),
            mask=mask_a.copy()
        )

        cropped_b = random_crop_b(
            image=img_b.copy(),
            mask=mask_b.copy()
        )

        cropped_c = random_crop_c(
            image=img_c.copy(),
            mask=mask_c.copy()
        )

        cropped_d = random_crop_d(
            image=img_d.copy(),
            mask=mask_d.copy()
        )

        img_crop_a = cropped_a['image']
        mask_crop_a = cropped_a['mask']

        img_crop_b = cropped_b['image']
        mask_crop_b = cropped_b['mask']

        img_crop_c = cropped_c['image']
        mask_crop_c = cropped_c['mask']

        img_crop_d = cropped_d['image']
        mask_crop_d = cropped_d['mask']

        top = np.concatenate(
            (
                img_crop_a,
                img_crop_b
            ),
            axis=1
        )

        bottom = np.concatenate(
            (
                img_crop_c,
                img_crop_d
            ),
            axis=1
        )

        img = np.concatenate(
            (
                top,
                bottom
            ),
            axis=0
        )

        top_mask = np.concatenate(
            (
                mask_crop_a,
                mask_crop_b
            ),
            axis=1
        )

        bottom_mask = np.concatenate(
            (
                mask_crop_c,
                mask_crop_d
            ),
            axis=1
        )

        mask = np.concatenate(
            (
                top_mask,
                bottom_mask
            ),
            axis=0
        )

        mask = np.ascontiguousarray(
            mask
        )

        img = np.ascontiguousarray(
            img
        )

        img = Image.fromarray(
            img
        )

        mask = Image.fromarray(
            mask
        )

        return img, mask


# =============================================================================
# Visualization helpers
# Original behavior retained.
# =============================================================================

def show_img_mask_seg(
    seg_path,
    img_path,
    mask_path,
    start_seg_index
):

    seg_list = os.listdir(
        seg_path
    )

    seg_list = [
        f
        for f in seg_list
        if f.endswith('.png')
    ]

    fig, ax = plt.subplots(
        2,
        3,
        figsize=(18, 12)
    )

    seg_list = seg_list[
        start_seg_index:
        start_seg_index + 2
    ]

    patches = [
        mpatches.Patch(
            color=np.array(PALETTE[i]) / 255.,
            label=CLASSES[i]
        )
        for i in range(len(CLASSES))
    ]

    for i in range(
        len(seg_list)
    ):

        seg_id = seg_list[i]

        img_seg = cv2.imread(
            f'{seg_path}/{seg_id}',
            cv2.IMREAD_UNCHANGED
        )

        img_seg = img_seg.astype(
            np.uint8
        )

        img_seg = Image.fromarray(
            img_seg
        ).convert(
            'P'
        )

        img_seg.putpalette(
            np.array(
                PALETTE,
                dtype=np.uint8
            )
        )

        img_seg = np.array(
            img_seg.convert('RGB')
        )

        mask = cv2.imread(
            f'{mask_path}/{seg_id}',
            cv2.IMREAD_UNCHANGED
        )

        mask = mask.astype(
            np.uint8
        )

        mask = Image.fromarray(
            mask
        ).convert(
            'P'
        )

        mask.putpalette(
            np.array(
                PALETTE,
                dtype=np.uint8
            )
        )

        mask = np.array(
            mask.convert('RGB')
        )

        img_id = (
            str(
                seg_id.split('.')[0]
            )
            + '.tif'
        )

        img = cv2.imread(
            f'{img_path}/{img_id}',
            cv2.IMREAD_COLOR
        )

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        ax[i, 0].set_axis_off()
        ax[i, 0].imshow(img)
        ax[i, 0].set_title(
            'RS IMAGE ' + img_id
        )

        ax[i, 1].set_axis_off()
        ax[i, 1].imshow(mask)
        ax[i, 1].set_title(
            'Mask True ' + seg_id
        )

        ax[i, 2].set_axis_off()
        ax[i, 2].imshow(img_seg)
        ax[i, 2].set_title(
            'Mask Predict ' + seg_id
        )

        ax[i, 2].legend(
            handles=patches,
            bbox_to_anchor=(1.05, 1),
            loc=2,
            borderaxespad=0.,
            fontsize='large'
        )


def show_seg(
    seg_path,
    img_path,
    start_seg_index
):

    seg_list = os.listdir(
        seg_path
    )

    seg_list = [
        f
        for f in seg_list
        if f.endswith('.png')
    ]

    fig, ax = plt.subplots(
        2,
        2,
        figsize=(12, 12)
    )

    seg_list = seg_list[
        start_seg_index:
        start_seg_index + 2
    ]

    patches = [
        mpatches.Patch(
            color=np.array(PALETTE[i]) / 255.,
            label=CLASSES[i]
        )
        for i in range(len(CLASSES))
    ]

    for i in range(
        len(seg_list)
    ):

        seg_id = seg_list[i]

        img_seg = cv2.imread(
            f'{seg_path}/{seg_id}',
            cv2.IMREAD_UNCHANGED
        )

        img_seg = img_seg.astype(
            np.uint8
        )

        img_seg = Image.fromarray(
            img_seg
        ).convert(
            'P'
        )

        img_seg.putpalette(
            np.array(
                PALETTE,
                dtype=np.uint8
            )
        )

        img_seg = np.array(
            img_seg.convert('RGB')
        )

        img_id = (
            str(
                seg_id.split('.')[0]
            )
            + '.tif'
        )

        img = cv2.imread(
            f'{img_path}/{img_id}',
            cv2.IMREAD_COLOR
        )

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        ax[i, 0].set_axis_off()
        ax[i, 0].imshow(img)

        ax[i, 0].set_title(
            'RS IMAGE ' + img_id
        )

        ax[i, 1].set_axis_off()
        ax[i, 1].imshow(img_seg)

        ax[i, 1].set_title(
            'Seg IMAGE ' + seg_id
        )

        ax[i, 1].legend(
            handles=patches,
            bbox_to_anchor=(1.05, 1),
            loc=2,
            borderaxespad=0.,
            fontsize='large'
        )


def show_mask(
    img,
    mask,
    img_id
):

    fig, (
        ax1,
        ax2
    ) = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12, 12)
    )

    patches = [
        mpatches.Patch(
            color=np.array(PALETTE[i]) / 255.,
            label=CLASSES[i]
        )
        for i in range(
            len(CLASSES)
        )
    ]

    mask = mask.astype(
        np.uint8
    )

    mask = Image.fromarray(
        mask
    ).convert(
        'P'
    )

    mask.putpalette(
        np.array(
            PALETTE,
            dtype=np.uint8
        )
    )

    mask = np.array(
        mask.convert('RGB')
    )

    ax1.imshow(
        img
    )

    ax1.set_title(
        'RS IMAGE '
        + str(img_id)
        + '.tif'
    )

    ax2.imshow(
        mask
    )

    ax2.set_title(
        'Mask '
        + str(img_id)
        + '.png'
    )

    ax2.legend(
        handles=patches,
        bbox_to_anchor=(1.05, 1),
        loc=2,
        borderaxespad=0.,
        fontsize='large'
    )
