import os
import os.path as osp
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import matplotlib.pyplot as plt
import albumentations as albu
from .transform import *
import matplotlib.patches as mpatches
from PIL import Image
import random

CLASSES = ('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter')
PALETTE = [[255, 255, 255], [0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 204, 0], [255, 0, 0]]

ORIGIN_IMG_SIZE = (1024, 1024)
INPUT_IMG_SIZE = (1024, 1024)
TEST_IMG_SIZE = (1024, 1024)


def get_training_transform():
    train_transform = [
        # albu.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.15),
        # albu.RandomRotate90(p=0.25),
        albu.Normalize()
    ]
    return albu.Compose(train_transform)


def train_aug(img, mask):
    crop_aug = Compose([RandomScale(scale_list=[0.75, 1.0, 1.25, 1.5], mode='value'),
                        SmartCropV1(crop_size=512, max_ratio=0.75, ignore_index=len(CLASSES), nopad=False)])
    img, mask = crop_aug(img, mask)
    img, mask = np.array(img), np.array(mask)
    aug = get_training_transform()(image=img.copy(), mask=mask.copy())
    img, mask = aug['image'], aug['mask']
    return img, mask


def train_aug_gmt(img, mask):
    """
    GMTNet-specific Potsdam training augmentation.

    Spatial/image augmentation is identical to train_aug(). The only additional
    operation is reading RandomScale.last_scale so the dataset can attach the
    physically correct effective GSD:

        g_effective = native_gsd / scale_factor

    Reading last_scale introduces no additional random draw.
    """
    scale_aug = RandomScale(
        scale_list=[0.75, 1.0, 1.25, 1.5],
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

    img, mask = crop_aug(img, mask)

    scale_factor = float(
        getattr(scale_aug, "last_scale", 1.0)
    )

    if scale_factor <= 0:
        raise RuntimeError(
            f"Invalid RandomScale factor: {scale_factor}"
        )

    img, mask = np.array(img), np.array(mask)

    aug = get_training_transform()(
        image=img.copy(),
        mask=mask.copy()
    )

    img, mask = aug['image'], aug['mask']

    return img, mask, scale_factor


def get_val_transform():
    val_transform = [
        albu.Normalize()
    ]
    return albu.Compose(val_transform)


def val_aug(img, mask):
    img, mask = np.array(img), np.array(mask)
    aug = get_val_transform()(image=img.copy(), mask=mask.copy())
    img, mask = aug['image'], aug['mask']
    return img, mask


class PotsdamDataset(Dataset):
    def __init__(self, data_root='data/potsdam/test', mode='val', img_dir='images_1024', mask_dir='masks_1024',
                 img_suffix='.tif', mask_suffix='.png', transform=val_aug, mosaic_ratio=0.0,
                 img_size=ORIGIN_IMG_SIZE, native_gsd=None):
        self.data_root = data_root
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.mode = mode
        self.mosaic_ratio = mosaic_ratio
        self.img_size = img_size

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
            img, mask = self.load_img_and_mask(index)
        else:
            img, mask = self.load_mosaic_img_and_mask(index)

        # Default for validation/test and ordinary two-output transforms.
        scale_factor = 1.0

        if self.transform:
            transformed = self.transform(img, mask)

            if (
                isinstance(transformed, (tuple, list))
                and len(transformed) == 3
            ):
                img, mask, scale_factor = transformed
            else:
                img, mask = transformed

        scale_factor = float(scale_factor)

        if scale_factor <= 0:
            raise RuntimeError(
                f"Invalid spatial scale factor: {scale_factor}"
            )

        img = torch.from_numpy(img).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).long()

        img_id = self.img_ids[index]

        results = dict(
            img_id=img_id,
            img=img,
            gt_semantic_seg=mask
        )

        # Config-gated GMT metadata. Existing UMFormer datasets do not pass
        # native_gsd and therefore retain their original output dictionary.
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
        return len(self.img_ids)

    def get_img_ids(self, data_root, img_dir, mask_dir):
        img_filename_list = os.listdir(osp.join(data_root, img_dir))
        mask_filename_list = os.listdir(osp.join(data_root, mask_dir))
        assert len(img_filename_list) == len(mask_filename_list)
        img_ids = [str(id.split('.')[0]) for id in mask_filename_list]
        return img_ids

    def load_img_and_mask(self, index):
        img_id = self.img_ids[index]
        img_name = osp.join(self.data_root, self.img_dir, img_id + self.img_suffix)
        mask_name = osp.join(self.data_root, self.mask_dir, img_id + self.mask_suffix)
        img = Image.open(img_name).convert('RGB')
        mask = Image.open(mask_name).convert('L')
        return img, mask

    def load_mosaic_img_and_mask(self, index):
        indexes = [index] + [random.randint(0, len(self.img_ids) - 1) for _ in range(3)]
        img_a, mask_a = self.load_img_and_mask(indexes[0])
        img_b, mask_b = self.load_img_and_mask(indexes[1])
        img_c, mask_c = self.load_img_and_mask(indexes[2])
        img_d, mask_d = self.load_img_and_mask(indexes[3])

        img_a, mask_a = np.array(img_a), np.array(mask_a)
        img_b, mask_b = np.array(img_b), np.array(mask_b)
        img_c, mask_c = np.array(img_c), np.array(mask_c)
        img_d, mask_d = np.array(img_d), np.array(mask_d)

        w = self.img_size[1]
        h = self.img_size[0]

        start_x = w // 4
        strat_y = h // 4
        # The coordinates of the splice center
        offset_x = random.randint(start_x, (w - start_x))
        offset_y = random.randint(strat_y, (h - strat_y))

        crop_size_a = (offset_x, offset_y)
        crop_size_b = (w - offset_x, offset_y)
        crop_size_c = (offset_x, h - offset_y)
        crop_size_d = (w - offset_x, h - offset_y)

        random_crop_a = albu.RandomCrop(width=crop_size_a[0], height=crop_size_a[1])
        random_crop_b = albu.RandomCrop(width=crop_size_b[0], height=crop_size_b[1])
        random_crop_c = albu.RandomCrop(width=crop_size_c[0], height=crop_size_c[1])
        random_crop_d = albu.RandomCrop(width=crop_size_d[0], height=crop_size_d[1])

        croped_a = random_crop_a(image=img_a.copy(), mask=mask_a.copy())
        croped_b = random_crop_b(image=img_b.copy(), mask=mask_b.copy())
        croped_c = random_crop_c(image=img_c.copy(), mask=mask_c.copy())
        croped_d = random_crop_d(image=img_d.copy(), mask=mask_d.copy())

        img_crop_a, mask_crop_a = croped_a['image'], croped_a['mask']
        img_crop_b, mask_crop_b = croped_b['image'], croped_b['mask']
        img_crop_c, mask_crop_c = croped_c['image'], croped_c['mask']
        img_crop_d, mask_crop_d = croped_d['image'], croped_d['mask']

        top = np.concatenate((img_crop_a, img_crop_b), axis=1)
        bottom = np.concatenate((img_crop_c, img_crop_d), axis=1)
        img = np.concatenate((top, bottom), axis=0)

        top_mask = np.concatenate((mask_crop_a, mask_crop_b), axis=1)
        bottom_mask = np.concatenate((mask_crop_c, mask_crop_d), axis=1)
        mask = np.concatenate((top_mask, bottom_mask), axis=0)
        mask = np.ascontiguousarray(mask)
        img = np.ascontiguousarray(img)

        img = Image.fromarray(img)
        mask = Image.fromarray(mask)

        return img, mask
