from .transform import *

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import albumentations as albu
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


# =============================================================================
# LoveDA classes and labels
# =============================================================================
#
# Official raw mask values:
#   0 -> no-data / unlabeled
#   1 -> background
#   2 -> building
#   3 -> road
#   4 -> water
#   5 -> barren
#   6 -> forest
#   7 -> agriculture
#
# Model training labels:
#   raw 1..7 -> class indices 0..6
#   raw 0    -> ignore_index 7
# =============================================================================

CLASSES = (
    "background",
    "building",
    "road",
    "water",
    "barren",
    "forest",
    "agriculture",
)

NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = NUM_CLASSES
ignore_index = IGNORE_INDEX

# Seven semantic colors plus black for ignored/no-data pixels.
PALETTE = [
    [255, 255, 255],  # background
    [255, 0, 0],      # building
    [255, 255, 0],    # road
    [0, 0, 255],      # water
    [159, 129, 183],  # barren
    [0, 255, 0],      # forest
    [255, 195, 128],  # agriculture
    [0, 0, 0],        # ignore/no-data
]

palette = [
    component
    for color in PALETTE
    for component in color
]

ORIGIN_IMG_SIZE = (1024, 1024)
INPUT_IMG_SIZE = (512, 512)
TEST_IMG_SIZE = (1024, 1024)


def remap_loveda_mask(mask: np.ndarray) -> np.ndarray:
    """
    Remap official LoveDA labels to contiguous training labels.

    Raw:
        0      -> no-data
        1..7   -> seven semantic classes

    Remapped:
        0..6   -> seven semantic classes
        7      -> ignore_index

    Args:
        mask: H x W raw label array.

    Returns:
        H x W uint8 remapped label array.
    """
    if mask.ndim == 3:
        mask = mask[..., 0]

    mask = mask.astype(np.int64, copy=False)

    unique_values = np.unique(mask)
    invalid_values = unique_values[
        (unique_values < 0) | (unique_values > 7)
    ]

    if invalid_values.size > 0:
        raise ValueError(
            "LoveDA mask contains unexpected raw values: "
            f"{invalid_values.tolist()}"
        )

    remapped = np.full(
        mask.shape,
        fill_value=IGNORE_INDEX,
        dtype=np.uint8,
    )

    valid = (mask >= 1) & (mask <= 7)
    remapped[valid] = (
        mask[valid] - 1
    ).astype(np.uint8)

    return remapped


def get_training_transform():
    return albu.Compose(
        [
            albu.RandomRotate90(p=0.5),
            albu.Normalize(),
        ]
    )


def train_aug(img, mask):
    """
    Spatial training augmentation followed by normalization.

    The mask has already been remapped before this function is called, so:
        0..6 -> semantic classes
        7    -> ignored pixels
    """
    spatial_transform = Compose(
        [
            RandomHorizontalFlip(prob=0.5),
            RandomVerticalFlip(prob=0.5),
            RandomScale(
                scale_list=[
                    0.5,
                    0.75,
                    1.0,
                    1.25,
                    1.5,
                ],
                mode="value",
            ),
            SmartCropV1(
                crop_size=INPUT_IMG_SIZE[0],
                max_ratio=0.75,
                ignore_index=IGNORE_INDEX,
                nopad=False,
            ),
        ]
    )

    img, mask = spatial_transform(img, mask)

    img = np.asarray(img)
    mask = np.asarray(mask)

    transformed = get_training_transform()(
        image=img.copy(),
        mask=mask.copy(),
    )

    return transformed["image"], transformed["mask"]


def train_aug_gmt(img, mask):
    """
    GMTNet training augmentation.

    This follows the exact same spatial augmentation sequence as train_aug.
    RandomScale performs exactly one random scale draw and exposes that sampled
    value so the dataset can compute:

        effective_gsd = native_gsd / scale_factor
    """
    random_scale = RandomScale(
        scale_list=[
            0.5,
            0.75,
            1.0,
            1.25,
            1.5,
        ],
        mode="value",
    )

    spatial_transform = Compose(
        [
            RandomHorizontalFlip(prob=0.5),
            RandomVerticalFlip(prob=0.5),
            random_scale,
            SmartCropV1(
                crop_size=INPUT_IMG_SIZE[0],
                max_ratio=0.75,
                ignore_index=IGNORE_INDEX,
                nopad=False,
            ),
        ]
    )

    img, mask = spatial_transform(img, mask)

    scale_factor = float(
        random_scale.last_scale
    )

    img = np.asarray(img)
    mask = np.asarray(mask)

    transformed = get_training_transform()(
        image=img.copy(),
        mask=mask.copy(),
    )

    return (
        transformed["image"],
        transformed["mask"],
        scale_factor,
    )


def get_val_transform():
    return albu.Compose(
        [
            albu.Normalize(),
        ]
    )


def val_aug(img, mask):
    img = np.asarray(img)
    mask = np.asarray(mask)

    transformed = get_val_transform()(
        image=img.copy(),
        mask=mask.copy(),
    )

    return transformed["image"], transformed["mask"]


class LoveDADataset(Dataset):
    """
    LoveDA semantic-segmentation dataset supporting combined or separate
    Urban/Rural domains.

    Expected directory structure:

        data/LoveDA/
            Train/
                Urban/
                    images_png/
                    masks_png/
                Rural/
                    images_png/
                    masks_png/
            Val/
                Urban/
                    images_png/
                    masks_png/
                Rural/
                    images_png/
                    masks_png/

    Args:
        data_root:
            LoveDA root directory, normally ``data/LoveDA``.
        split:
            ``Train`` or ``Val``.
        domains:
            Any non-empty subset of ``("Urban", "Rural")``.
        mode:
            ``train``, ``val`` or ``test``.
        transform:
            Callable accepting a PIL image and PIL mask.
        mosaic_ratio:
            Probability of using four-image mosaic in training.
            Keep 0.0 for controlled architecture ablations.
        img_size:
            Native image size used by mosaic construction.
    """

    VALID_SPLITS = ("Train", "Val")
    VALID_DOMAINS = ("Urban", "Rural")
    VALID_MODES = ("train", "val", "test")

    def __init__(
        self,
        data_root: str = "data/LoveDA",
        split: str = "Val",
        domains: Sequence[str] = ("Urban", "Rural"),
        mode: str = "val",
        img_dir: str = "images_png",
        mask_dir: str = "masks_png",
        img_suffix: str = ".png",
        mask_suffix: str = ".png",
        transform=val_aug,
        mosaic_ratio: float = 0.0,
        img_size: Tuple[int, int] = ORIGIN_IMG_SIZE,
        native_gsd: Optional[float] = None,
    ):
        super().__init__()

        self.data_root = Path(data_root)
        self.split = str(split)
        self.domains = tuple(domains)
        self.mode = str(mode)
        self.img_dir = str(img_dir)
        self.mask_dir = str(mask_dir)
        self.img_suffix = str(img_suffix)
        self.mask_suffix = str(mask_suffix)
        self.transform = transform
        self.mosaic_ratio = float(mosaic_ratio)
        self.img_size = tuple(img_size)
        self.native_gsd = (
            None
            if native_gsd is None
            else float(native_gsd)
        )

        self._validate_arguments()

        self.samples = self._collect_samples()

        if len(self.samples) == 0:
            raise RuntimeError(
                "No LoveDA image/mask pairs were found for "
                f"split={self.split}, domains={self.domains}."
            )

        # Compatibility with existing inference scripts.
        self.img_ids = [
            sample["img_id"]
            for sample in self.samples
        ]

        domain_counts = {
            domain: sum(
                sample["domain"] == domain
                for sample in self.samples
            )
            for domain in self.domains
        }

        print(
            "[LoveDADataset] "
            f"split={self.split}, "
            f"mode={self.mode}, "
            f"domains={self.domains}, "
            f"samples={len(self.samples)}, "
            f"counts={domain_counts}"
        )

    def _validate_arguments(self):
        if self.split not in self.VALID_SPLITS:
            raise ValueError(
                f"split must be one of {self.VALID_SPLITS}, "
                f"received {self.split!r}."
            )

        if self.mode not in self.VALID_MODES:
            raise ValueError(
                f"mode must be one of {self.VALID_MODES}, "
                f"received {self.mode!r}."
            )

        if not self.domains:
            raise ValueError(
                "At least one LoveDA domain must be selected."
            )

        invalid_domains = (
            set(self.domains) - set(self.VALID_DOMAINS)
        )
        if invalid_domains:
            raise ValueError(
                "Unknown LoveDA domains: "
                f"{sorted(invalid_domains)}"
            )

        if not 0.0 <= self.mosaic_ratio <= 1.0:
            raise ValueError(
                "mosaic_ratio must be between 0 and 1."
            )

        if (
            self.native_gsd is not None
            and self.native_gsd <= 0.0
        ):
            raise ValueError(
                "native_gsd must be positive when provided."
            )

    def _collect_samples(self) -> List[Dict]:
        samples: List[Dict] = []

        for domain in self.domains:
            domain_root = (
                self.data_root
                / self.split
                / domain
            )
            image_root = domain_root / self.img_dir
            mask_root = domain_root / self.mask_dir

            if not image_root.is_dir():
                raise FileNotFoundError(
                    f"Image directory not found: {image_root}"
                )

            if not mask_root.is_dir():
                raise FileNotFoundError(
                    f"Mask directory not found: {mask_root}"
                )

            image_paths = {
                path.stem: path
                for path in image_root.glob(
                    f"*{self.img_suffix}"
                )
            }
            mask_paths = {
                path.stem: path
                for path in mask_root.glob(
                    f"*{self.mask_suffix}"
                )
            }

            image_stems = set(image_paths)
            mask_stems = set(mask_paths)

            missing_masks = sorted(
                image_stems - mask_stems
            )
            missing_images = sorted(
                mask_stems - image_stems
            )

            if missing_masks or missing_images:
                raise RuntimeError(
                    "Unmatched LoveDA files under "
                    f"{domain_root}. "
                    f"Missing masks: {missing_masks[:10]}; "
                    f"missing images: {missing_images[:10]}."
                )

            for stem in sorted(image_stems):
                samples.append(
                    {
                        # Domain prefix prevents Urban/Rural file-name
                        # collisions when predictions are saved.
                        "img_id": (
                            f"{domain.lower()}_{stem}"
                        ),
                        "stem": stem,
                        "domain": domain,
                        "image_path": image_paths[stem],
                        "mask_path": mask_paths[stem],
                    }
                )

        return samples

    def __len__(self):
        return len(self.samples)

    def _load_image_and_mask(self, index):
        sample = self.samples[index]

        image = Image.open(
            sample["image_path"]
        ).convert("RGB")

        raw_mask = np.asarray(
            Image.open(sample["mask_path"])
        )
        remapped_mask = remap_loveda_mask(raw_mask)

        mask = Image.fromarray(
            remapped_mask,
            mode="L",
        )

        return image, mask

    def __getitem__(self, index):
        use_mosaic = (
            self.mode == "train"
            and self.mosaic_ratio > 0.0
            and random.random() <= self.mosaic_ratio
        )

        if use_mosaic:
            image, mask = self._load_mosaic(index)
        else:
            image, mask = self._load_image_and_mask(
                index
            )

        scale_factor = 1.0

        if self.transform is not None:
            transformed = self.transform(
                image,
                mask,
            )

            if not isinstance(transformed, (tuple, list)):
                raise TypeError(
                    "LoveDA transform must return a tuple/list."
                )

            if len(transformed) == 2:
                image, mask = transformed

            elif len(transformed) == 3:
                image, mask, scale_factor = transformed
                scale_factor = float(scale_factor)

                if scale_factor <= 0.0:
                    raise ValueError(
                        "Augmentation scale factor must be positive."
                    )

            else:
                raise ValueError(
                    "LoveDA transform must return "
                    "(image, mask) or "
                    "(image, mask, scale_factor)."
                )

        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        image_tensor = (
            torch.from_numpy(image)
            .permute(2, 0, 1)
            .float()
        )
        mask_tensor = (
            torch.from_numpy(mask)
            .long()
        )

        sample = self.samples[index]

        batch_item = {
            "img_id": sample["img_id"],
            "domain": sample["domain"],
            "img": image_tensor,
            "gt_semantic_seg": mask_tensor,
        }

        if self.native_gsd is not None:
            effective_gsd = (
                self.native_gsd
                / scale_factor
            )

            batch_item["gsd"] = torch.tensor(
                effective_gsd,
                dtype=torch.float32,
            )

        return batch_item

    def _load_mosaic(self, index):
        indices = [index] + [
            random.randint(
                0,
                len(self.samples) - 1,
            )
            for _ in range(3)
        ]

        loaded_samples = [
            self._load_image_and_mask(sample_index)
            for sample_index in indices
        ]

        images = [
            np.asarray(image)
            for image, _ in loaded_samples
        ]
        masks = [
            np.asarray(mask)
            for _, mask in loaded_samples
        ]

        height, width = self.img_size

        offset_x = random.randint(
            width // 4,
            3 * width // 4,
        )
        offset_y = random.randint(
            height // 4,
            3 * height // 4,
        )

        crop_sizes = (
            (offset_x, offset_y),
            (width - offset_x, offset_y),
            (offset_x, height - offset_y),
            (width - offset_x, height - offset_y),
        )

        cropped_images = []
        cropped_masks = []

        for image, mask, crop_size in zip(
            images,
            masks,
            crop_sizes,
        ):
            crop_width, crop_height = crop_size

            cropped = albu.RandomCrop(
                width=crop_width,
                height=crop_height,
            )(
                image=image.copy(),
                mask=mask.copy(),
            )

            cropped_images.append(
                cropped["image"]
            )
            cropped_masks.append(
                cropped["mask"]
            )

        image_top = np.concatenate(
            [
                cropped_images[0],
                cropped_images[1],
            ],
            axis=1,
        )
        image_bottom = np.concatenate(
            [
                cropped_images[2],
                cropped_images[3],
            ],
            axis=1,
        )
        image = np.concatenate(
            [image_top, image_bottom],
            axis=0,
        )

        mask_top = np.concatenate(
            [
                cropped_masks[0],
                cropped_masks[1],
            ],
            axis=1,
        )
        mask_bottom = np.concatenate(
            [
                cropped_masks[2],
                cropped_masks[3],
            ],
            axis=1,
        )
        mask = np.concatenate(
            [mask_top, mask_bottom],
            axis=0,
        )

        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask).astype(
            np.uint8
        )

        return (
            Image.fromarray(image),
            Image.fromarray(mask, mode="L"),
        )


def build_loveda_train_dataset(
    data_root: str = "data/LoveDA",
    domains: Sequence[str] = ("Urban", "Rural"),
    mosaic_ratio: float = 0.0,
):
    return LoveDADataset(
        data_root=data_root,
        split="Train",
        domains=domains,
        mode="train",
        transform=train_aug,
        mosaic_ratio=mosaic_ratio,
    )


def build_loveda_val_dataset(
    data_root: str = "data/LoveDA",
    domains: Sequence[str] = ("Urban", "Rural"),
):
    return LoveDADataset(
        data_root=data_root,
        split="Val",
        domains=domains,
        mode="val",
        transform=val_aug,
        mosaic_ratio=0.0,
    )
