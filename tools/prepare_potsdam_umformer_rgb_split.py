import argparse
import shutil
from pathlib import Path


TRAIN_IDS = [
    "2_11", "2_12",
    "3_10", "3_11", "3_12",
    "4_10", "4_11", "4_12",
    "5_10", "5_11", "5_12",
    "6_7", "6_8", "6_9", "6_10", "6_11", "6_12",
    "7_7", "7_8", "7_9", "7_11", "7_12"
]

VAL_IDS = ["2_10"]

TEST_IDS = [
    "2_13", "2_14",
    "3_13", "3_14",
    "4_13", "4_14", "4_15",
    "5_13", "5_14", "5_15",
    "6_13", "6_14", "6_15",
    "7_13"
]


def safe_link_or_copy(src: Path, dst: Path, copy_files: bool = False):
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    if copy_files:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def prepare_split(data_root: Path, split_name: str, ids, copy_files: bool = False):
    img_src_dir = data_root / "2_Ortho_RGB" / "2_Ortho_RGB"
    mask_src_dir = data_root / "5_Labels_all_noBoundary"

    out_img_dir = data_root / "raw_split" / split_name / "images"
    out_mask_dir = data_root / "raw_split" / split_name / "masks"

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nPreparing {split_name}: {len(ids)} tiles")

    for tile_id in ids:
        img_name = f"top_potsdam_{tile_id}_RGB.tif"
        mask_name = f"top_potsdam_{tile_id}_label_noBoundary.tif"

        img_src = img_src_dir / img_name
        mask_src = mask_src_dir / mask_name

        if not img_src.exists():
            raise FileNotFoundError(f"Missing image: {img_src}")

        if not mask_src.exists():
            raise FileNotFoundError(f"Missing mask: {mask_src}")

        safe_link_or_copy(img_src, out_img_dir / img_name, copy_files)
        safe_link_or_copy(mask_src, out_mask_dir / mask_name, copy_files)

        print(f"  {tile_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/potsdam")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of creating symlinks."
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)

    prepare_split(data_root, "train", TRAIN_IDS, args.copy)
    prepare_split(data_root, "val", VAL_IDS, args.copy)
    prepare_split(data_root, "test", TEST_IDS, args.copy)

    print("\nDone. Raw split created at:")
    print(data_root / "raw_split")


if __name__ == "__main__":
    main()
