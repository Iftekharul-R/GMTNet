import os
# CRITICAL: Forces deterministic algorithms for matrix multiplications and convolutions
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import random
import ttach as tta
import multiprocessing.pool as mpp
import multiprocessing as mp
import time
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import your training architecture and configurations
from train_supervision import *


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    
    # Force cuDNN to utilize deterministic execution pathways
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def label2rgb(mask):
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    
    # Class-to-RGB mappings for the Potsdam dataset
    mask_rgb[np.all(mask_convert == 0, axis=0)] = [255, 255, 255] # Impervious Surfaces
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [255, 0, 0]     # Buildings
    mask_rgb[np.all(mask_convert == 2, axis=0)] = [255, 255, 0]   # Low Vegetation
    mask_rgb[np.all(mask_convert == 3, axis=0)] = [0, 255, 0]     # Trees
    mask_rgb[np.all(mask_convert == 4, axis=0)] = [0, 204, 255]   # Cars
    mask_rgb[np.all(mask_convert == 5, axis=0)] = [0, 0, 255]     # Clutter/Background
    return mask_rgb


def img_writer(inp):
    (mask, mask_id, rgb) = inp
    if rgb:
        mask_name_png = mask_id + '.png'
        mask_rgb = label2rgb(mask)
        cv2.imwrite(mask_name_png, mask_rgb)
    else:
        mask_png = mask.astype(np.uint8)
        mask_name_png = mask_id + '.png'
        cv2.imwrite(mask_name_png, mask_png)


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, required=True, help="Path to config")
    arg("-o", "--output_path", type=Path, help="Path where to save resulting masks.", required=True)
    arg("-t", "--tta", help="Test time augmentation.", default="None", choices=["None", "d4", "lr"])
    arg("--rgb", help="whether output rgb images", action='store_true')
    return parser.parse_args()


def main():
    args = get_args()
    seed_everything(42)

    config = py2cfg(args.config_path)
    args.output_path.mkdir(exist_ok=True, parents=True)

    # Note: Since save_top_k=3 is now enabled, check your weights folder after training 
    # to target the exact checkpoint file name (e.g., fstnet-r18-512-e105-v1.ckpt)
    checkpoint_file = config.test_weights_name + '.ckpt'
    checkpoint_path = os.path.join(config.weights_path, checkpoint_file)
    
    print(f"Loading checkpoint weights from: {checkpoint_path}")
    model = Supervision_Train.load_from_checkpoint(checkpoint_path, config=config)
    model.cuda()
    model.eval()
    
    evaluator = Evaluator(num_class=config.num_classes)
    evaluator.reset()
    
    # Test-Time Augmentation Setup
    if args.tta == "lr":
        print("Running inference with Low-Resolution / Flip TTA...")
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip()
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)
    elif args.tta == "d4":
        print("Running inference with D4 (Multi-scale + Flip) TTA...")
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
                tta.Scale(scales=[0.75, 1.0, 1.25, 1.5], interpolation='bicubic', align_corners=False)
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)
    else:
        print("Running baseline inference (TTA: None)...")
        transforms = tta.Compose([])
        model = tta.SegmentationTTAWrapper(model, transforms)

    test_dataset = config.test_dataset

    with torch.no_grad():
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
        )
        results = []
        for input_batch in tqdm(test_loader):
            raw_predictions = model(input_batch['img'].cuda())

            if isinstance(raw_predictions, dict):
                raw_predictions = raw_predictions["out"]

            image_ids = input_batch["img_id"]
            masks_true = input_batch['gt_semantic_seg']

            raw_predictions = nn.Softmax(dim=1)(raw_predictions)
            predictions = raw_predictions.argmax(dim=1)

            for i in range(raw_predictions.shape[0]):
                mask = predictions[i].cpu().numpy()
                evaluator.add_batch(
                    pre_image=mask,
                    gt_image=masks_true[i].cpu().numpy()
                )
                mask_name = image_ids[i]
                results.append((mask, str(args.output_path / mask_name), args.rgb))
                
    iou_per_class = evaluator.Intersection_over_Union()
    f1_per_class = evaluator.F1()
    OA = evaluator.OA()
    
    print("\n--- Per-Class Performance Metrics ---")
    for class_name, class_iou, class_f1 in zip(config.classes, iou_per_class, f1_per_class):
        print('F1_{}: {:.6f}, IOU_{}: {:.6f}'.format(class_name, class_f1, class_name, class_iou))
        
    print("\n--- Overall Test Summary Summary ---")
    print('F1: {:.6f}, mIOU: {:.6f}, OA: {:.6f}'.format(np.nanmean(f1_per_class[:-1]), np.nanmean(iou_per_class[:-1]), OA))
    print("------------------------------------")
    
    print("Starting background disk-writing threads for prediction masks...")
    t0 = time.time()
    mpp.Pool(processes=mp.cpu_count()).map(img_writer, results)
    t1 = time.time()
    print('Images writing complete. Elapsed time: {:.2f} s'.format(t1 - t0))


if __name__ == "__main__":
    # Matches the internal tensor calculation precision utilized during model training
    torch.set_float32_matmul_precision('high')
    main()
