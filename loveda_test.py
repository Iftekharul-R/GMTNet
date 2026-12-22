import os

# Must be defined before importing torch for deterministic CUDA GEMM paths.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import ttach as tta
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from tools.cfg import py2cfg
from train_supervision import Supervision_Train


# =============================================================================
# Reproducibility
# =============================================================================

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# Ignore-aware evaluator
# =============================================================================

class LoveDAEvaluator:
    """
    Confusion-matrix evaluator for the seven valid LoveDA classes.

    Ground-truth values outside [0, num_classes - 1], including the remapped
    ignore index 7, are excluded automatically.
    """

    def __init__(self, num_classes: int):
        self.num_classes = int(num_classes)
        self.confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes),
            dtype=np.float64,
        )

    def reset(self) -> None:
        self.confusion_matrix[...] = 0.0

    def add_batch(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
    ) -> None:
        prediction = np.asarray(prediction).astype(np.int64, copy=False)
        target = np.asarray(target).astype(np.int64, copy=False)

        if prediction.shape != target.shape:
            raise ValueError(
                "Prediction and target shapes do not match: "
                f"{prediction.shape} versus {target.shape}."
            )

        valid = (
            (target >= 0)
            & (target < self.num_classes)
            & (prediction >= 0)
            & (prediction < self.num_classes)
        )

        encoded = self.num_classes * target[valid] + prediction[valid]

        histogram = np.bincount(
            encoded,
            minlength=self.num_classes ** 2,
        ).reshape(self.num_classes, self.num_classes)

        self.confusion_matrix += histogram

    def intersection_over_union(self) -> np.ndarray:
        matrix = self.confusion_matrix
        intersection = np.diag(matrix)
        union = matrix.sum(axis=1) + matrix.sum(axis=0) - intersection

        with np.errstate(divide="ignore", invalid="ignore"):
            iou = intersection / union

        iou[union == 0] = np.nan
        return iou

    def f1(self) -> np.ndarray:
        matrix = self.confusion_matrix
        true_positive = np.diag(matrix)
        denominator = matrix.sum(axis=1) + matrix.sum(axis=0)

        with np.errstate(divide="ignore", invalid="ignore"):
            score = 2.0 * true_positive / denominator

        score[denominator == 0] = np.nan
        return score

    def overall_accuracy(self) -> float:
        total = self.confusion_matrix.sum()
        if total == 0:
            return float("nan")

        return float(np.diag(self.confusion_matrix).sum() / total)


# =============================================================================
# Checkpoint resolution
# =============================================================================

def _safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _as_float(value) -> Optional[float]:
    if value is None:
        return None

    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        return float(value.detach().cpu().item())

    if isinstance(value, (float, int, np.number)):
        return float(value)

    return None


def _resolve_stored_checkpoint_path(
    stored_path: str,
    weights_directory: Path,
) -> Optional[Path]:
    if not stored_path:
        return None

    candidate = Path(stored_path)
    if candidate.is_file():
        return candidate

    candidate = weights_directory / candidate.name
    if candidate.is_file():
        return candidate

    return None


def _best_path_from_last_checkpoint(
    last_checkpoint: Path,
    weights_directory: Path,
    monitor_mode: str,
) -> Optional[Path]:
    """
    Recover the best top-k checkpoint from Lightning's ModelCheckpoint state.
    """
    checkpoint = _safe_torch_load(last_checkpoint)
    callbacks = checkpoint.get("callbacks", {})
    best_candidates = []

    for callback_state in callbacks.values():
        if not isinstance(callback_state, dict):
            continue

        best_model_path = callback_state.get("best_model_path")
        resolved_best_path = _resolve_stored_checkpoint_path(
            best_model_path,
            weights_directory,
        )
        best_model_score = _as_float(callback_state.get("best_model_score"))

        if resolved_best_path is not None:
            if best_model_score is None:
                return resolved_best_path
            best_candidates.append((best_model_score, resolved_best_path))

        best_k_models = callback_state.get("best_k_models", {})
        if isinstance(best_k_models, dict):
            for stored_path, stored_score in best_k_models.items():
                resolved_path = _resolve_stored_checkpoint_path(
                    stored_path,
                    weights_directory,
                )
                score = _as_float(stored_score)

                if resolved_path is not None and score is not None:
                    best_candidates.append((score, resolved_path))

    if not best_candidates:
        return None

    reverse = monitor_mode.lower() == "max"
    best_candidates.sort(key=lambda item: item[0], reverse=reverse)
    return best_candidates[0][1]


def _checkpoint_current_score(checkpoint_path: Path) -> Optional[float]:
    checkpoint = _safe_torch_load(checkpoint_path)
    callbacks = checkpoint.get("callbacks", {})

    for callback_state in callbacks.values():
        if not isinstance(callback_state, dict):
            continue

        score = _as_float(callback_state.get("current_score"))
        if score is not None:
            return score

    return None


def resolve_checkpoint(
    config,
    explicit_checkpoint: Optional[Path],
) -> Path:
    if explicit_checkpoint is not None:
        explicit_checkpoint = explicit_checkpoint.expanduser().resolve()

        if not explicit_checkpoint.is_file():
            raise FileNotFoundError(
                f"Requested checkpoint does not exist: {explicit_checkpoint}"
            )

        return explicit_checkpoint

    weights_directory = Path(config.weights_path).expanduser()

    if not weights_directory.is_dir():
        raise FileNotFoundError(
            f"Weights directory does not exist: {weights_directory}"
        )

    monitor_mode = str(getattr(config, "monitor_mode", "max")).lower()
    last_checkpoint = weights_directory / "last.ckpt"

    if last_checkpoint.is_file():
        best_path = _best_path_from_last_checkpoint(
            last_checkpoint,
            weights_directory,
            monitor_mode,
        )
        if best_path is not None:
            return best_path

    candidates = [
        path
        for path in weights_directory.glob("*.ckpt")
        if path.name != "last.ckpt"
    ]

    if not candidates:
        if last_checkpoint.is_file():
            return last_checkpoint

        raise FileNotFoundError(
            f"No .ckpt files were found under {weights_directory}."
        )

    scored_candidates = []

    for path in candidates:
        try:
            score = _checkpoint_current_score(path)
        except Exception as error:
            print(
                "[Checkpoint] Could not read score from "
                f"{path.name}: {error}"
            )
            score = None

        if score is not None:
            scored_candidates.append((score, path))

    if scored_candidates:
        reverse = monitor_mode == "max"
        scored_candidates.sort(key=lambda item: item[0], reverse=reverse)
        return scored_candidates[0][1]

    exact_name = weights_directory / f"{config.test_weights_name}.ckpt"
    if exact_name.is_file():
        print(
            "[Checkpoint] Metric metadata was unavailable; using the exact "
            "test_weights_name checkpoint."
        )
        return exact_name

    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)

    print(
        "[Checkpoint] Metric metadata was unavailable; using the most "
        "recently modified checkpoint."
    )
    return candidates[0]


# =============================================================================
# TTA and prediction utilities
# =============================================================================

def build_tta_model(model: torch.nn.Module, mode: str) -> torch.nn.Module:
    mode = mode.lower()

    if mode == "none":
        print("Running inference without test-time augmentation.")
        return model

    if mode == "lr":
        print("Running horizontal/vertical flip TTA.")
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
            ]
        )
    elif mode == "d4":
        print("Running standard D4 geometric TTA.")
        try:
            transforms = tta.aliases.d4_transform()
        except AttributeError:
            transforms = tta.Compose(
                [
                    tta.HorizontalFlip(),
                    tta.Rotate90(angles=[0, 90, 180, 270]),
                ]
            )
    else:
        raise ValueError(f"Unsupported TTA mode: {mode}")

    return tta.SegmentationTTAWrapper(
        model,
        transforms,
        merge_mode="mean",
    )


def extract_logits(prediction):
    if isinstance(prediction, dict):
        if "out" not in prediction:
            raise KeyError("Model returned a dictionary without an 'out' key.")
        return prediction["out"]

    if isinstance(prediction, (tuple, list)):
        return prediction[0]

    return prediction


def get_palette(config) -> np.ndarray:
    palette = getattr(config, "PALETTE", None)

    if palette is None:
        palette = [
            [255, 255, 255],
            [255, 0, 0],
            [255, 255, 0],
            [0, 0, 255],
            [159, 129, 183],
            [0, 255, 0],
            [255, 195, 128],
        ]

    # The dataset palette may include an eighth black entry for ignored pixels.
    palette = np.asarray(palette[: config.num_classes], dtype=np.uint8)

    if palette.shape != (config.num_classes, 3):
        raise ValueError(
            "Palette must have shape "
            f"({config.num_classes}, 3), received {palette.shape}."
        )

    return palette


def save_prediction(
    prediction: np.ndarray,
    image_id: str,
    output_directory: Path,
    rgb: bool,
    official_labels: bool,
    palette: np.ndarray,
) -> None:
    output_path = output_directory / f"{image_id}.png"

    if rgb:
        rgb_mask = palette[prediction]
        Image.fromarray(rgb_mask, mode="RGB").save(output_path)
        return

    output_mask = prediction.astype(np.uint8, copy=False)

    if official_labels:
        # Convert training labels 0..6 back to official LoveDA labels 1..7.
        output_mask = output_mask + 1

    Image.fromarray(output_mask, mode="L").save(output_path)


# =============================================================================
# Metric reporting
# =============================================================================

def summarize_evaluator(evaluator: LoveDAEvaluator, class_names) -> Dict:
    iou_per_class = evaluator.intersection_over_union()
    f1_per_class = evaluator.f1()
    overall_accuracy = evaluator.overall_accuracy()

    # All seven entries are valid classes. Ignore index 7 is not part of the
    # confusion matrix, so nothing is removed from the mean.
    mean_iou = float(np.nanmean(iou_per_class))
    mean_f1 = float(np.nanmean(f1_per_class))

    per_class = {}
    for class_name, iou, f1_score in zip(
        class_names,
        iou_per_class,
        f1_per_class,
    ):
        per_class[class_name] = {
            "IoU": None if np.isnan(iou) else float(iou),
            "F1": None if np.isnan(f1_score) else float(f1_score),
        }

    return {
        "mIoU": mean_iou,
        "mF1": mean_f1,
        "OA": overall_accuracy,
        "per_class": per_class,
        "confusion_matrix": evaluator.confusion_matrix.tolist(),
    }


def print_summary(title: str, summary: Dict) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print("\nPer-class metrics:")

    for class_name, metrics in summary["per_class"].items():
        iou = metrics["IoU"]
        f1_score = metrics["F1"]

        iou_text = "nan" if iou is None else f"{iou:.6f}"
        f1_text = "nan" if f1_score is None else f"{f1_score:.6f}"

        print(
            f"F1_{class_name}: {f1_text}, "
            f"IoU_{class_name}: {iou_text}"
        )

    print("\nOverall metrics:")
    print(
        f"mF1: {summary['mF1']:.6f}, "
        f"mIoU: {summary['mIoU']:.6f}, "
        f"OA: {summary['OA']:.6f}"
    )


# =============================================================================
# Arguments
# =============================================================================

def get_args():
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate GMTNet on the labelled LoveDA validation split.'
        )
    )

    parser.add_argument(
        "-c",
        "--config_path",
        type=Path,
        required=True,
        help="Path to the LoveDA model config.",
    )
    parser.add_argument(
        "-o",
        "--output_path",
        type=Path,
        required=True,
        help="Directory used for prediction masks and metrics.json.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Explicit checkpoint path. When omitted, the script recovers the "
            "best top-k checkpoint from Lightning metadata."
        ),
    )
    parser.add_argument(
        "-t",
        "--tta",
        default="None",
        choices=["None", "none", "lr", "d4"],
        help="Test-time augmentation mode.",
    )
    parser.add_argument(
        "--domain",
        default="combined",
        choices=["combined", "urban", "rural"],
        help="Evaluate combined, Urban-only, or Rural-only validation data.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker count.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--rgb",
        action="store_true",
        help="Save colorized prediction masks.",
    )
    parser.add_argument(
        "--official-labels",
        action="store_true",
        help=(
            "For grayscale output, save official labels 1..7 instead of "
            "training labels 0..6."
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Evaluate metrics without saving prediction masks.",
    )

    return parser.parse_args()


def choose_device(requested_device: str) -> torch.device:
    if requested_device == "cpu":
        return torch.device("cpu")

    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def choose_dataset(config, domain: str):
    if domain == "combined":
        return config.test_dataset

    attribute = "urban_val_dataset" if domain == "urban" else "rural_val_dataset"

    if not hasattr(config, attribute):
        raise AttributeError(f"The config does not define {attribute}.")

    return getattr(config, attribute)


# =============================================================================
# Main evaluation
# =============================================================================

def main():
    args = get_args()
    seed_everything(args.seed)

    config = py2cfg(args.config_path)
    args.output_path.mkdir(exist_ok=True, parents=True)

    checkpoint_path = resolve_checkpoint(config, args.checkpoint)
    print(f"Loading checkpoint: {checkpoint_path}")

    device = choose_device(args.device)
    print(f"Using device: {device}")

    lightning_model = Supervision_Train.load_from_checkpoint(
        checkpoint_path,
        config=config,
        map_location="cpu",
    )
    lightning_model.to(device)
    lightning_model.eval()

    inference_model = build_tta_model(lightning_model, args.tta)
    inference_model.to(device)
    inference_model.eval()

    dataset = choose_dataset(config, args.domain)

    print(f"Evaluation domain: {args.domain}")
    print(f"Number of evaluation samples: {len(dataset)}")

    test_loader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        shuffle=False,
        drop_last=False,
    )

    combined_evaluator = LoveDAEvaluator(num_classes=config.num_classes)
    domain_evaluators = {
        "urban": LoveDAEvaluator(num_classes=config.num_classes),
        "rural": LoveDAEvaluator(num_classes=config.num_classes),
    }
    domain_counts = {"urban": 0, "rural": 0}

    palette = get_palette(config)

    total_images = 0
    model_seconds = 0.0

    with torch.inference_mode():
        progress = tqdm(test_loader, desc="LoveDA inference")

        for batch in progress:
            images = batch["img"].to(device, non_blocking=True)
            targets = batch["gt_semantic_seg"]

            if device.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            raw_prediction = inference_model(images)
            logits = extract_logits(raw_prediction)
            predictions = logits.argmax(dim=1)

            if device.type == "cuda":
                torch.cuda.synchronize()

            model_seconds += time.perf_counter() - start_time

            predictions_np = predictions.detach().cpu().numpy()
            targets_np = targets.numpy()

            image_ids = list(batch["img_id"])
            domains = batch.get("domain", None)

            if domains is None:
                domains = ["unknown"] * len(image_ids)
            else:
                domains = list(domains)

            for index in range(predictions_np.shape[0]):
                prediction = predictions_np[index]
                target = targets_np[index]

                combined_evaluator.add_batch(
                    prediction=prediction,
                    target=target,
                )

                domain_name = str(domains[index]).lower()

                if domain_name in domain_evaluators:
                    domain_evaluators[domain_name].add_batch(
                        prediction=prediction,
                        target=target,
                    )
                    domain_counts[domain_name] += 1

                if not args.no_save:
                    save_prediction(
                        prediction=prediction,
                        image_id=str(image_ids[index]),
                        output_directory=args.output_path,
                        rgb=args.rgb,
                        official_labels=args.official_labels,
                        palette=palette,
                    )

                total_images += 1

            if model_seconds > 0:
                progress.set_postfix(
                    model_fps=total_images / model_seconds
                )

    combined_summary = summarize_evaluator(
        combined_evaluator,
        config.classes,
    )
    print_summary(
        f"LoveDA {args.domain.capitalize()} Results",
        combined_summary,
    )

    all_summaries = {args.domain: combined_summary}

    if args.domain == "combined":
        for domain_name in ("urban", "rural"):
            if domain_counts[domain_name] == 0:
                continue

            domain_summary = summarize_evaluator(
                domain_evaluators[domain_name],
                config.classes,
            )
            print_summary(
                f"LoveDA {domain_name.capitalize()} Results",
                domain_summary,
            )
            all_summaries[domain_name] = domain_summary

    fps = total_images / model_seconds if model_seconds > 0 else float("nan")

    report = {
        "config_path": str(args.config_path),
        "checkpoint_path": str(checkpoint_path),
        "domain": args.domain,
        "tta": args.tta,
        "num_images": total_images,
        "model_seconds": model_seconds,
        "model_fps": fps,
        "classes": list(config.classes),
        "ignore_index": int(
            getattr(config, "ignore_index", config.num_classes)
        ),
        "results": all_summaries,
    }

    metrics_path = args.output_path / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2))

    print("\n" + "-" * 78)
    print(f"Evaluated images: {total_images}")
    print(f"Model-only inference time: {model_seconds:.2f} seconds")
    print(f"Model throughput: {fps:.2f} images/second")
    print(f"Metrics saved to: {metrics_path}")

    if args.no_save:
        print("Prediction-mask saving was disabled.")
    else:
        print(f"Prediction masks saved under: {args.output_path}")

    print("-" * 78)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()
