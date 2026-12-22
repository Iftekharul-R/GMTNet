import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import inspect
import random
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_only

from tools.cfg import py2cfg
from tools.metric import Evaluator


def setup_strict_determinism(seed: int = 42) -> None:
    pl.seed_everything(seed, workers=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config_path",
        type=Path,
        help="Path to the config.",
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.net = config.net
        self.loss = config.loss

        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)

    def forward(self, x):
        prediction = self.net(x)

        if isinstance(prediction, dict):
            return prediction["out"]

        return prediction

    def _forward_batch(self, img, batch):
        """
        Backward-compatible model invocation.

        Standard models keep the original self.net(img) path.
        Models whose config explicitly enables GSD metadata receive the
        per-sample effective GSD tensor from the dataset.
        """
        if getattr(
            self.config,
            "use_gsd_metadata",
            False,
        ):
            if "gsd" not in batch:
                raise KeyError(
                    "use_gsd_metadata=True but batch "
                    "does not contain 'gsd'."
                )

            return self.net(
                img,
                gsd=batch["gsd"],
            )

        return self.net(img)

    def _split_prediction(self, prediction):
        if isinstance(prediction, dict):
            seg_logits = prediction["out"]
            aux_losses = {
                "flow_loss": prediction.get("flow_loss", 0.0),
                "freq_loss": prediction.get("freq_loss", 0.0),
                "topo_loss": prediction.get("topo_loss", 0.0),
            }
            return seg_logits, aux_losses

        if isinstance(prediction, (tuple, list)):
            return prediction[0], {}

        return prediction, {}

    def _get_aux_weight_scale(self):
        warmup_epochs = getattr(
            self.config,
            "aux_warmup_epochs",
            20,
        )

        if warmup_epochs <= 0:
            return 1.0

        return min(
            1.0,
            float(self.current_epoch + 1) / float(warmup_epochs),
        )

    def _compute_total_loss(self, prediction, mask):
        seg_logits, aux_losses = self._split_prediction(prediction)
        seg_loss = self.loss(seg_logits, mask)

        warmup_scale = self._get_aux_weight_scale()

        flow_w = (
            getattr(self.config, "flow_loss_weight", 0.0)
            * warmup_scale
        )
        freq_w = (
            getattr(self.config, "freq_loss_weight", 0.0)
            * warmup_scale
        )
        topo_w = (
            getattr(self.config, "topo_loss_weight", 0.0)
            * warmup_scale
        )

        flow_loss = aux_losses.get("flow_loss", 0.0)
        freq_loss = aux_losses.get("freq_loss", 0.0)
        topo_loss = aux_losses.get("topo_loss", 0.0)

        total_loss = (
            seg_loss
            + flow_w * flow_loss
            + freq_w * freq_loss
            + topo_w * topo_loss
        )

        return (
            total_loss,
            seg_logits,
            seg_loss,
            flow_loss,
            freq_loss,
            topo_loss,
            warmup_scale,
        )

    @staticmethod
    def _prediction_mask(seg_logits):
        return torch.argmax(seg_logits, dim=1)

    def training_step(self, batch, batch_idx):
        img = batch["img"]
        mask = batch["gt_semantic_seg"]

        prediction = self._forward_batch(img, batch)

        (
            loss,
            seg_logits,
            seg_loss,
            flow_loss,
            freq_loss,
            topo_loss,
            warmup_scale,
        ) = self._compute_total_loss(prediction, mask)

        pre_mask = self._prediction_mask(seg_logits)

        for index in range(mask.shape[0]):
            self.metrics_train.add_batch(
                mask[index].detach().cpu().numpy(),
                pre_mask[index].detach().cpu().numpy(),
            )

        self.log(
            "train_loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train_seg_loss",
            seg_loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "aux_warmup_scale",
            warmup_scale,
            prog_bar=False,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )

        if isinstance(flow_loss, torch.Tensor):
            self.log(
                "train_flow_loss",
                flow_loss,
                prog_bar=False,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
        if isinstance(freq_loss, torch.Tensor):
            self.log(
                "train_freq_loss",
                freq_loss,
                prog_bar=False,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )
        if isinstance(topo_loss, torch.Tensor):
            self.log(
                "train_topo_loss",
                topo_loss,
                prog_bar=False,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )

        return {"loss": loss}

    def _exclude_background(self):
        return any(
            key in self.config.log_name
            for key in [
                "vaihingen",
                "seaspace",
                "potsdam",
                "whubuilding",
                "massbuilding",
                "cropland",
            ]
        )

    def on_train_epoch_end(self):
        iou_per_class = self.metrics_train.Intersection_over_Union()
        f1_per_class = self.metrics_train.F1()

        if self._exclude_background():
            mIoU = np.nanmean(iou_per_class[:-1])
            F1 = np.nanmean(f1_per_class[:-1])
        else:
            mIoU = np.nanmean(iou_per_class)
            F1 = np.nanmean(f1_per_class)

        OA = np.nanmean(self.metrics_train.OA())

        self._print_epoch_metrics(
            "train",
            mIoU,
            F1,
            OA,
            iou_per_class,
        )

        self.metrics_train.reset()

        self.log_dict(
            {
                "train_mIoU": mIoU,
                "train_F1": F1,
                "train_OA": OA,
            },
            prog_bar=True,
            sync_dist=True,
        )

    def validation_step(self, batch, batch_idx):
        img = batch["img"]
        mask = batch["gt_semantic_seg"]

        prediction = self._forward_batch(img, batch)

        (
            loss_val,
            seg_logits,
            seg_loss,
            flow_loss,
            freq_loss,
            topo_loss,
            _,
        ) = self._compute_total_loss(prediction, mask)

        pre_mask = self._prediction_mask(seg_logits)

        for index in range(mask.shape[0]):
            self.metrics_val.add_batch(
                mask[index].detach().cpu().numpy(),
                pre_mask[index].detach().cpu().numpy(),
            )

        self.log(
            "val_loss",
            loss_val,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "val_seg_loss",
            seg_loss,
            prog_bar=False,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

        if isinstance(flow_loss, torch.Tensor):
            self.log(
                "val_flow_loss",
                flow_loss,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        if isinstance(freq_loss, torch.Tensor):
            self.log(
                "val_freq_loss",
                freq_loss,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        if isinstance(topo_loss, torch.Tensor):
            self.log(
                "val_topo_loss",
                topo_loss,
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

        return {"loss_val": loss_val}

    def on_validation_epoch_end(self):
        iou_per_class = self.metrics_val.Intersection_over_Union()
        f1_per_class = self.metrics_val.F1()

        if self._exclude_background():
            mIoU = np.nanmean(iou_per_class[:-1])
            F1 = np.nanmean(f1_per_class[:-1])
        else:
            mIoU = np.nanmean(iou_per_class)
            F1 = np.nanmean(f1_per_class)

        OA = np.nanmean(self.metrics_val.OA())

        self._print_epoch_metrics(
            "val",
            mIoU,
            F1,
            OA,
            iou_per_class,
        )

        self.metrics_val.reset()

        self.log_dict(
            {
                "val_mIoU": mIoU,
                "val_F1": F1,
                "val_OA": OA,
            },
            prog_bar=True,
            sync_dist=True,
        )

    @rank_zero_only
    def _print_epoch_metrics(
        self,
        stage,
        mIoU,
        F1,
        OA,
        iou_per_class,
    ):
        print(
            f"{stage}:",
            {
                "mIoU": mIoU,
                "F1": F1,
                "OA": OA,
            },
        )

        print(
            {
                class_name: iou
                for class_name, iou in zip(
                    self.config.classes,
                    iou_per_class,
                )
            }
        )

        # Make the one learned RSC control parameter visible in every epoch.
        head = getattr(
            getattr(self.net, "decoder", None),
            "finalconv",
            None,
        )
        if (
            head is not None
            and hasattr(head, "semantic_evidence_threshold")
        ):
            threshold = float(
                head.semantic_evidence_threshold.detach().cpu()
            )
            gate_temperature = float(
                head.gate_temperature().detach().cpu()
            )
            print(
                "RSC head:",
                {
                    "semantic_evidence_threshold": threshold,
                    "gate_temperature": gate_temperature,
                },
            )

    def configure_optimizers(self):
        return [self.config.optimizer], [self.config.lr_scheduler]

    def train_dataloader(self):
        return self.config.train_loader

    def val_dataloader(self):
        return self.config.val_loader


def _build_checkpoint_callback(config) -> ModelCheckpoint:
    signature = inspect.signature(ModelCheckpoint)
    if "enable_version_counter" not in signature.parameters:
        raise RuntimeError(
            "This experiment requires a PyTorch Lightning version whose "
            "ModelCheckpoint supports enable_version_counter=False. "
            "This prevents -v1/-v2 checkpoint files."
        )

    checkpoint_filename = getattr(
        config,
        "checkpoint_filename",
        config.weights_name,
    )

    return ModelCheckpoint(
        save_top_k=3,
        monitor=config.monitor,
        save_last=False,
        mode=config.monitor_mode,
        dirpath=config.weights_path,
        filename=checkpoint_filename,
        auto_insert_metric_name=False,
        enable_version_counter=True,
    )


def _guard_checkpoint_directory(config) -> None:
    weights_path = Path(config.weights_path)
    checkpoint_filename = getattr(
        config,
        "checkpoint_filename",
        config.weights_name,
    )
    expected_checkpoint = (
        weights_path / f"{checkpoint_filename}.ckpt"
    )

    allow_existing = getattr(
        config,
        "allow_existing_checkpoint",
        True,
    )
    is_resuming = bool(config.resume_ckpt_path)

    if (
        expected_checkpoint.exists()
        and not allow_existing
        and not is_resuming
    ):
        raise FileExistsError(
            "Refusing to overwrite an existing controlled-experiment "
            f"checkpoint:\n{expected_checkpoint}\n"
            "Delete the experiment directory or choose a new "
            "weights_name before starting a new run."
        )

    weights_path.mkdir(parents=True, exist_ok=True)


def main():
    args = get_args()
    config = py2cfg(args.config_path)

    setup_strict_determinism(args.seed)
    _guard_checkpoint_directory(config)

    checkpoint_callback = _build_checkpoint_callback(config)

    logger = CSVLogger(
        "lightning_logs",
        name=config.log_name,
    )

    model = Supervision_Train(config)

    if config.pretrained_ckpt_path:
        model = Supervision_Train.load_from_checkpoint(
            config.pretrained_ckpt_path,
            config=config,
        )

    number_of_gpus = torch.cuda.device_count()
    strategy = (
        "auto"
        if number_of_gpus <= 1
        else "ddp_find_unused_parameters_false"
    )

    trainer = pl.Trainer(
        devices=config.gpus,
        max_epochs=config.max_epoch,
        accelerator="auto",
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        callbacks=[checkpoint_callback],
        strategy=strategy,
        logger=logger,
        deterministic=False,
        precision=getattr(config, "precision", "32-true"),
    )

    trainer.fit(
        model=model,
        ckpt_path=config.resume_ckpt_path,
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()

