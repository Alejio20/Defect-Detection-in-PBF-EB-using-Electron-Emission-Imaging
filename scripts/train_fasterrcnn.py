#!/usr/bin/env python
"""Train a Faster R-CNN defect detector on the uploaded COCO dataset.

What this script does
---------------------
1. Loads the YAML configuration (default: ``configs/fasterrcnn.yaml``) and
   seeds Python / NumPy / PyTorch for reproducibility.
2. Builds train / valid / test dataloaders from
   :class:`pbfeb_defect_detection.coco_dataset.PbfEbCocoDataset`, optionally
   using an image-level weighted sampler to boost the minority class.
3. Constructs the Faster R-CNN ResNet50 FPN V2 backbone (with a V1 fallback)
   and replaces the box predictor for the project's class count.
4. Builds the optimizer and learning-rate scheduler from the config.  All
   YOLO-style optimizer choices (``SGD``, ``Adam``, ``AdamW``, ``Adamax``,
   ``NAdam``, ``RAdam``, ``RMSProp``, ``MuSGD``, ``auto``) and schedulers
   (``step``, ``linear``, ``cosine``, ``auto``, ``none``) are supported.
5. Runs the training loop with optional automatic mixed precision, gradient
   clipping, COCO validation, model-selection by validation ``mAP50``, and
   early stopping.
6. Saves ``best_model.pth`` / ``last_model.pth`` checkpoints, an epoch-level
   ``training_history.csv``, standalone training charts, and a final
   ``test_metrics.json`` with full evaluation plots.

Required arguments
------------------
``--coco-root``     Root directory of the extracted COCO dataset.
``--output-dir``    Folder that will receive the ``training/`` sub-folder.

Optional arguments
------------------
``--config``        Override the default YAML config.
``--device``        Override the device (default: ``cuda`` if available).

Example
-------
    python scripts/train_fasterrcnn.py \
        --coco-root /path/to/pbfeb_coco \
        --config configs/fasterrcnn.yaml \
        --output-dir result/fasterrcnn
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

# Allow direct execution via `python scripts/...` without requiring an editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pbfeb_defect_detection.coco_dataset import PbfEbCocoDataset
from pbfeb_defect_detection.fasterrcnn_engine import (
    collate_fn,
    compute_confusion_matrix,
    compute_curve_data,
    evaluate_coco,
    evaluate_losses,
    save_checkpoint,
    save_metrics_csv,
    save_training_curves,
    train_one_epoch,
)
from pbfeb_defect_detection.fasterrcnn_model import build_fasterrcnn_model
from pbfeb_defect_detection.utils import dump_json, ensure_dir, load_yaml, resolve_working_path, set_seed
from pbfeb_defect_detection.visualization import save_fasterrcnn_evaluation_plots


class EpochLRScheduler:
    """Epoch-level scheduler with optional warmup and YOLO-style decay modes."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler_name: str,
        total_epochs: int,
        warmup_epochs: float = 0.0,
        warmup_start_factor: float = 0.1,
        final_lr_ratio: float = 0.01,
        step_size: int = 12,
        gamma: float = 0.1,
    ) -> None:
        if warmup_start_factor <= 0.0 or warmup_start_factor > 1.0:
            raise ValueError("training.warmup_start_factor must be in the interval (0, 1].")
        if final_lr_ratio < 0.0:
            raise ValueError("training.lrf must be greater than or equal to 0.0.")

        self.optimizer = optimizer
        self.scheduler_name = scheduler_name
        self.total_epochs = max(int(total_epochs), 1)
        # The training loop updates the scheduler once per epoch, so warmup is
        # rounded up to the next full epoch whenever it is enabled.
        self.warmup_epochs = max(0, math.ceil(float(warmup_epochs)))
        self.warmup_start_factor = float(warmup_start_factor)
        self.final_lr_ratio = float(final_lr_ratio)
        self.step_size = max(int(step_size), 1)
        self.gamma = float(gamma)
        self.base_lrs = [float(group["lr"]) for group in self.optimizer.param_groups]
        self.epoch_index = 0
        self._apply_lr(self.epoch_index)

    def _warmup_factor(self, epoch_index: int) -> float:
        if self.warmup_epochs <= 0 or epoch_index >= self.warmup_epochs:
            return 1.0
        if self.warmup_epochs == 1:
            return self.warmup_start_factor
        progress = epoch_index / (self.warmup_epochs - 1)
        return self.warmup_start_factor + (1.0 - self.warmup_start_factor) * progress

    def _main_schedule_factor(self, epoch_index: int) -> float:
        if epoch_index < self.warmup_epochs:
            return self._warmup_factor(epoch_index)

        schedule_epoch = epoch_index - self.warmup_epochs
        schedule_epochs = max(self.total_epochs - self.warmup_epochs, 1)

        if self.scheduler_name == "none":
            return 1.0
        if self.scheduler_name == "step":
            return self.gamma ** (schedule_epoch // self.step_size)

        if schedule_epochs == 1:
            progress = 0.0
        else:
            progress = min(schedule_epoch / (schedule_epochs - 1), 1.0)

        if self.scheduler_name == "linear":
            return 1.0 + (self.final_lr_ratio - 1.0) * progress
        if self.scheduler_name == "cosine":
            cosine_term = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.final_lr_ratio + (1.0 - self.final_lr_ratio) * cosine_term

        raise ValueError(f"Unsupported scheduler mode: {self.scheduler_name}")

    def _apply_lr(self, epoch_index: int) -> None:
        factor = self._main_schedule_factor(epoch_index)
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * factor

    def step(self) -> None:
        self.epoch_index += 1
        self._apply_lr(self.epoch_index)

    def state_dict(self) -> dict[str, object]:
        return {
            "scheduler_name": self.scheduler_name,
            "total_epochs": self.total_epochs,
            "warmup_epochs": self.warmup_epochs,
            "warmup_start_factor": self.warmup_start_factor,
            "final_lr_ratio": self.final_lr_ratio,
            "step_size": self.step_size,
            "gamma": self.gamma,
            "base_lrs": self.base_lrs,
            "epoch_index": self.epoch_index,
        }

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        self.scheduler_name = str(state_dict["scheduler_name"])
        self.total_epochs = int(state_dict["total_epochs"])
        self.warmup_epochs = int(state_dict["warmup_epochs"])
        self.warmup_start_factor = float(state_dict["warmup_start_factor"])
        self.final_lr_ratio = float(state_dict["final_lr_ratio"])
        self.step_size = int(state_dict["step_size"])
        self.gamma = float(state_dict["gamma"])
        self.base_lrs = [float(value) for value in state_dict["base_lrs"]]
        self.epoch_index = int(state_dict["epoch_index"])
        self._apply_lr(self.epoch_index)


def parse_args() -> argparse.Namespace:
    """Build CLI arguments for Faster R-CNN training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coco-root",
        type=Path,
        required=True,
        help="Extracted COCO dataset root containing train/, valid/, and test/ subfolders.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "fasterrcnn.yaml",
        help="Path to the YAML config used for training (default: configs/fasterrcnn.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Common run root. A 'training/' subfolder is created underneath.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on: 'cuda', 'cpu', or a CUDA index like '0'.",
    )
    return parser.parse_args()


def build_optimizer(model: torch.nn.Module, train_cfg: dict[str, object]) -> tuple[torch.optim.Optimizer, str]:
    """Build a PyTorch optimizer from the Faster R-CNN training config."""
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_name = str(train_cfg.get("optimizer", "SGD")).strip()
    optimizer_key = optimizer_name.lower()
    learning_rate = float(train_cfg.get("learning_rate", train_cfg.get("lr0", 0.005)))
    momentum = float(train_cfg.get("momentum", 0.9))
    weight_decay = float(train_cfg.get("weight_decay", 0.0005))
    beta1 = float(train_cfg.get("beta1", momentum))
    beta2 = float(train_cfg.get("beta2", 0.999))
    eps = float(train_cfg.get("eps", 1e-8))
    nesterov = bool(train_cfg.get("nesterov", False))
    rmsprop_alpha = float(train_cfg.get("rmsprop_alpha", 0.99))
    resolved_name = optimizer_name

    if optimizer_key == "auto":
        optimizer_key = "sgd"
        resolved_name = "SGD (auto)"
    elif optimizer_key == "musgd":
        optimizer_key = "sgd"
        resolved_name = "MuSGD (mapped to SGD)"

    if optimizer_key == "sgd":
        optimizer = torch.optim.SGD(
            params=params,
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
    elif optimizer_key == "adam":
        optimizer = torch.optim.Adam(
            params=params,
            lr=learning_rate,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=weight_decay,
        )
    elif optimizer_key == "adamw":
        optimizer = torch.optim.AdamW(
            params=params,
            lr=learning_rate,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=weight_decay,
        )
    elif optimizer_key == "adamax":
        optimizer = torch.optim.Adamax(
            params=params,
            lr=learning_rate,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=weight_decay,
        )
    elif optimizer_key == "nadam":
        optimizer = torch.optim.NAdam(
            params=params,
            lr=learning_rate,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=weight_decay,
        )
    elif optimizer_key == "radam":
        optimizer = torch.optim.RAdam(
            params=params,
            lr=learning_rate,
            betas=(beta1, beta2),
            eps=eps,
            weight_decay=weight_decay,
        )
    elif optimizer_key == "rmsprop":
        optimizer = torch.optim.RMSprop(
            params=params,
            lr=learning_rate,
            momentum=momentum,
            alpha=rmsprop_alpha,
            eps=eps,
            weight_decay=weight_decay,
        )
        resolved_name = "RMSProp"
    else:
        raise ValueError(
            "Unsupported Faster R-CNN optimizer "
            f"{optimizer_name!r}. Choose from: auto, SGD, Adam, AdamW, Adamax, NAdam, RAdam, RMSProp, MuSGD."
        )

    return optimizer, resolved_name


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    train_cfg: dict[str, object],
    total_epochs: int,
) -> tuple[EpochLRScheduler, str]:
    """Build an epoch-level LR scheduler from the Faster R-CNN training config."""
    scheduler_name = str(train_cfg.get("scheduler", "step")).strip()
    scheduler_key = scheduler_name.lower()
    resolved_name = scheduler_name

    if scheduler_key == "auto":
        scheduler_key = "cosine" if bool(train_cfg.get("cos_lr", False)) else "linear"
        resolved_name = f"{scheduler_key.capitalize()} (auto)"
    elif scheduler_key in {"constant", "off"}:
        scheduler_key = "none"
        resolved_name = "none"
    elif scheduler_key in {"cos", "cosinelr"}:
        scheduler_key = "cosine"
        resolved_name = "cosine"
    elif scheduler_key == "steplr":
        scheduler_key = "step"
        resolved_name = "step"

    if scheduler_key not in {"step", "linear", "cosine", "none"}:
        raise ValueError(
            "Unsupported Faster R-CNN scheduler "
            f"{scheduler_name!r}. Choose from: step, linear, cosine, auto, none."
        )

    scheduler = EpochLRScheduler(
        optimizer=optimizer,
        scheduler_name=scheduler_key,
        total_epochs=total_epochs,
        warmup_epochs=float(train_cfg.get("warmup_epochs", 0.0)),
        warmup_start_factor=float(train_cfg.get("warmup_start_factor", 0.1)),
        final_lr_ratio=float(train_cfg.get("lrf", 0.01)),
        step_size=int(train_cfg.get("lr_step_size", 12)),
        gamma=float(train_cfg.get("lr_gamma", 0.1)),
    )
    return scheduler, resolved_name


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    train_cfg = config["training"]
    output_root = ensure_dir(resolve_working_path(args.output_dir))
    output_dir = ensure_dir(output_root / "training")

    set_seed(int(config["seed"]))
    torch.manual_seed(int(config["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config["seed"]))

    dump_json(config, output_dir / "resolved_config.json")

    train_dataset = PbfEbCocoDataset(
        root_dir=args.coco_root,
        split="train",
        class_names=config["dataset"]["class_names"],
        horizontal_flip_prob=float(config["augmentation"].get("horizontal_flip_prob", 0.0)),
        return_paths=False,
    )
    valid_dataset = PbfEbCocoDataset(
        root_dir=args.coco_root,
        split="valid",
        class_names=config["dataset"]["class_names"],
        horizontal_flip_prob=0.0,
        return_paths=False,
    )
    test_dataset = PbfEbCocoDataset(
        root_dir=args.coco_root,
        split="test",
        class_names=config["dataset"]["class_names"],
        horizontal_flip_prob=0.0,
        return_paths=False,
    )

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg["num_workers"])

    sampler = None
    shuffle = True
    if bool(train_cfg.get("weighted_sampler", False)):
        # Reweight at the image level because the DataLoader samples images,
        # not individual bounding boxes.
        weights = train_dataset.image_level_class_weights()
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )

    num_classes = len(config["dataset"]["class_names"]) + 1  # + background
    model = build_fasterrcnn_model(
        num_classes=num_classes,
        pretrained=bool(config["model"]["pretrained"]),
        trainable_backbone_layers=int(config["model"]["trainable_backbone_layers"]),
        min_size=int(config["model"]["min_size"]),
        max_size=int(config["model"]["max_size"]),
        detections_per_image=int(config["model"]["detections_per_image"]),
    )

    device = torch.device(args.device)
    model.to(device)

    optimizer, optimizer_name = build_optimizer(model=model, train_cfg=train_cfg)
    scheduler, scheduler_name = build_scheduler(
        optimizer=optimizer,
        train_cfg=train_cfg,
        total_epochs=int(train_cfg["epochs"]),
    )
    scaler = torch.amp.GradScaler("cuda") if (torch.cuda.is_available() and bool(train_cfg["amp"])) else None
    print(f"Using Faster R-CNN optimizer: {optimizer_name}")
    print(f"Using Faster R-CNN scheduler: {scheduler_name}")

    history = []
    best_map50 = -1.0
    best_epoch: int | None = None
    epochs_without_improvement = 0
    patience = int(train_cfg.get("patience", 0))
    score_threshold_eval = float(train_cfg.get("score_threshold_eval", 0.05))

    training_start = time.time()

    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            epoch=epoch,
            grad_clip_norm=float(train_cfg["grad_clip_norm"]),
            print_freq=int(train_cfg["print_freq"]),
        )
        # Validation losses and detection metrics are computed separately:
        # losses require targets, while COCO metrics require predicted boxes.
        valid_loss_metrics = evaluate_losses(
            model=model,
            loader=valid_loader,
            device=device,
            amp=(scaler is not None),
            split_name="valid",
        )

        valid_metrics, _, _ = evaluate_coco(
            model=model,
            loader=valid_loader,
            dataset=valid_dataset,
            device=device,
            score_threshold=score_threshold_eval,
        )
        scheduler.step()

        row = {"epoch": epoch, "lr": current_lr}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"valid_{k}": v for k, v in valid_loss_metrics.items()})
        row.update({f"valid_{k}": v for k, v in valid_metrics.items()})
        history.append(row)

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metrics=row,
            path=output_dir / "last_model.pth",
        )

        # Use validation mAP50 as the simple model-selection metric for the
        # checkpoint that should typically be carried forward for reporting.
        is_best_epoch = valid_metrics["mAP50"] > best_map50
        if is_best_epoch:
            best_map50 = valid_metrics["mAP50"]
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=row,
                path=output_dir / "best_model.pth",
            )
        else:
            epochs_without_improvement += 1

        row["best_epoch_so_far"] = best_epoch
        row["best_valid_mAP50_so_far"] = best_map50
        best_epoch_text = f"{best_epoch:03d}" if best_epoch is not None else "n/a"
        print(
            f"[Epoch {epoch:03d}] "
            f"train_total_loss={row.get('train_total_loss', float('nan')):.4f} "
            f"valid_total_loss={row.get('valid_total_loss', float('nan')):.4f} "
            f"valid_mAP50={row.get('valid_mAP50', float('nan')):.4f} "
            f"best_mAP50={best_map50:.4f} "
            f"best_epoch={best_epoch_text}"
        )

        save_metrics_csv(history, output_dir / "training_history.csv")
        save_training_curves(history, output_dir / "training_charts")

        if patience > 0 and epochs_without_improvement >= patience:
            print(
                "Early stopping triggered: "
                f"validation mAP50 has not improved for {epochs_without_improvement} consecutive epochs. "
                f"Best mAP50={best_map50:.4f} at epoch {best_epoch_text}."
            )
            break

    training_elapsed = time.time() - training_start
    hours, remainder = divmod(training_elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    training_time = {
        "training_time_seconds": round(training_elapsed, 2),
        "training_time_formatted": f"{int(hours)}h {int(minutes)}m {seconds:.1f}s",
        "epochs_completed": epoch,
    }
    dump_json(training_time, output_dir / "training_time.json")
    print(f"Training completed in {training_time['training_time_formatted']}")

    # This evaluates the final in-memory model from the last epoch. Use
    # `evaluate_fasterrcnn.py` with `best_model.pth` when you want best-checkpoint metrics.
    if best_epoch is not None:
        print(f"Best Faster R-CNN checkpoint came from epoch {best_epoch:03d} (valid_mAP50={best_map50:.4f}).")
    print("Running final test evaluation using the last in-memory model...")
    test_metrics, test_preds, test_targets = evaluate_coco(
        model=model,
        loader=test_loader,
        dataset=test_dataset,
        device=device,
        score_threshold=score_threshold_eval,
    )
    dump_json(test_metrics, output_dir / "test_metrics.json")
    print(json.dumps(test_metrics, indent=2))

    curve_data = compute_curve_data(test_preds, test_targets, test_dataset.label_to_name)
    confusion_mat = compute_confusion_matrix(test_preds, test_targets, test_dataset.label_to_name)
    eval_plots_dir = ensure_dir(output_dir / "test_evaluation_plots")
    saved_plots = save_fasterrcnn_evaluation_plots(
        curve_data=curve_data,
        confusion_mat=confusion_mat,
        class_names=list(config["dataset"]["class_names"]),
        output_dir=eval_plots_dir,
    )
    print(f"Saved {len(saved_plots)} test evaluation plots to: {eval_plots_dir}")


if __name__ == "__main__":
    main()
