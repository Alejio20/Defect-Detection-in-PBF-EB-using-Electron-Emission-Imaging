#!/usr/bin/env python
"""Evaluate a trained Faster R-CNN checkpoint on a chosen COCO split.

What this script does
---------------------
1. Loads the YAML configuration and recreates the Faster R-CNN model with the
   same backbone settings used during training.
2. Loads the model state dict from a checkpoint produced by
   ``train_fasterrcnn.py`` (e.g. ``best_model.pth``).
3. Builds a dataloader for the requested split (``train``, ``valid`` or
   ``test``) and runs COCO evaluation, capturing per-class APs and an F1-style
   precision / recall summary.
4. Saves ``<split>_metrics.json`` plus the matching PR / F1 / P / R curves and
   confusion matrices (raw + normalised) to ``<output-dir>/evaluation/``.

Required arguments
------------------
``--coco-root``     Root directory of the extracted COCO dataset.
``--checkpoint``    Faster R-CNN checkpoint to evaluate.

Optional arguments
------------------
``--split``         ``train``, ``valid`` or ``test`` (default: ``test``).
``--config``        Override the default YAML config.
``--output-dir``    Common run root. Defaults to the checkpoint folder.
``--device``        Override the device (default: ``cuda`` if available).

Example
-------
    python scripts/evaluate_fasterrcnn.py \
        --coco-root /path/to/pbfeb_coco \
        --checkpoint result/fasterrcnn/training/best_model.pth \
        --split test \
        --output-dir result/fasterrcnn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# Allow direct script execution without installing the package first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pbfeb_defect_detection.coco_dataset import PbfEbCocoDataset
from pbfeb_defect_detection.fasterrcnn_engine import (
    collate_fn,
    compute_confusion_matrix,
    compute_curve_data,
    evaluate_coco,
)
from pbfeb_defect_detection.fasterrcnn_model import build_fasterrcnn_model
from pbfeb_defect_detection.utils import (
    dump_json,
    ensure_dir,
    infer_fasterrcnn_run_root,
    load_yaml,
    resolve_output_root,
)
from pbfeb_defect_detection.visualization import save_fasterrcnn_evaluation_plots


def parse_args():
    """Build CLI arguments for Faster R-CNN checkpoint evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coco-root",
        type=Path,
        required=True,
        help="Extracted COCO dataset root containing train/, valid/, and test/ subfolders.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a Faster R-CNN checkpoint such as best_model.pth.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "valid", "test"],
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "fasterrcnn.yaml",
        help="Path to the YAML config used during training (default: configs/fasterrcnn.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Common run root. Defaults to the checkpoint's parent run folder.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to evaluate on: 'cuda', 'cpu', or a CUDA index like '0'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    output_root = resolve_output_root(args.output_dir, infer_fasterrcnn_run_root(args.checkpoint))
    evaluation_dir = ensure_dir(output_root / "evaluation")

    dataset = PbfEbCocoDataset(
        root_dir=args.coco_root,
        split=args.split,
        class_names=config["dataset"]["class_names"],
        horizontal_flip_prob=0.0,
        return_paths=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )

    model = build_fasterrcnn_model(
        num_classes=len(config["dataset"]["class_names"]) + 1,
        pretrained=False,
        trainable_backbone_layers=int(config["model"]["trainable_backbone_layers"]),
        min_size=int(config["model"]["min_size"]),
        max_size=int(config["model"]["max_size"]),
        detections_per_image=int(config["model"]["detections_per_image"]),
    )
    # The checkpoint also stores optimizer/scheduler state for training
    # resumption, but evaluation only needs the model weights.
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    device = torch.device(args.device)
    model.to(device)

    metrics, preds, targets = evaluate_coco(
        model=model,
        loader=loader,
        dataset=dataset,
        device=device,
        score_threshold=float(config["training"].get("score_threshold_eval", 0.05)),
    )
    metrics_path = evaluation_dir / f"{args.split}_metrics.json"
    dump_json(metrics, metrics_path)
    print(f"Saved Faster R-CNN evaluation metrics to: {metrics_path}")
    print(json.dumps(metrics, indent=2))

    curve_data = compute_curve_data(preds, targets, dataset.label_to_name)
    confusion_mat = compute_confusion_matrix(preds, targets, dataset.label_to_name)
    saved_plots = save_fasterrcnn_evaluation_plots(
        curve_data=curve_data,
        confusion_mat=confusion_mat,
        class_names=list(dataset.class_names),
        output_dir=evaluation_dir,
    )
    print(f"Saved {len(saved_plots)} evaluation plots to: {evaluation_dir}")


if __name__ == "__main__":
    main()
