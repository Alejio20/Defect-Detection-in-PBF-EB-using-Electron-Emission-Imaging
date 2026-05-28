#!/usr/bin/env python
"""Run Faster R-CNN inference on images and save prediction overlays.

What this script does
---------------------
1. Loads the YAML configuration and rebuilds the Faster R-CNN model with the
   same backbone configuration used during training.
2. Loads model weights from a checkpoint (e.g. ``best_model.pth``).
3. Iterates over a single image or all images found recursively under the
   provided source directory.
4. Runs inference, filters predictions by ``--score-threshold``, and writes a
   PNG overlay per image with consistent per-class colors.
5. Reports per-image and total prediction times in a JSON summary.

Required arguments
------------------
``--checkpoint``    Faster R-CNN checkpoint to use for inference.
``--source``        Image file or directory of images.

Optional arguments
------------------
``--output-dir``        Common run root. Defaults to the checkpoint folder.
``--config``            Override the default YAML config.
``--device``            Override the device (default: ``cuda`` if available).
``--score-threshold``   Confidence threshold (default: 0.50).

Outputs
-------
``<output-dir>/predictions/<image>.png``       PNG overlay per input image.
``<output-dir>/predictions/prediction_time.json``

Example
-------
    python scripts/predict_fasterrcnn.py \
        --checkpoint result/fasterrcnn/training/best_model.pth \
        --source /path/to/images_or_single_image \
        --output-dir result/fasterrcnn
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Allow direct script execution without installing the package first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pbfeb_defect_detection.constants import CLASS_NAME_TO_COLOR
from pbfeb_defect_detection.fasterrcnn_model import build_fasterrcnn_model
from pbfeb_defect_detection.utils import (
    dump_json,
    ensure_dir,
    infer_fasterrcnn_run_root,
    load_yaml,
    resolve_output_root,
)
from pbfeb_defect_detection.visualization import save_prediction_image


def list_images(source: Path):
    """Collect image files from one path or recursively from a directory."""
    if source.is_file():
        return [source]
    return sorted([
        path for path in source.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    ])


def parse_args():
    """Build CLI arguments for Faster R-CNN prediction export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a Faster R-CNN checkpoint such as best_model.pth.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Image file or directory of images to run inference on (searched recursively).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Common run root. Defaults to the checkpoint's parent run folder.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "fasterrcnn.yaml",
        help="Path to the YAML config used during training (default: configs/fasterrcnn.yaml).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on: 'cuda', 'cpu', or a CUDA index like '0'.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.50,
        help="Minimum confidence score to keep a detection (default: 0.50).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    output_root = resolve_output_root(args.output_dir, infer_fasterrcnn_run_root(args.checkpoint))
    prediction_dir = ensure_dir(output_root / "predictions")

    # Keep this aligned with the contiguous label remapping performed by
    # `PbfEbCocoDataset`, where 0 is background and foreground labels start at 1.
    label_to_name = {1: "pore", 2: "swelling"}
    label_to_color = {
        label: CLASS_NAME_TO_COLOR.get(name, (255, 0, 0))
        for label, name in label_to_name.items()
    }
    model = build_fasterrcnn_model(
        num_classes=len(label_to_name) + 1,
        pretrained=False,
        trainable_backbone_layers=int(config["model"]["trainable_backbone_layers"]),
        min_size=int(config["model"]["min_size"]),
        max_size=int(config["model"]["max_size"]),
        detections_per_image=int(config["model"]["detections_per_image"]),
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device(args.device)
    model.to(device)
    model.eval()

    print(f"Running Faster R-CNN prediction on: {args.source}")
    print(f"Using checkpoint: {args.checkpoint}")
    print(f"Using device: {device}")
    print(f"Saving PNG overlays to: {prediction_dir}")

    image_paths = list_images(args.source)
    if not image_paths:
        raise FileNotFoundError(f"No images found under: {args.source}")

    images_with_detections = 0
    total_detections = 0
    inference_times: list[float] = []

    with torch.no_grad():
        for image_path in image_paths:
            t0 = time.perf_counter()
            image = Image.open(image_path).convert("RGB")
            image_np = np.array(image)
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
            output = model([image_tensor.to(device)])[0]

            scores = output["scores"].detach().cpu().numpy()
            keep = scores >= args.score_threshold

            boxes = output["boxes"].detach().cpu().numpy()[keep]
            labels = output["labels"].detach().cpu().numpy()[keep]
            kept_scores = scores[keep]
            inference_times.append(time.perf_counter() - t0)

            output_name = f"{image_path.stem}.png"
            if len(boxes) > 0:
                images_with_detections += 1
                total_detections += len(boxes)

            save_prediction_image(
                image_path=image_path,
                boxes=boxes,
                labels=labels,
                scores=kept_scores,
                label_to_name=label_to_name,
                label_to_color=label_to_color,
                output_path=prediction_dir / output_name,
                show_labels=True,
                label_mode="score",
                label_position="outside",
                show_label_background=False,
                font_size=8,
                label_padding=0,
                label_radius=0,
            )

    avg_ms = (sum(inference_times) / len(inference_times) * 1000) if inference_times else 0.0
    prediction_time = {
        "total_prediction_time_seconds": round(sum(inference_times), 4),
        "images_processed": len(inference_times),
        "average_time_per_image_seconds": round(avg_ms / 1000, 6),
        "average_time_per_image_ms": round(avg_ms, 2),
    }
    dump_json(prediction_time, prediction_dir / "prediction_time.json")

    print(f"Processed {len(image_paths)} images.")
    print(f"Images with detections: {images_with_detections}")
    print(f"Total detections kept after thresholding: {total_detections}")
    print(f"Average prediction time per image: {avg_ms:.1f} ms")
    print(f"Saved Faster R-CNN predictions to: {prediction_dir}")


if __name__ == "__main__":
    main()
