#!/usr/bin/env python
"""Run YOLO inference on images and save prediction overlays.

What this script does
---------------------
1. Loads a trained YOLO weights file.
2. Runs inference on a file or a directory of images (recursively).
3. Renders the kept detections with consistent per-class colors and writes a
   PNG overlay for every input image.
4. Reports per-image and total prediction times in a JSON summary.

Required arguments
------------------
``--model``         Path to the trained YOLO weights (``best.pt``).
``--source``        Image file or directory of images to run inference on.

Optional arguments
------------------
``--output-dir``    Common run root. Defaults to the model's run folder.
``--conf``          Confidence threshold (default: 0.50).
``--imgsz``         Inference image size (default: 512).

Outputs
-------
``<output-dir>/predictions/<image>.png``     PNG overlay per input image.
``<output-dir>/predictions/prediction_time.json``

Example
-------
    python scripts/predict_yolo.py \
        --model result/yolo/training/pbfeb_yolo/weights/best.pt \
        --source /path/to/images_or_single_image \
        --output-dir result/yolo
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow direct execution via `python scripts/...` without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from pbfeb_defect_detection.constants import CLASS_NAME_TO_COLOR
from pbfeb_defect_detection.utils import dump_json, ensure_dir, infer_yolo_run_root, resolve_output_root
from pbfeb_defect_detection.visualization import save_prediction_image


def parse_args():
    """Build CLI arguments for YOLO prediction export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to the trained YOLO weights file.")
    parser.add_argument("--source", type=str, required=True, help="Image file or directory to run inference on.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Common run root. Defaults to the model run folder.")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold for YOLO predictions.")
    parser.add_argument("--imgsz", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is not installed. Run `pip install ultralytics` in your active environment."
        ) from exc

    args = parse_args()
    model = YOLO(str(args.model))
    output_root = resolve_output_root(args.output_dir, infer_yolo_run_root(args.model))
    prediction_dir = ensure_dir(output_root / "predictions")

    print(f"Running YOLO prediction on: {args.source}")
    print(f"Using model: {args.model}")
    print(f"Saving PNG overlays to: {prediction_dir}")

    t0 = time.perf_counter()
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=False,
        verbose=True,
    )
    prediction_elapsed = time.perf_counter() - t0

    model_names = model.names
    if isinstance(model_names, dict):
        label_to_name = {int(label): str(name) for label, name in model_names.items()}
    else:
        label_to_name = {index: str(name) for index, name in enumerate(model_names)}
    label_to_color = {
        label: CLASS_NAME_TO_COLOR.get(name, (255, 0, 0))
        for label, name in label_to_name.items()
    }

    images_with_detections = 0
    total_detections = 0

    for result in results:
        boxes_tensor = result.boxes
        if boxes_tensor is None or len(boxes_tensor) == 0:
            boxes = np.empty((0, 4), dtype=float)
            labels = np.empty((0,), dtype=int)
            scores = np.empty((0,), dtype=float)
        else:
            boxes = boxes_tensor.xyxy.detach().cpu().numpy()
            labels = boxes_tensor.cls.detach().cpu().numpy().astype(int)
            scores = boxes_tensor.conf.detach().cpu().numpy()
            images_with_detections += 1
            total_detections += len(boxes)
        output_name = f"{Path(result.path).stem}.png"

        save_prediction_image(
            image_path=result.path,
            boxes=boxes,
            labels=labels,
            scores=scores,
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

    num_images = len(results)
    avg_ms = (prediction_elapsed / max(num_images, 1)) * 1000
    prediction_time = {
        "total_prediction_time_seconds": round(prediction_elapsed, 4),
        "images_processed": num_images,
        "average_time_per_image_seconds": round(avg_ms / 1000, 6),
        "average_time_per_image_ms": round(avg_ms, 2),
    }
    dump_json(prediction_time, prediction_dir / "prediction_time.json")

    print(f"Processed {num_images} images.")
    print(f"Images with detections: {images_with_detections}")
    print(f"Total detections kept after thresholding: {total_detections}")
    print(f"Average prediction time per image: {avg_ms:.1f} ms")
    print(f"Saved YOLO predictions under: {prediction_dir}")


if __name__ == "__main__":
    main()
