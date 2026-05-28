#!/usr/bin/env python
"""Validate a trained YOLO detector on one of the dataset splits.

What this script does
---------------------
1. Loads a YOLO weights file (typically ``best.pt`` from a previous training
   run).
2. Calls ``ultralytics.YOLO.val`` on the requested split (``train``, ``val``,
   or ``test``).
3. Saves the standard Ultralytics validation artifacts (PR / F1 / confusion
   matrix plots) under ``<output-dir>/evaluation/`` and writes a clean,
   JSON-serializable metrics file at ``<split>_metrics.json``.

Required arguments
------------------
``--model``         Path to the trained YOLO weights (``best.pt``).
``--data-yaml``     Path to the YOLO ``data.yaml`` used for training.

Optional arguments
------------------
``--imgsz``         Inference image size (default: 512).
``--batch``         Validation batch size (default: 8).
``--split``         Split to evaluate: ``train``, ``val``, or ``test``.
``--output-dir``    Common run root. Defaults to the model's run folder.

Example
-------
    python scripts/validate_yolo.py \
        --model result/yolo/training/pbfeb_yolo/weights/best.pt \
        --data-yaml /path/to/pbfeb_yolo/data.yaml \
        --split test \
        --output-dir result/yolo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct execution via `python scripts/...` without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pbfeb_defect_detection.utils import dump_json, ensure_dir, infer_yolo_run_root, resolve_output_root


def _json_ready(value):
    """Convert Ultralytics metric values into JSON-serializable types."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def parse_args():
    """Build CLI arguments for YOLO validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to the trained YOLO weights file.")
    parser.add_argument("--data-yaml", type=Path, required=True, help="Path to the YOLO data.yaml file.")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-dir", type=Path, default=None, help="Common run root. Defaults to the model run folder.")
    return parser.parse_args()


def main() -> None:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is not installed. Run `pip install ultralytics` in your active environment."
        ) from exc

    args = parse_args()
    output_root = resolve_output_root(args.output_dir, infer_yolo_run_root(args.model))
    evaluation_dir = ensure_dir(output_root / "evaluation")

    model = YOLO(str(args.model))
    print(f"Running YOLO validation on split: {args.split}")
    print(f"Using model: {args.model}")
    print(f"Saving YOLO validation artifacts to: {evaluation_dir}")

    metrics = model.val(
        data=str(args.data_yaml),
        imgsz=args.imgsz,
        batch=args.batch,
        split=args.split,
        project=str(output_root),
        name="evaluation",
        exist_ok=True,
    )
    metrics_dict = getattr(metrics, "results_dict", None)
    if not isinstance(metrics_dict, dict):
        metrics_dict = {"summary": str(metrics)}

    metrics_payload = _json_ready(metrics_dict)
    metrics_path = evaluation_dir / f"{args.split}_metrics.json"
    dump_json(metrics_payload, metrics_path)
    print(f"Saved YOLO evaluation metrics to: {metrics_path}")
    print(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    main()
