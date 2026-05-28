#!/usr/bin/env python
"""Train the YOLO baseline using the uploaded YOLO export.

What this script does
---------------------
1. Loads a YAML configuration (default: ``configs/yolo.yaml``) that specifies
   the YOLO architecture, training hyperparameters, and augmentation settings.
2. Seeds Python / NumPy / Ultralytics so the run is reproducible.
3. Calls ``ultralytics.YOLO.train`` with all of the resolved configuration.
4. Locates the run's ``results.csv`` produced by Ultralytics and exports a
   shared set of separate training plots so YOLO and Faster R-CNN runs can be
   compared with comparable artifacts.

Required arguments
------------------
``--data-yaml``     Path to the Ultralytics-compatible YOLO ``data.yaml``.
``--output-dir``    Folder that will receive the ``training/`` sub-folder.

Optional arguments
------------------
``--config``        Override the default YAML config.

Outputs
-------
``<output-dir>/training/<project_name>/weights/best.pt``
``<output-dir>/training/<project_name>/weights/last.pt``
``<output-dir>/training/<project_name>/results.csv``
``<output-dir>/training/<project_name>/training_charts/*.png``
``<output-dir>/training/training_time.json``
``<output-dir>/training/resolved_config.json``

Example
-------
    python scripts/train_yolo.py \
        --data-yaml /path/to/pbfeb_yolo/data.yaml \
        --config configs/yolo.yaml \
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

from pbfeb_defect_detection.utils import dump_json, ensure_dir, load_yaml, set_seed
from pbfeb_defect_detection.utils import resolve_working_path
from pbfeb_defect_detection.visualization import save_training_charts_from_csv


def parse_args():
    """Build CLI arguments for YOLO training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-yaml",
        type=Path,
        required=True,
        help="Path to the Ultralytics-compatible YOLO data.yaml file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "yolo.yaml",
        help="Path to the YAML config used for training (default: configs/yolo.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Common run root. A 'training/' subfolder is created underneath.",
    )
    return parser.parse_args()


def resolve_yolo_results_csv(results, model, output_dir: Path, run_name: str) -> Path:
    """Locate the Ultralytics results.csv file for the completed run."""
    candidate_dirs = []

    # Ultralytics has changed where it exposes the run directory across versions,
    # so probe the most common attributes before falling back to a recursive search.
    for candidate in (
        getattr(results, "save_dir", None),
        getattr(getattr(model, "trainer", None), "save_dir", None),
        output_dir / run_name,
    ):
        if candidate is None:
            continue
        candidate_dir = Path(candidate)
        candidate_dirs.append(candidate_dir)
        results_csv = candidate_dir / "results.csv"
        if results_csv.exists():
            return results_csv

    csv_candidates = sorted(
        output_dir.rglob("results.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if csv_candidates:
        return csv_candidates[0]

    checked_locations = ", ".join(str(path) for path in candidate_dirs) or str(output_dir)
    raise FileNotFoundError(f"Could not find YOLO results.csv. Checked: {checked_locations}")


def main() -> None:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is not installed. Run `pip install ultralytics` in your active environment."
        ) from exc

    args = parse_args()
    config = load_yaml(args.config)
    output_root = ensure_dir(resolve_working_path(args.output_dir))
    output_dir = ensure_dir(output_root / "training")

    set_seed(int(config["seed"]))
    dump_json(config, output_dir / "resolved_config.json")

    train_cfg = config["training"]
    aug_cfg = config["augmentation"]
    run_name = str(train_cfg["project_name"])

    model = YOLO(train_cfg["model"])
    training_start = time.time()
    results = model.train(
        data=str(args.data_yaml),
        epochs=int(train_cfg["epochs"]),
        imgsz=int(train_cfg["imgsz"]),
        batch=int(train_cfg["batch"]),
        patience=int(train_cfg["patience"]),
        workers=int(train_cfg["workers"]),
        device=train_cfg["device"],
        optimizer=train_cfg["optimizer"],
        lr0=float(train_cfg["lr0"]),
        lrf=float(train_cfg["lrf"]),
        weight_decay=float(train_cfg["weight_decay"]),
        warmup_epochs=float(train_cfg["warmup_epochs"]),
        cos_lr=bool(train_cfg["cos_lr"]),
        cache=bool(train_cfg["cache"]),
        seed=int(config["seed"]),
        project=str(output_dir),
        name=run_name,
        exist_ok=bool(train_cfg["exist_ok"]),
        hsv_h=float(aug_cfg["hsv_h"]),
        hsv_s=float(aug_cfg["hsv_s"]),
        hsv_v=float(aug_cfg["hsv_v"]),
        degrees=float(aug_cfg["degrees"]),
        translate=float(aug_cfg["translate"]),
        scale=float(aug_cfg["scale"]),
        shear=float(aug_cfg["shear"]),
        perspective=float(aug_cfg["perspective"]),
        flipud=float(aug_cfg["flipud"]),
        fliplr=float(aug_cfg["fliplr"]),
        mosaic=float(aug_cfg["mosaic"]),
        mixup=float(aug_cfg["mixup"]),
        copy_paste=float(aug_cfg["copy_paste"]),
    )

    training_elapsed = time.time() - training_start
    hours, remainder = divmod(training_elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    training_time = {
        "training_time_seconds": round(training_elapsed, 2),
        "training_time_formatted": f"{int(hours)}h {int(minutes)}m {seconds:.1f}s",
        "epochs_requested": int(train_cfg["epochs"]),
    }
    dump_json(training_time, output_dir / "training_time.json")
    print(f"Training completed in {training_time['training_time_formatted']}")

    try:
        results_csv = resolve_yolo_results_csv(results=results, model=model, output_dir=output_dir, run_name=run_name)
        charts_dir = results_csv.parent / "training_charts"
        # Reuse the shared chart generator so YOLO and Faster R-CNN runs produce
        # a comparable set of standalone training plots.
        _, saved_paths = save_training_charts_from_csv(results_csv, output_dir=charts_dir)
        print(f"Saved {len(saved_paths)} YOLO training charts to: {charts_dir}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Warning: YOLO training completed, but the training charts could not be generated: {exc}")

    print("YOLO training finished.")
    print(results)


if __name__ == "__main__":
    main()
