#!/usr/bin/env python
"""Generate separate training charts from an existing run directory or CSV.

What this script does
---------------------
1. Accepts either a run directory (containing ``training_history.csv`` or
   ``results.csv``) or a direct CSV path through the ``--source`` argument.
2. Auto-detects whether the history was produced by Faster R-CNN
   (``train_*`` / ``valid_*`` columns) or YOLO (``train/...`` /
   ``metrics/...`` columns).
3. Re-renders the standalone training charts that the training scripts
   normally produce, writing them next to the CSV (or to ``--output-dir`` if
   provided).

Required arguments
------------------
``--source``        Run directory or CSV file with training history.

Optional arguments
------------------
``--output-dir``    Override the chart output directory.

Example
-------
    python scripts/visualize_training.py \
        --source result/fasterrcnn/training
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow direct script execution without installing the package first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pbfeb_defect_detection.visualization import (
    resolve_history_source,
    save_training_charts_from_csv,
)


def parse_args() -> argparse.Namespace:
    """Build CLI arguments for regenerating training charts from saved metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Run directory or CSV history file. The script looks for training_history.csv or results.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional chart directory. Defaults to training_charts next to the detected CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Accept either a direct CSV path or a run directory and resolve the most
    # likely metrics file automatically.
    history_csv = resolve_history_source(args.source)
    output_dir = args.output_dir or (history_csv.parent / "training_charts")
    history_format, saved_paths = save_training_charts_from_csv(history_csv=history_csv, output_dir=output_dir)

    print(f"Detected training history format: {history_format}")
    print(f"Read metrics from: {history_csv}")
    print(f"Saved {len(saved_paths)} training charts to: {output_dir}")


if __name__ == "__main__":
    main()
