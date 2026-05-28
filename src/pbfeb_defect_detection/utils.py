"""General helper utilities used across the project.

This module centralises the small infrastructure pieces that every CLI script
relies on:

* :func:`set_seed` -- reproducibility helper for Python and NumPy.
* :func:`ensure_dir` -- idempotent ``mkdir -p`` equivalent.
* :func:`resolve_working_path` -- Windows-friendly path resolution.
* :func:`infer_fasterrcnn_run_root` / :func:`infer_yolo_run_root` -- locate
  the common run folder given a checkpoint or weights path.
* :func:`resolve_output_root` -- resolve ``--output-dir`` to a fully
  initialised directory, falling back to an inferred run root.
* :func:`load_yaml` / :func:`dump_json` / :func:`save_text` -- simple
  IO helpers used by config loading and report generation.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def set_seed(seed: int) -> None:
    """Set seeds for reproducibility across Python and NumPy.

    PyTorch seeding is handled in the training scripts because PyTorch is an
    optional dependency until training time.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_working_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a path against the working directory with Windows-friendly semantics.

    On Windows, a path like `/runs/output` is rooted on the current drive and
    resolves to `C:\\runs\\output`, which is often not what a user intends when
    they mean "relative to the current project". This helper treats rooted paths
    without a drive letter as relative to `base_dir` instead.
    """
    path = Path(path)
    base_path = Path.cwd() if base_dir is None else Path(base_dir)

    if path.is_absolute():
        return path.resolve()

    if path.anchor and not path.drive:
        relative_parts = path.parts[1:]
        return (base_path / Path(*relative_parts)).resolve()

    return (base_path / path).resolve()


def infer_fasterrcnn_run_root(checkpoint_path: str | Path) -> Path:
    """Infer the common run root from a Faster R-CNN checkpoint path."""
    checkpoint_path = resolve_working_path(checkpoint_path)
    training_dir = checkpoint_path.parent
    if training_dir.name.lower() == "training":
        return training_dir.parent
    return training_dir


def infer_yolo_run_root(model_path: str | Path) -> Path:
    """Infer the common run root from a YOLO weights path."""
    model_path = resolve_working_path(model_path)

    # Typical layouts:
    # <run-root>/<project-name>/weights/best.pt
    # <run-root>/training/<project-name>/weights/best.pt
    if model_path.parent.name.lower() == "weights" and len(model_path.parents) > 2:
        run_parent = model_path.parents[2]
        if run_parent.name.lower() == "training" and len(model_path.parents) > 3:
            return model_path.parents[3]
        return run_parent

    return model_path.parent


def resolve_output_root(output_dir: str | Path | None, inferred_root: str | Path) -> Path:
    """Resolve an optional output root, defaulting to an inferred run root."""
    if output_dir is None:
        return ensure_dir(inferred_root)

    return ensure_dir(resolve_working_path(output_dir))


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dump_json(data: Dict[str, Any], path: str | Path) -> None:
    """Write a JSON file with stable formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def save_text(text: str, path: str | Path) -> None:
    """Write a plain-text file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)
