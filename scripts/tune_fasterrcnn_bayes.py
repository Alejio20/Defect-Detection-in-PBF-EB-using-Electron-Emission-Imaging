#!/usr/bin/env python
"""Bayesian hyperparameter optimization for Faster R-CNN.

What this script does
---------------------
1. Loads ``configs/fasterrcnn_opt.yaml`` (or any user-supplied config) and
   merges the optional ``bayes_optimization`` block with sane defaults.
2. Builds a small custom Bayesian optimiser:

   * A random warm-up phase samples ``startup_trials`` configurations.
   * After warm-up, a Gaussian process with a Matern + WhiteKernel surrogate is
     fitted to the observed objective values, and Expected Improvement is
     maximised over a random candidate pool to pick the next trial.

3. For each trial:

   * The sampled hyperparameters are written into a deep-copied config and
     persisted as ``trial_config.yaml`` / ``sampled_params.json``.
   * A short training cycle (``epochs_per_trial`` epochs) is launched on the
     same train / valid loaders that the main script uses.
   * The best validation metric (default: COCO ``mAP``) is reported back to
     the optimiser.

4. Saves a search-wide CSV / JSON summary, an optimisation-progress plot, and
   the best config found.
5. Optionally retrains the best configuration end-to-end with the regular
   training budget (``refit_best: true``).

Required arguments
------------------
``--coco-root``     Root directory of the extracted COCO dataset.
``--output-dir``    Where to write the search results.

Optional arguments
------------------
``--config``            Path to a Bayes-enabled config (defaults to
                        ``configs/fasterrcnn.yaml``; you usually want
                        ``configs/fasterrcnn_opt.yaml``).
``--device``            Override the device.
``--trials``            Override ``bayes_optimization.trials``.
``--epochs-per-trial``  Override ``bayes_optimization.epochs_per_trial``.
``--refit-best``        Force a final full-budget retrain of the best config.
``--skip-refit``        Skip the final retrain even if enabled in the config.

Example
-------
    python scripts/tune_fasterrcnn_bayes.py \
        --coco-root /path/to/pbfeb_coco \
        --config configs/fasterrcnn_opt.yaml \
        --output-dir result/fasterrcnn_bayes
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from torch.utils.data import DataLoader, WeightedRandomSampler

# Allow direct execution via `python scripts/...` without requiring an editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pbfeb_defect_detection.coco_dataset import PbfEbCocoDataset
from pbfeb_defect_detection.fasterrcnn_engine import (
    collate_fn,
    evaluate_coco,
    evaluate_losses,
    save_checkpoint,
    save_metrics_csv,
    save_training_curves,
    train_one_epoch,
)
from pbfeb_defect_detection.fasterrcnn_model import build_fasterrcnn_model
from pbfeb_defect_detection.utils import dump_json, ensure_dir, load_yaml, resolve_working_path, set_seed
from train_fasterrcnn import build_optimizer, build_scheduler


DEFAULT_BAYES_SECTION: Dict[str, Any] = {
    "trials": 15,
    "startup_trials": 5,
    "candidate_pool_size": 256,
    "epochs_per_trial": 6,
    "refit_best": True,
    "refit_epochs": None,
    "objective_metric": "mAP",
    "parameters": {
        "training.learning_rate": {"type": "float", "low": 1e-5, "high": 5e-3, "log": True},
        "training.weight_decay": {"type": "float", "low": 1e-6, "high": 1e-3, "log": True},
        "training.momentum": {"type": "float", "low": 0.85, "high": 0.95},
        "model.trainable_backbone_layers": {"type": "int", "low": 1, "high": 5},
        "model.min_size": {"type": "categorical", "choices": [512, 640, 800]},
        "model.max_size": {"type": "match", "target": "model.min_size"},
        "training.weighted_sampler": {"type": "categorical", "choices": [True, False]},
        "augmentation.horizontal_flip_prob": {"type": "categorical", "choices": [0.0, 0.5]},
    },
}


@dataclass
class SearchDimension:
    """Single searchable hyperparameter and its transformation helpers."""

    key: str
    spec: Dict[str, Any]

    def sample_raw(self, rng: np.random.Generator) -> Any:
        dim_type = str(self.spec["type"]).lower()
        if dim_type == "float":
            low = float(self.spec["low"])
            high = float(self.spec["high"])
            if bool(self.spec.get("log", False)):
                return float(10 ** rng.uniform(np.log10(low), np.log10(high)))
            return float(rng.uniform(low, high))
        if dim_type == "int":
            low = int(self.spec["low"])
            high = int(self.spec["high"])
            return int(rng.integers(low, high + 1))
        if dim_type == "categorical":
            choices = list(self.spec["choices"])
            return copy.deepcopy(choices[int(rng.integers(0, len(choices)))])
        raise ValueError(f"Unsupported search dimension type for {self.key!r}: {dim_type}")

    def encode(self, value: Any) -> float:
        dim_type = str(self.spec["type"]).lower()
        if dim_type == "float":
            if bool(self.spec.get("log", False)):
                return float(np.log10(float(value)))
            return float(value)
        if dim_type == "int":
            return float(int(value))
        if dim_type == "categorical":
            choices = list(self.spec["choices"])
            return float(choices.index(value))
        raise ValueError(f"Unsupported search dimension type for {self.key!r}: {dim_type}")


class SimpleBayesianOptimizer:
    """Small Gaussian-process Bayesian optimizer for mixed search spaces.

    It uses random search for a warm-up period, then fits a Gaussian process on the
    observed trials and maximizes Expected Improvement over a random candidate pool.
    """

    def __init__(
        self,
        dimensions: Sequence[SearchDimension],
        startup_trials: int,
        candidate_pool_size: int,
        random_seed: int,
    ) -> None:
        self.dimensions = list(dimensions)
        self.startup_trials = max(int(startup_trials), 1)
        self.candidate_pool_size = max(int(candidate_pool_size), 32)
        self.rng = np.random.default_rng(int(random_seed))
        self.observed_params: List[Dict[str, Any]] = []
        self.observed_scores: List[float] = []

    def _random_point(self) -> Dict[str, Any]:
        sampled: Dict[str, Any] = {}
        for dim in self.dimensions:
            sampled[dim.key] = dim.sample_raw(self.rng)
        return sampled

    def _encode_rows(self, rows: Sequence[Dict[str, Any]]) -> np.ndarray:
        matrix = np.zeros((len(rows), len(self.dimensions)), dtype=float)
        for row_index, row in enumerate(rows):
            matrix[row_index] = [dim.encode(row[dim.key]) for dim in self.dimensions]
        return matrix

    @staticmethod
    def _normal_pdf(x: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)

    @staticmethod
    def _normal_cdf(x: np.ndarray) -> np.ndarray:
        return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

    def _expected_improvement(
        self,
        gp: GaussianProcessRegressor,
        candidates: Sequence[Dict[str, Any]],
        best_score: float,
    ) -> np.ndarray:
        x_candidate = self._encode_rows(candidates)
        mean, std = gp.predict(x_candidate, return_std=True)
        std = np.maximum(std, 1e-9)
        improvement = mean - best_score
        z_score = improvement / std
        ei = improvement * self._normal_cdf(z_score) + std * self._normal_pdf(z_score)
        return ei

    def suggest(self) -> Dict[str, Any]:
        if len(self.observed_scores) < self.startup_trials:
            return self._random_point()

        x_observed = self._encode_rows(self.observed_params)
        y_observed = np.array(self.observed_scores, dtype=float)

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5) + WhiteKernel(noise_level=1e-5)
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=int(self.rng.integers(0, 1_000_000)),
        )
        gp.fit(x_observed, y_observed)

        candidates = [self._random_point() for _ in range(self.candidate_pool_size)]
        acquisition = self._expected_improvement(gp, candidates, best_score=max(self.observed_scores))
        best_index = int(np.argmax(acquisition))
        return candidates[best_index]

    def observe(self, params: Dict[str, Any], score: float) -> None:
        self.observed_params.append(copy.deepcopy(params))
        self.observed_scores.append(float(score))


def parse_args() -> argparse.Namespace:
    """Build CLI arguments for Faster R-CNN Bayesian optimization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-root", type=Path, required=True, help="Extracted COCO dataset root.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "fasterrcnn.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trials", type=int, default=None, help="Override bayes_optimization.trials.")
    parser.add_argument(
        "--epochs-per-trial",
        type=int,
        default=None,
        help="Override bayes_optimization.epochs_per_trial.",
    )
    parser.add_argument(
        "--refit-best",
        action="store_true",
        help="Force a final full training run with the best-found hyperparameters.",
    )
    parser.add_argument(
        "--skip-refit",
        action="store_true",
        help="Skip the final full training run even if the config enables it.",
    )
    return parser.parse_args()


def merge_bayes_config(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Resolve Bayesian optimization settings from defaults, config, and CLI overrides."""
    bayes_cfg = copy.deepcopy(DEFAULT_BAYES_SECTION)
    bayes_cfg.update(copy.deepcopy(config.get("bayes_optimization", {})))

    default_params = copy.deepcopy(DEFAULT_BAYES_SECTION["parameters"])
    default_params.update(copy.deepcopy(bayes_cfg.get("parameters", {})))
    bayes_cfg["parameters"] = default_params

    if args.trials is not None:
        bayes_cfg["trials"] = int(args.trials)
    if args.epochs_per_trial is not None:
        bayes_cfg["epochs_per_trial"] = int(args.epochs_per_trial)
    if args.refit_best:
        bayes_cfg["refit_best"] = True
    if args.skip_refit:
        bayes_cfg["refit_best"] = False

    return bayes_cfg


def set_nested(config: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set a nested config entry using dot notation."""
    parts = dotted_key.split(".")
    cursor = config
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value


def get_nested(config: Dict[str, Any], dotted_key: str) -> Any:
    """Read a nested config entry using dot notation."""
    cursor: Any = config
    for part in dotted_key.split("."):
        cursor = cursor[part]
    return cursor


def apply_trial_parameters(base_config: Dict[str, Any], sampled_params: Dict[str, Any], search_params: Dict[str, Any]) -> Dict[str, Any]:
    """Apply sampled hyperparameters to a deep-copied config.

    Parameters with ``type: match`` are resolved after the independently sampled
    parameters so entries such as ``model.max_size`` can mirror ``model.min_size``.
    """
    config = copy.deepcopy(base_config)

    for key, value in sampled_params.items():
        set_nested(config, key, value)

    for key, spec in search_params.items():
        if str(spec["type"]).lower() == "match":
            target_key = str(spec["target"])
            set_nested(config, key, get_nested(config, target_key))

    return config


def create_dataloaders(config: Dict[str, Any], coco_root: Path) -> tuple[DataLoader, DataLoader, DataLoader, PbfEbCocoDataset, PbfEbCocoDataset, PbfEbCocoDataset]:
    """Build train, validation, and test dataloaders for the current config."""
    train_cfg = config["training"]

    train_dataset = PbfEbCocoDataset(
        root_dir=coco_root,
        split="train",
        class_names=config["dataset"]["class_names"],
        horizontal_flip_prob=float(config.get("augmentation", {}).get("horizontal_flip_prob", 0.0)),
        return_paths=False,
    )
    valid_dataset = PbfEbCocoDataset(
        root_dir=coco_root,
        split="valid",
        class_names=config["dataset"]["class_names"],
        horizontal_flip_prob=0.0,
        return_paths=False,
    )
    test_dataset = PbfEbCocoDataset(
        root_dir=coco_root,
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
    return train_loader, valid_loader, test_loader, train_dataset, valid_dataset, test_dataset


def build_model(config: Dict[str, Any]) -> torch.nn.Module:
    """Construct a Faster R-CNN model for the current config."""
    num_classes = len(config["dataset"]["class_names"]) + 1  # + background
    return build_fasterrcnn_model(
        num_classes=num_classes,
        pretrained=bool(config["model"]["pretrained"]),
        trainable_backbone_layers=int(config["model"]["trainable_backbone_layers"]),
        min_size=int(config["model"]["min_size"]),
        max_size=int(config["model"]["max_size"]),
        detections_per_image=int(config["model"]["detections_per_image"]),
    )


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible trials."""
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_yaml(data: Dict[str, Any], path: str | Path) -> None:
    """Write a YAML file with deterministic formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def run_training_cycle(
    config: Dict[str, Any],
    coco_root: Path,
    device: torch.device,
    output_dir: Path,
    objective_metric: str,
    epochs_override: int | None = None,
    save_artifacts: bool = True,
    evaluate_test_split: bool = False,
) -> Dict[str, Any]:
    """Train Faster R-CNN once and return the best validation metrics.

    The model-selection objective is the validation metric requested by
    ``objective_metric`` and defaults to COCO ``mAP`` rather than ``mAP50``.
    """
    train_cfg = config["training"]
    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    patience = int(train_cfg.get("patience", 0))
    score_threshold_eval = float(train_cfg.get("score_threshold_eval", 0.05))

    train_loader, valid_loader, test_loader, _, valid_dataset, test_dataset = create_dataloaders(config, coco_root)

    model = build_model(config)
    model.to(device)

    optimizer, optimizer_name = build_optimizer(model=model, train_cfg=train_cfg)
    scheduler, scheduler_name = build_scheduler(
        optimizer=optimizer,
        train_cfg=train_cfg,
        total_epochs=epochs,
    )
    scaler = torch.amp.GradScaler("cuda") if (torch.cuda.is_available() and bool(train_cfg["amp"])) else None

    history: List[Dict[str, float]] = []
    best_objective = float("-inf")
    best_epoch = 0
    best_row: Dict[str, float] | None = None
    epochs_without_improvement = 0

    training_start = time.time()
    for epoch in range(1, epochs + 1):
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

        row: Dict[str, float] = {"epoch": epoch, "lr": current_lr}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"valid_{k}": v for k, v in valid_loss_metrics.items()})
        row.update({f"valid_{k}": v for k, v in valid_metrics.items()})
        history.append(row)

        objective_value = float(valid_metrics[objective_metric])
        row["selection_metric"] = objective_value

        if objective_value > best_objective:
            best_objective = objective_value
            best_epoch = epoch
            best_row = copy.deepcopy(row)
            epochs_without_improvement = 0
            if save_artifacts:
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

        if save_artifacts:
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=row,
                path=output_dir / "last_model.pth",
            )
            save_metrics_csv(history, output_dir / "training_history.csv")
            save_training_curves(history, output_dir / "training_charts")

        if patience > 0 and epochs_without_improvement >= patience:
            break

    elapsed_seconds = time.time() - training_start
    result: Dict[str, Any] = {
        "objective_metric": objective_metric,
        "objective_score": best_objective,
        "best_epoch": best_epoch,
        "best_row": best_row,
        "optimizer": optimizer_name,
        "scheduler": scheduler_name,
        "epochs_completed": len(history),
        "history": history,
        "training_time_seconds": round(elapsed_seconds, 2),
    }

    if save_artifacts:
        dump_json(
            {
                "objective_metric": objective_metric,
                "objective_score": best_objective,
                "best_epoch": best_epoch,
                "epochs_completed": len(history),
                "training_time_seconds": round(elapsed_seconds, 2),
                "optimizer": optimizer_name,
                "scheduler": scheduler_name,
            },
            output_dir / "training_summary.json",
        )

    if evaluate_test_split:
        test_metrics, _, _ = evaluate_coco(
            model=model,
            loader=test_loader,
            dataset=test_dataset,
            device=device,
            score_threshold=score_threshold_eval,
        )
        result["test_metrics"] = test_metrics
        if save_artifacts:
            dump_json(test_metrics, output_dir / "test_metrics.json")

    return result


def save_trial_table(trial_rows: Sequence[Dict[str, Any]], output_path: str | Path) -> None:
    """Save trial summaries to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not trial_rows:
        return

    fieldnames = sorted({key for row in trial_rows for key in row.keys()})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trial_rows)


def save_optimization_plot(trial_rows: Sequence[Dict[str, Any]], output_path: str | Path) -> None:
    """Save a simple plot of objective value over Bayesian-search trials."""
    if not trial_rows:
        return

    x_values = [int(row["trial_index"]) for row in trial_rows]
    y_values = [float(row["objective_score"]) for row in trial_rows]
    best_so_far = np.maximum.accumulate(np.array(y_values, dtype=float))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x_values, y_values, marker="o", label="trial score")
    ax.plot(x_values, best_so_far, linestyle="--", label="best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation objective")
    ax.set_title("Bayesian search progress")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def trial_row_from_result(trial_index: int, params: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a trial result for CSV/JSON reporting."""
    best_row = result.get("best_row") or {}
    row: Dict[str, Any] = {
        "trial_index": trial_index,
        "objective_metric": result["objective_metric"],
        "objective_score": float(result["objective_score"]),
        "best_epoch": int(result["best_epoch"]),
        "epochs_completed": int(result["epochs_completed"]),
        "training_time_seconds": float(result["training_time_seconds"]),
    }
    for key, value in params.items():
        row[f"param::{key}"] = value
    for key, value in best_row.items():
        if key.startswith("valid_"):
            row[key] = value
    return row


def main() -> None:
    args = parse_args()
    base_config = load_yaml(args.config)
    bayes_cfg = merge_bayes_config(base_config, args)

    output_root = ensure_dir(resolve_working_path(args.output_dir))
    search_dir = ensure_dir(output_root / "bayes_search")
    trials_dir = ensure_dir(search_dir / "trials")

    resolved_overview = copy.deepcopy(base_config)
    resolved_overview["bayes_optimization"] = bayes_cfg
    dump_json(resolved_overview, search_dir / "resolved_search_config.json")
    save_yaml(resolved_overview, search_dir / "resolved_search_config.yaml")

    objective_metric = str(bayes_cfg.get("objective_metric", "mAP"))
    if objective_metric not in {"mAP", "mAP50", "mAP75", "AR_100", "precision", "recall", "f1"}:
        raise ValueError(
            "bayes_optimization.objective_metric must be one of: "
            "mAP, mAP50, mAP75, AR_100, precision, recall, f1."
        )

    search_params: Dict[str, Any] = copy.deepcopy(bayes_cfg["parameters"])
    dimensions = [
        SearchDimension(key=key, spec=spec)
        for key, spec in search_params.items()
        if str(spec["type"]).lower() != "match"
    ]

    optimizer = SimpleBayesianOptimizer(
        dimensions=dimensions,
        startup_trials=int(bayes_cfg["startup_trials"]),
        candidate_pool_size=int(bayes_cfg["candidate_pool_size"]),
        random_seed=int(base_config.get("seed", 42)),
    )

    device = torch.device(args.device)
    trial_rows: List[Dict[str, Any]] = []
    best_trial_index = -1
    best_score = float("-inf")
    best_params: Dict[str, Any] | None = None
    best_config: Dict[str, Any] | None = None

    for trial_index in range(1, int(bayes_cfg["trials"]) + 1):
        sampled_params = optimizer.suggest()
        trial_config = apply_trial_parameters(base_config, sampled_params, search_params)

        # Keep the search budget independent from the full training budget.
        trial_output_dir = ensure_dir(trials_dir / f"trial_{trial_index:03d}")
        save_yaml(trial_config, trial_output_dir / "trial_config.yaml")
        dump_json({"sampled_params": sampled_params}, trial_output_dir / "sampled_params.json")

        trial_seed = int(base_config.get("seed", 42))
        set_all_seeds(trial_seed)

        result = run_training_cycle(
            config=trial_config,
            coco_root=resolve_working_path(args.coco_root),
            device=device,
            output_dir=trial_output_dir,
            objective_metric=objective_metric,
            epochs_override=int(bayes_cfg["epochs_per_trial"]),
            save_artifacts=True,
            evaluate_test_split=False,
        )
        optimizer.observe(sampled_params, result["objective_score"])

        row = trial_row_from_result(trial_index=trial_index, params=sampled_params, result=result)
        trial_rows.append(row)
        save_trial_table(trial_rows, search_dir / "trial_results.csv")
        dump_json({"trials": trial_rows}, search_dir / "trial_results.json")
        save_optimization_plot(trial_rows, search_dir / "optimization_progress.png")

        current_score = float(result["objective_score"])
        if current_score > best_score:
            best_score = current_score
            best_trial_index = trial_index
            best_params = copy.deepcopy(sampled_params)
            best_config = copy.deepcopy(trial_config)
            dump_json(
                {
                    "trial_index": best_trial_index,
                    "objective_metric": objective_metric,
                    "objective_score": best_score,
                    "params": best_params,
                },
                search_dir / "best_trial.json",
            )
            save_yaml(best_config, search_dir / "best_config.yaml")

        print(
            f"[Bayes trial {trial_index:03d}] {objective_metric}={current_score:.4f} "
            f"best={best_score:.4f} (trial {best_trial_index:03d})"
        )

    if best_config is None or best_params is None:
        raise RuntimeError("Bayesian optimization completed without any successful trials.")

    if bool(bayes_cfg.get("refit_best", False)):
        refit_epochs = bayes_cfg.get("refit_epochs")
        if refit_epochs is None:
            refit_epochs = int(best_config["training"]["epochs"])

        refit_dir = ensure_dir(output_root / "training_best_bayes")
        save_yaml(best_config, refit_dir / "resolved_best_config.yaml")
        dump_json(
            {
                "source_trial": best_trial_index,
                "params": best_params,
                "objective_metric": objective_metric,
                "objective_score": best_score,
                "refit_epochs": int(refit_epochs),
            },
            refit_dir / "best_search_summary.json",
        )

        set_all_seeds(int(base_config.get("seed", 42)))
        refit_result = run_training_cycle(
            config=best_config,
            coco_root=resolve_working_path(args.coco_root),
            device=device,
            output_dir=refit_dir,
            objective_metric=objective_metric,
            epochs_override=int(refit_epochs),
            save_artifacts=True,
            evaluate_test_split=True,
        )
        dump_json(
            {
                "objective_metric": refit_result["objective_metric"],
                "objective_score": refit_result["objective_score"],
                "best_epoch": refit_result["best_epoch"],
                "epochs_completed": refit_result["epochs_completed"],
                "training_time_seconds": refit_result["training_time_seconds"],
                "test_metrics": refit_result.get("test_metrics", {}),
            },
            refit_dir / "refit_summary.json",
        )
        print(
            f"Refit best configuration complete. Best validation {objective_metric}="
            f"{float(refit_result['objective_score']):.4f} at epoch {int(refit_result['best_epoch']):03d}."
        )


if __name__ == "__main__":
    main()
