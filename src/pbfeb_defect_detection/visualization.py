"""Visualization utilities for qualitative inspection and training charts.

This module covers three families of plotting helpers, all of which are
intentionally shared between the YOLO and Faster R-CNN pipelines so the two
detector families produce comparable artifacts:

1. **Prediction overlays.** :func:`draw_boxes` and :func:`save_prediction_image`
   render detection boxes with consistent per-class colors, configurable
   labels (name / score / both), and a safe label-placement heuristic that
   keeps the text on-image when possible.
2. **Evaluation curves and confusion matrices.**
   :func:`save_pr_curve_plot`, :func:`save_f1_confidence_plot`,
   :func:`save_precision_confidence_plot`, :func:`save_recall_confidence_plot`
   and :func:`save_confusion_matrix_plot` reproduce the standard set of plots
   that Ultralytics generates for YOLO validation, so Faster R-CNN gets the
   same visual diagnostics.
3. **Training charts.** :func:`save_fasterrcnn_training_charts` and
   :func:`save_yolo_training_charts` emit a focused chart per metric (instead
   of Ultralytics' single combined dashboard).  A history-format auto-detect
   (:func:`infer_history_format`) lets :func:`save_training_charts_from_csv`
   accept either YOLO's ``results.csv`` or Faster R-CNN's
   ``training_history.csv`` transparently.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    """Try to load a scalable font; fall back gracefully if needed."""
    font_candidates = [
        "DejaVuSans.ttf",
        "Arial.ttf",
        "arial.ttf",
        "SegoeUI.ttf",
        "segoeui.ttf",
        "Calibri.ttf",
        "calibri.ttf",
    ]
    windows_fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

    for candidate in font_candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            pass

        try:
            return ImageFont.truetype(str(windows_fonts_dir / candidate), size=size)
        except Exception:
            pass

    return ImageFont.load_default()


def _clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp a value to an inclusive range."""
    return max(minimum, min(value, maximum))


def _measure_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    """Measure label size in pixels."""
    left, top, right, bottom = draw.textbbox((0, 0), text=text, font=font)
    return right - left, bottom - top


def _label_origin(
    image_size: tuple[int, int],
    box: Sequence[float],
    label_size: tuple[int, int],
    padding: int,
    label_position: str,
) -> tuple[int, int]:
    """Choose a label anchor that avoids covering the box when possible."""
    x1, y1, x2, y2 = box
    image_width, image_height = image_size
    label_width = label_size[0] + (2 * padding)
    label_height = label_size[1] + (2 * padding)

    if label_position == "outside":
        candidates = [
            (x1, y1 - label_height - 2),
            (x1, y2 + 2),
            (x2 - label_width, y1 - label_height - 2),
            (x2 - label_width, y2 + 2),
        ]
        for candidate_x, candidate_y in candidates:
            if (
                candidate_x >= 0
                and candidate_y >= 0
                and candidate_x + label_width <= image_width
                and candidate_y + label_height <= image_height
            ):
                return int(round(candidate_x)), int(round(candidate_y))

    clamped_x = _clamp(x1, 0, max(image_width - label_width, 0))
    clamped_y = _clamp(y1, 0, max(image_height - label_height, 0))
    return int(round(clamped_x)), int(round(clamped_y))


def draw_boxes(
    image: Image.Image,
    boxes: np.ndarray,
    labels: Sequence[int],
    scores: Sequence[float] | None,
    label_to_name: Dict[int, str],
    label_to_color: Dict[int, tuple[int, int, int]] | None = None,
    color: tuple[int, int, int] = (255, 0, 0),
    show_labels: bool = True,
    label_mode: str = "name_score",
    label_position: str = "inside",
    show_label_background: bool = True,
    font_size: int = 8,
    label_padding: int = 1,
    label_radius: int = 1,
    box_width: int = 2,
) -> Image.Image:
    """Draw detection boxes and labels onto a copy of the image.

    Parameters
    ----------
    image:
        The PIL image to annotate.
    boxes:
        Array of shape [N, 4] in xyxy format.
    labels:
        Integer labels for each box.
    scores:
        Optional confidence scores. If provided, they are rendered with the label.
    label_to_name:
        Mapping from integer label IDs to readable class names.
    label_to_color:
        Optional mapping from integer label IDs to RGB colors.
    color:
        Fallback RGB outline color when a class-specific color is not provided.
    show_labels:
        Whether to render text labels.
    label_mode:
        Text content mode: `name`, `score`, or `name_score`.
    label_position:
        Where labels should be placed relative to the detection box.
    show_label_background:
        Whether to draw a filled background behind the label text.
    font_size:
        Label font size in pixels.
    label_padding:
        Padding around the label text in pixels.
    label_radius:
        Corner radius for the label background box.
    box_width:
        Detection box stroke width.
    """
    annotated = image.copy().convert("RGBA")
    box_draw = ImageDraw.Draw(annotated)
    # Render labels on a separate transparent layer so the semi-transparent
    # background can be composited cleanly over the image afterwards.
    label_overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
    label_draw = ImageDraw.Draw(label_overlay)
    font = _load_font(size=font_size)

    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in box]
        class_label = int(labels[index])
        class_name = label_to_name.get(class_label, f"class_{class_label}")
        box_color = (label_to_color or {}).get(class_label, color)
        box_draw.rectangle((x1, y1, x2, y2), outline=(*box_color, 255), width=box_width)

        if show_labels:
            if label_mode == "score":
                text = f"{float(scores[index]):.2f}" if scores is not None else ""
            elif label_mode == "name":
                text = class_name
            else:
                text = class_name if scores is None else f"{class_name} {float(scores[index]):.2f}"

            if not text:
                continue

            text_size = _measure_text(label_draw, text=text, font=font)
            label_x, label_y = _label_origin(
                image_size=annotated.size,
                box=(x1, y1, x2, y2),
                label_size=text_size,
                padding=label_padding,
                label_position=label_position,
            )
            label_right = label_x + text_size[0] + (2 * label_padding)
            label_bottom = label_y + text_size[1] + (2 * label_padding)
            if show_label_background:
                label_draw.rounded_rectangle(
                    (label_x, label_y, label_right, label_bottom),
                    fill=(*box_color, 200),
                    radius=label_radius,
                )
            label_draw.text(
                (label_x + label_padding, label_y + label_padding),
                text=text,
                fill=(*box_color, 255) if not show_label_background else (255, 255, 255, 255),
                stroke_width=1 if not show_label_background else 0,
                stroke_fill=(0, 0, 0, 255),
                font=font,
            )

    return Image.alpha_composite(annotated, label_overlay).convert("RGB")


def save_prediction_image(
    image_path: str | Path,
    boxes: np.ndarray,
    labels: Sequence[int],
    scores: Sequence[float] | None,
    label_to_name: Dict[int, str],
    output_path: str | Path,
    label_to_color: Dict[int, tuple[int, int, int]] | None = None,
    show_labels: bool = True,
    label_mode: str = "name_score",
    label_position: str = "inside",
    show_label_background: bool = True,
    font_size: int = 14,
    label_padding: int = 1,
    label_radius: int = 1,
    box_width: int = 2,
) -> None:
    """Save a prediction overlay image to disk."""
    image = Image.open(image_path).convert("RGB")
    rendered = draw_boxes(
        image=image,
        boxes=boxes,
        labels=labels,
        scores=scores,
        label_to_name=label_to_name,
        label_to_color=label_to_color,
        show_labels=show_labels,
        label_mode=label_mode,
        label_position=label_position,
        show_label_background=show_label_background,
        font_size=font_size,
        label_padding=label_padding,
        label_radius=label_radius,
        box_width=box_width,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    rendered.save(output_path)


def save_confusion_matrix_plot(
    matrix: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
    normalize: bool = False,
) -> None:
    """Save a detection confusion matrix as a heatmap image.

    *matrix* is an ``(N+1) x (N+1)`` array where the first *N* rows/columns
    correspond to the foreground ``class_names`` and the last row/column is
    the *background* bin (false positives / false negatives).
    """
    labels = list(class_names) + ["background"]

    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True).astype(float)
        plot_data = np.divide(
            matrix.astype(float), row_sums,
            out=np.zeros_like(matrix, dtype=float),
            where=row_sums > 0,
        )
    else:
        plot_data = matrix.astype(float)

    size = max(6, 4 + len(labels) * 0.6)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(plot_data, cmap="Blues", aspect="auto")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    title = "Confusion Matrix (Normalized)" if normalize else "Confusion Matrix"
    ax.set_title(title)

    thresh = plot_data.max() / 2.0
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = plot_data[i, j]
            text = f"{value:.2f}" if normalize else f"{int(matrix[i, j])}"
            ax.text(
                j, i, text,
                ha="center", va="center",
                color="white" if value > thresh else "black",
                fontsize=10,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_curve_plot(
    curve_data: Dict[str, object],
    output_path: str | Path,
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    title: str,
) -> None:
    """Save a curve plot with per-class lines and a bold overall line."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for class_name, data in curve_data.get("per_class", {}).items():
        x_vals = data.get(x_key, [])
        y_vals = data.get(y_key, [])
        if x_vals and y_vals:
            ax.plot(x_vals, y_vals, linewidth=1, label=class_name, alpha=0.7)

    overall = curve_data.get("overall", {})
    x_all = overall.get(x_key, [])
    y_all = overall.get(y_key, [])
    if x_all and y_all:
        y_arr = np.array(y_all)
        peak = float(np.max(y_arr)) if len(y_arr) > 0 else 0.0
        ax.plot(
            x_all, y_all,
            linewidth=2, color="blue", linestyle="--",
            label=f"all classes {peak:.2f}",
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_pr_curve_plot(curve_data: Dict[str, object], output_path: str | Path) -> None:
    """Save a precision-recall curve."""
    _save_curve_plot(
        curve_data, output_path,
        x_key="recall", y_key="precision",
        xlabel="Recall", ylabel="Precision",
        title="Precision-Recall Curve",
    )


def save_f1_confidence_plot(curve_data: Dict[str, object], output_path: str | Path) -> None:
    """Save an F1 vs confidence curve."""
    _save_curve_plot(
        curve_data, output_path,
        x_key="confidence", y_key="f1",
        xlabel="Confidence", ylabel="F1",
        title="F1-Confidence Curve",
    )


def save_precision_confidence_plot(curve_data: Dict[str, object], output_path: str | Path) -> None:
    """Save a precision vs confidence curve."""
    _save_curve_plot(
        curve_data, output_path,
        x_key="confidence", y_key="precision",
        xlabel="Confidence", ylabel="Precision",
        title="Precision-Confidence Curve",
    )


def save_recall_confidence_plot(curve_data: Dict[str, object], output_path: str | Path) -> None:
    """Save a recall vs confidence curve."""
    _save_curve_plot(
        curve_data, output_path,
        x_key="confidence", y_key="recall",
        xlabel="Confidence", ylabel="Recall",
        title="Recall-Confidence Curve",
    )


def save_fasterrcnn_evaluation_plots(
    curve_data: Dict[str, object],
    confusion_mat: np.ndarray,
    class_names: Sequence[str],
    output_dir: str | Path,
) -> List[Path]:
    """Save all detection evaluation artifacts (curves + confusion matrices).

    This produces the same set of plots that Ultralytics generates for YOLO
    validation: PR curve, F1/P/R-confidence curves, and a confusion matrix
    (both raw counts and normalised).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for func, filename in [
        (save_pr_curve_plot, "PR_curve.png"),
        (save_f1_confidence_plot, "F1_curve.png"),
        (save_precision_confidence_plot, "P_curve.png"),
        (save_recall_confidence_plot, "R_curve.png"),
    ]:
        path = output_dir / filename
        try:
            func(curve_data, path)
            saved.append(path)
        except Exception:
            pass

    for normalize, filename in [
        (False, "confusion_matrix.png"),
        (True, "confusion_matrix_normalized.png"),
    ]:
        path = output_dir / filename
        try:
            save_confusion_matrix_plot(confusion_mat, class_names, path, normalize=normalize)
            saved.append(path)
        except Exception:
            pass

    return saved


def load_numeric_history_csv(path: str | Path) -> List[Dict[str, float]]:
    """Load a CSV training-history file into numeric rows."""
    path = Path(path)
    rows: List[Dict[str, float]] = []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            row: Dict[str, float] = {}
            for key, value in raw_row.items():
                if key is None:
                    continue

                cleaned_key = key.strip()
                cleaned_value = value.strip() if isinstance(value, str) else value

                if cleaned_value in (None, ""):
                    row[cleaned_key] = np.nan
                    continue

                try:
                    row[cleaned_key] = float(cleaned_value)
                except (TypeError, ValueError):
                    # Ignore non-numeric columns such as experiment names or timestamps.
                    continue

            if row:
                rows.append(row)

    return rows


def infer_history_format(path: str | Path) -> str:
    """Infer the training-history format from CSV column names."""
    history = load_numeric_history_csv(path)
    if not history:
        raise ValueError(f"No rows found in history file: {path}")

    columns = set(history[0].keys())
    if any(column.startswith("train_") or column.startswith("valid_") for column in columns):
        return "fasterrcnn"
    if any(column.startswith("train/") or column.startswith("metrics/") for column in columns):
        return "yolo"

    raise ValueError(
        "Could not infer history format from CSV columns. "
        "Expected Faster R-CNN columns like 'train_total_loss' or YOLO columns like 'metrics/mAP50(B)'."
    )


def resolve_history_source(source: str | Path) -> Path:
    """Resolve a run directory or CSV path to the most likely history file."""
    source = Path(source)
    if source.is_file():
        if source.suffix.lower() != ".csv":
            raise ValueError(f"Expected a CSV file, got: {source}")
        return source

    if not source.exists():
        raise FileNotFoundError(f"Could not find training source: {source}")

    direct_candidates = [source / "training_history.csv", source / "results.csv"]
    for candidate in direct_candidates:
        if candidate.exists():
            return candidate

    recursive_candidates = sorted({
        *source.rglob("training_history.csv"),
        *source.rglob("results.csv"),
    })
    if len(recursive_candidates) == 1:
        return recursive_candidates[0]
    if len(recursive_candidates) > 1:
        candidate_list = "\n".join(f"- {candidate}" for candidate in recursive_candidates[:10])
        raise ValueError(
            f"Multiple history files were found under {source}. Please pass one explicitly.\n{candidate_list}"
        )

    raise FileNotFoundError(
        f"No training history CSV found under {source}. Expected 'training_history.csv' or 'results.csv'."
    )


def _history_epochs(history: List[Dict[str, float]]) -> List[float]:
    """Return epoch values from the history, falling back to 1-based indices."""
    if history and "epoch" in history[0]:
        return [row.get("epoch", float(index + 1)) for index, row in enumerate(history)]
    return [float(index + 1) for index in range(len(history))]


def _series_values(history: List[Dict[str, float]], key: str) -> List[float]:
    """Extract one metric series from the numeric history rows."""
    return [row.get(key, np.nan) for row in history]


def _has_finite_values(values: Sequence[float]) -> bool:
    """Return whether the plotted series contains at least one finite value."""
    return bool(values) and not np.all(np.isnan(np.asarray(values, dtype=float)))


def _save_line_chart(
    history: List[Dict[str, float]],
    output_path: str | Path,
    title: str,
    series_specs: List[tuple[str, str]],
    ylabel: str = "Value",
) -> bool:
    """Save one focused training chart and return whether anything was written."""
    if not history:
        return False

    epochs = _history_epochs(history)
    available_series = []
    for key, label in series_specs:
        values = _series_values(history, key)
        if _has_finite_values(values):
            available_series.append((label, values))

    if not available_series:
        return False

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, values in available_series:
        ax.plot(epochs, values, linewidth=2, label=label)

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if len(available_series) > 1:
        ax.legend(frameon=False)

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return True


def save_fasterrcnn_training_charts(history: List[Dict[str, float]], output_dir: str | Path) -> List[Path]:
    """Save separate Faster R-CNN training charts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    chart_specs = [
        (
            "total_loss_train_vs_valid.png",
            "Total Loss: Train vs Validation",
            [("train_total_loss", "Train"), ("valid_total_loss", "Validation")],
            "Loss",
        ),
        (
            "classifier_loss_train_vs_valid.png",
            "Classifier Loss: Train vs Validation",
            [("train_loss_classifier", "Train"), ("valid_loss_classifier", "Validation")],
            "Loss",
        ),
        (
            "box_reg_loss_train_vs_valid.png",
            "Box Regression Loss: Train vs Validation",
            [("train_loss_box_reg", "Train"), ("valid_loss_box_reg", "Validation")],
            "Loss",
        ),
        (
            "objectness_loss_train_vs_valid.png",
            "Objectness Loss: Train vs Validation",
            [("train_loss_objectness", "Train"), ("valid_loss_objectness", "Validation")],
            "Loss",
        ),
        (
            "rpn_box_reg_loss_train_vs_valid.png",
            "RPN Box Regression Loss: Train vs Validation",
            [("train_loss_rpn_box_reg", "Train"), ("valid_loss_rpn_box_reg", "Validation")],
            "Loss",
        ),
        (
            "validation_map_metrics.png",
            "Validation Detection Metrics",
            [("valid_mAP", "mAP"), ("valid_mAP50", "mAP50"), ("valid_mAP75", "mAP75")],
            "Score",
        ),
        (
            "validation_ar100.png",
            "Validation AR_100",
            [("valid_AR_100", "AR_100")],
            "Score",
        ),
        (
            "learning_rate.png",
            "Learning Rate",
            [("lr", "Learning rate")],
            "Learning rate",
        ),
        (
            "precision_recall_f1.png",
            "Precision, Recall & F1",
            [("valid_precision", "Precision"), ("valid_recall", "Recall"), ("valid_f1", "F1")],
            "Score",
        ),
        (
            "validation_metric.png",
            "Validation Metric",
            [("valid_precision", "Precision"), ("valid_recall", "Recall"), ("valid_mAP", "mAP"), ("valid_mAP50", "mAP50"), ("valid_mAP75", "mAP75"), ("valid_AR_100", "AR_100")],
            "Score",
        )
    ]

    for filename, title, series_specs, ylabel in chart_specs:
        output_path = output_dir / filename
        if _save_line_chart(history=history, output_path=output_path, title=title, series_specs=series_specs, ylabel=ylabel):
            saved_paths.append(output_path)

    per_class_keys = sorted({key for row in history for key in row.keys() if key.startswith("valid_AP_")})
    per_class_path = output_dir / "validation_per_class_ap.png"
    if _save_line_chart(
        history=history,
        output_path=per_class_path,
        title="Validation Per-Class AP",
        series_specs=[(key, key.removeprefix("valid_AP_")) for key in per_class_keys],
        ylabel="AP",
    ):
        saved_paths.append(per_class_path)

    return saved_paths


def save_yolo_training_charts(history: List[Dict[str, float]], output_dir: str | Path) -> List[Path]:
    """Save separate YOLO training charts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    chart_specs = [
        (
            "box_loss_train_vs_val.png",
            "Box Loss: Train vs Validation",
            [("train/box_loss", "Train"), ("val/box_loss", "Validation")],
            "Loss",
        ),
        (
            "cls_loss_train_vs_val.png",
            "Classification Loss: Train vs Validation",
            [("train/cls_loss", "Train"), ("val/cls_loss", "Validation")],
            "Loss",
        ),
        (
            "dfl_loss_train_vs_val.png",
            "DFL Loss: Train vs Validation",
            [("train/dfl_loss", "Train"), ("val/dfl_loss", "Validation")],
            "Loss",
        ),
        (
            "precision.png",
            "Validation Precision",
            [("metrics/precision(B)", "Precision")],
            "Score",
        ),
        (
            "recall.png",
            "Validation Recall",
            [("metrics/recall(B)", "Recall")],
            "Score",
        ),
        (
            "map50.png",
            "Validation mAP50",
            [("metrics/mAP50(B)", "mAP50")],
            "Score",
        ),
        (
            "map50_95.png",
            "Validation mAP50-95",
            [("metrics/mAP50-95(B)", "mAP50-95")],
            "Score",
        ),
        (
            "learning_rate.png",
            "Learning Rate",
            [("lr/pg0", "pg0"), ("lr/pg1", "pg1"), ("lr/pg2", "pg2")],
            "Learning rate",
        ),
        (
            "validation_metrics.png",
            "Validation Metrics",
            [("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall"), ("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95")],
            "Score",
        )
    ]

    for filename, title, series_specs, ylabel in chart_specs:
        output_path = output_dir / filename
        if _save_line_chart(history=history, output_path=output_path, title=title, series_specs=series_specs, ylabel=ylabel):
            saved_paths.append(output_path)

    return saved_paths


def save_training_charts_from_csv(
    history_csv: str | Path,
    output_dir: str | Path | None = None,
) -> tuple[str, List[Path]]:
    """Generate separate training charts from a CSV history file."""
    history_csv = Path(history_csv)
    history = load_numeric_history_csv(history_csv)
    history_format = infer_history_format(history_csv)

    if output_dir is None:
        output_dir = history_csv.parent / "training_charts"

    if history_format == "fasterrcnn":
        saved_paths = save_fasterrcnn_training_charts(history=history, output_dir=output_dir)
    elif history_format == "yolo":
        saved_paths = save_yolo_training_charts(history=history, output_dir=output_dir)
    else:
        raise ValueError(f"Unsupported history format: {history_format}")

    return history_format, saved_paths
