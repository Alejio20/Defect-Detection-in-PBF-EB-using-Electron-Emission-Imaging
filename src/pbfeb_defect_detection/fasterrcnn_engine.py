"""Training and evaluation helpers for Faster R-CNN.

This module groups every piece of training-loop machinery so the CLI scripts
stay short and declarative.  In order of appearance the public surface is:

* :func:`collate_fn`, :func:`move_targets_to_device`
    DataLoader plumbing for detection batches.
* :func:`train_one_epoch`
    Single-epoch training step with automatic mixed precision, gradient
    clipping, and loss aggregation.
* :func:`evaluate_losses`
    Compute validation losses without weight updates.  Keeps the model in
    train mode (under ``torch.no_grad``) so TorchVision still returns the
    loss dictionary.
* :func:`evaluate_coco`
    Run COCOeval and a precision / recall / F1 summary on a split.
* :func:`compute_curve_data`, :func:`compute_confusion_matrix`
    Helpers used by both the training loop and the evaluation script to
    render PR / F1 / P / R curves and detection confusion matrices.
* :func:`save_checkpoint`, :func:`save_metrics_csv`, :func:`save_training_curves`
    Persistence helpers for checkpoints and run artifacts.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from pycocotools.cocoeval import COCOeval
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from pbfeb_defect_detection.visualization import save_fasterrcnn_training_charts


def collate_fn(batch):
    """Custom collate function for object detection batches."""
    if len(batch[0]) == 3:
        images, targets, paths = zip(*batch)
        return list(images), list(targets), list(paths)
    images, targets = zip(*batch)
    return list(images), list(targets)


def move_targets_to_device(targets, device):
    """Move tensor values inside target dictionaries to the target device."""
    moved = []
    for target in targets:
        moved.append({
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in target.items()
        })
    return moved


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    scaler,
    epoch: int,
    grad_clip_norm: float = 5.0,
    print_freq: int = 20,
) -> Dict[str, float]:
    """Train the model for one epoch and return averaged loss values."""
    model.train()
    loss_sums: Dict[str, float] = {}
    num_batches = 0

    progress = tqdm(loader, desc=f"Train epoch {epoch}", leave=False)
    for step, (images, targets) in enumerate(progress, start=1):
        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=(scaler is not None)):
            loss_dict = model(images, targets)
            total_loss = sum(loss_dict.values())

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Non-finite loss encountered: {float(total_loss):.6f}")

        if scaler is not None:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

        batch_loss_dict = {name: float(value.detach().cpu()) for name, value in loss_dict.items()}
        batch_loss_dict["total_loss"] = float(total_loss.detach().cpu())

        for key, value in batch_loss_dict.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + value

        num_batches += 1

        if step % max(print_freq, 1) == 0:
            progress.set_postfix(total_loss=batch_loss_dict["total_loss"])

    return {key: value / max(num_batches, 1) for key, value in loss_sums.items()}


def evaluate_losses(
    model,
    loader,
    device,
    amp: bool = False,
    split_name: str = "valid",
) -> Dict[str, float]:
    """Measure validation losses without updating model weights."""
    was_training = model.training
    # TorchVision detection models only return a loss dictionary in training
    # mode, so keep the model in train mode here while gradients stay disabled.
    model.train()
    loss_sums: Dict[str, float] = {}
    num_batches = 0

    with torch.no_grad():
        progress = tqdm(loader, desc=f"Losses {split_name}", leave=False)
        for batch in progress:
            if len(batch) == 3:
                images, targets, _ = batch
            else:
                images, targets = batch

            images = [image.to(device) for image in images]
            targets = move_targets_to_device(targets, device)

            with torch.autocast(device_type=device.type, enabled=amp):
                loss_dict = model(images, targets)
                total_loss = sum(loss_dict.values())

            batch_loss_dict = {name: float(value.detach().cpu()) for name, value in loss_dict.items()}
            batch_loss_dict["total_loss"] = float(total_loss.detach().cpu())

            for key, value in batch_loss_dict.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + value

            num_batches += 1
            progress.set_postfix(total_loss=batch_loss_dict["total_loss"])

    if was_training:
        model.train()
    else:
        model.eval()

    return {key: value / max(num_batches, 1) for key, value in loss_sums.items()}


def predictions_to_coco_results(outputs, targets, dataset, score_threshold: float) -> List[dict]:
    """Convert model outputs into COCOeval-compatible results."""
    results = []
    for output, target in zip(outputs, targets):
        image_id = int(target["image_id"].item())
        boxes = output["boxes"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()

        for box, label, score in zip(boxes, labels, scores):
            if float(score) < score_threshold:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            # COCOeval expects boxes in xywh format, not xyxy.
            results.append({
                "image_id": image_id,
                "category_id": dataset.label_to_coco_id[int(label)],
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": float(score),
            })
    return results


def _compute_per_class_ap(coco_eval, dataset) -> Dict[str, float]:
    """Compute per-class AP@[0.50:0.95] from COCOeval precision tensors."""
    precision = coco_eval.eval["precision"]  # shape: [T, R, K, A, M]
    per_class = {}
    for class_index, class_name in dataset.label_to_name.items():
        # COCO precision tensors are indexed by foreground classes only, while
        # the dataset label mapping starts at 1 because 0 is reserved for background.
        class_slot = class_index - 1
        class_precision = precision[:, :, class_slot, 0, -1]
        valid = class_precision[class_precision > -1]
        per_class[f"AP_{class_name}"] = float(valid.mean()) if valid.size else 0.0
    return per_class


def _collect_predictions(model, loader, device, split_name: str = "eval"):
    """Run inference and collect per-image predictions and targets as numpy arrays."""
    model.eval()
    all_predictions: List[Dict[str, np.ndarray]] = []
    all_targets: List[Dict[str, object]] = []

    with torch.no_grad():
        progress = tqdm(loader, desc=f"Evaluate {split_name}", leave=False)
        for batch in progress:
            if len(batch) == 3:
                images, targets, _ = batch
            else:
                images, targets = batch

            images = [image.to(device) for image in images]
            outputs = model(images)

            for output, target in zip(outputs, targets):
                all_predictions.append({
                    "boxes": output["boxes"].detach().cpu().numpy(),
                    "labels": output["labels"].detach().cpu().numpy(),
                    "scores": output["scores"].detach().cpu().numpy(),
                })
                all_targets.append({
                    "boxes": target["boxes"].numpy(),
                    "labels": target["labels"].numpy(),
                    "image_id": int(target["image_id"].item()),
                })

    return all_predictions, all_targets


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute the IoU matrix between two sets of xyxy boxes.

    Returns an [N, M] matrix where entry (i, j) is IoU(boxes_a[i], boxes_b[j]).
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection

    return intersection / np.maximum(union, 1e-7)


def _per_class_tp_data(
    predictions: List[Dict[str, np.ndarray]],
    targets: List[Dict[str, object]],
    class_label: int,
    iou_threshold: float,
) -> Dict[str, object]:
    """Match predictions to ground-truth boxes for a single class.

    Returns a dict with ``scores`` (float array), ``tp`` (bool array) and
    ``num_gt`` (int) for downstream precision-recall computation.
    """
    all_scores: List[float] = []
    all_tp: List[bool] = []
    total_gt = 0

    for pred, tgt in zip(predictions, targets):
        pred_mask = pred["labels"] == class_label
        gt_mask = tgt["labels"] == class_label

        p_boxes = pred["boxes"][pred_mask]
        p_scores = pred["scores"][pred_mask]
        g_boxes = tgt["boxes"][gt_mask]

        total_gt += len(g_boxes)

        if len(p_boxes) == 0:
            continue

        if len(g_boxes) == 0:
            all_scores.extend(p_scores.tolist())
            all_tp.extend([False] * len(p_boxes))
            continue

        iou = _iou_matrix(p_boxes, g_boxes)
        order = np.argsort(-p_scores)
        matched: set = set()

        for pidx in order:
            best_iou = 0.0
            best_gt = -1
            for gidx in range(len(g_boxes)):
                if gidx in matched:
                    continue
                if iou[pidx, gidx] > best_iou:
                    best_iou = iou[pidx, gidx]
                    best_gt = gidx

            all_scores.append(float(p_scores[pidx]))
            if best_gt >= 0 and best_iou >= iou_threshold:
                all_tp.append(True)
                matched.add(best_gt)
            else:
                all_tp.append(False)

    return {
        "scores": np.array(all_scores),
        "tp": np.array(all_tp, dtype=bool),
        "num_gt": total_gt,
    }


def _compute_precision_recall_summary(
    predictions: List[Dict[str, np.ndarray]],
    targets: List[Dict[str, object]],
    label_to_name: Dict[int, str],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute overall precision, recall, and F1 at the F1-maximizing threshold.

    Predictions and ground truths are matched per class at the given IoU
    threshold.  The returned values correspond to the operating point that
    maximises the combined (micro-averaged) F1 score.
    """
    combined_scores: List[float] = []
    combined_tp: List[bool] = []
    combined_gt = 0

    for class_label in sorted(label_to_name.keys()):
        data = _per_class_tp_data(predictions, targets, class_label, iou_threshold)
        combined_scores.extend(data["scores"].tolist())
        combined_tp.extend(data["tp"].tolist())
        combined_gt += data["num_gt"]

    if not combined_scores or combined_gt == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    scores_arr = np.array(combined_scores)
    tp_arr = np.array(combined_tp)

    order = np.argsort(-scores_arr)
    tp_sorted = tp_arr[order]

    cum_tp = np.cumsum(tp_sorted).astype(float)
    cum_fp = np.cumsum(~tp_sorted).astype(float)

    precision_curve = cum_tp / (cum_tp + cum_fp)
    recall_curve = cum_tp / combined_gt
    f1_curve = 2 * precision_curve * recall_curve / np.maximum(
        precision_curve + recall_curve, 1e-7,
    )

    best_idx = int(np.argmax(f1_curve))
    return {
        "precision": float(precision_curve[best_idx]),
        "recall": float(recall_curve[best_idx]),
        "f1": float(f1_curve[best_idx]),
    }


def compute_curve_data(
    predictions: List[Dict[str, np.ndarray]],
    targets: List[Dict[str, object]],
    label_to_name: Dict[int, str],
    iou_threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute precision-recall curve data for each class and overall.

    Returns a dict with two keys:

    * ``per_class`` -- ``{class_name: {"precision": [...], "recall": [...],
      "f1": [...], "confidence": [...]}}``
    * ``overall`` -- same structure aggregated across all classes.
    """
    per_class: Dict[str, Dict[str, list]] = {}
    combined_scores: List[float] = []
    combined_tp: List[bool] = []
    combined_gt = 0

    for class_label, class_name in sorted(label_to_name.items()):
        data = _per_class_tp_data(predictions, targets, class_label, iou_threshold)

        combined_scores.extend(data["scores"].tolist())
        combined_tp.extend(data["tp"].tolist())
        combined_gt += data["num_gt"]

        if len(data["scores"]) == 0:
            per_class[class_name] = {
                "precision": [], "recall": [], "f1": [], "confidence": [],
            }
            continue

        order = np.argsort(-data["scores"])
        s_sorted = data["scores"][order]
        tp_sorted = data["tp"][order]

        cum_tp = np.cumsum(tp_sorted).astype(float)
        cum_fp = np.cumsum(~tp_sorted).astype(float)
        prec = cum_tp / (cum_tp + cum_fp)
        rec = cum_tp / max(data["num_gt"], 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-7)

        per_class[class_name] = {
            "precision": prec.tolist(),
            "recall": rec.tolist(),
            "f1": f1.tolist(),
            "confidence": s_sorted.tolist(),
        }

    if combined_scores:
        s = np.array(combined_scores)
        t = np.array(combined_tp)
        order = np.argsort(-s)
        s_sorted = s[order]
        tp_sorted = t[order]

        cum_tp = np.cumsum(tp_sorted).astype(float)
        cum_fp = np.cumsum(~tp_sorted).astype(float)
        prec = cum_tp / (cum_tp + cum_fp)
        rec = cum_tp / max(combined_gt, 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-7)

        overall = {
            "precision": prec.tolist(),
            "recall": rec.tolist(),
            "f1": f1.tolist(),
            "confidence": s_sorted.tolist(),
        }
    else:
        overall = {"precision": [], "recall": [], "f1": [], "confidence": []}

    return {"per_class": per_class, "overall": overall}


def compute_confusion_matrix(
    predictions: List[Dict[str, np.ndarray]],
    targets: List[Dict[str, object]],
    label_to_name: Dict[int, str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Compute a detection confusion matrix.

    Returns an ``(N+1) x (N+1)`` integer matrix where *N* is the number of
    foreground classes.  Rows represent true (ground-truth) classes and columns
    represent predicted classes.  The last row/column corresponds to
    *background* and captures false positives (last row) and false negatives
    (last column).

    Foreground classes are ordered by ascending label key so that the matrix
    indices match the order of ``sorted(label_to_name.keys())``.
    """
    sorted_labels = sorted(label_to_name.keys())
    label_to_idx = {label: idx for idx, label in enumerate(sorted_labels)}
    num_fg = len(sorted_labels)
    bg_idx = num_fg
    matrix = np.zeros((num_fg + 1, num_fg + 1), dtype=int)

    for pred, tgt in zip(predictions, targets):
        keep = pred["scores"] >= conf_threshold
        det_boxes = pred["boxes"][keep]
        det_labels = pred["labels"][keep]
        gt_boxes = tgt["boxes"]
        gt_labels = tgt["labels"]

        if len(det_boxes) == 0 and len(gt_boxes) == 0:
            continue

        if len(gt_boxes) == 0:
            for det_label in det_labels:
                idx = label_to_idx.get(int(det_label))
                if idx is not None:
                    matrix[bg_idx, idx] += 1
            continue

        if len(det_boxes) == 0:
            for gt_label in gt_labels:
                idx = label_to_idx.get(int(gt_label))
                if idx is not None:
                    matrix[idx, bg_idx] += 1
            continue

        iou = _iou_matrix(det_boxes, gt_boxes)
        det_indices, gt_indices = np.where(iou >= iou_threshold)

        det_matched: set = set()
        gt_matched: set = set()

        if len(det_indices) > 0:
            iou_values = iou[det_indices, gt_indices]
            order = np.argsort(-iou_values)
            det_indices = det_indices[order]
            gt_indices = gt_indices[order]

            for di, gi in zip(det_indices, gt_indices):
                di_int, gi_int = int(di), int(gi)
                if di_int in det_matched or gi_int in gt_matched:
                    continue
                det_matched.add(di_int)
                gt_matched.add(gi_int)

                gt_idx = label_to_idx.get(int(gt_labels[gi_int]))
                det_idx = label_to_idx.get(int(det_labels[di_int]))
                if gt_idx is not None and det_idx is not None:
                    matrix[gt_idx, det_idx] += 1

        for di in range(len(det_boxes)):
            if di not in det_matched:
                idx = label_to_idx.get(int(det_labels[di]))
                if idx is not None:
                    matrix[bg_idx, idx] += 1

        for gi in range(len(gt_boxes)):
            if gi not in gt_matched:
                idx = label_to_idx.get(int(gt_labels[gi]))
                if idx is not None:
                    matrix[idx, bg_idx] += 1

    return matrix


def evaluate_coco(model, loader, dataset, device, score_threshold: float = 0.05):
    """Run COCO evaluation on a dataset split.

    Returns ``(metrics, predictions, targets)`` where *predictions* and
    *targets* are lists of per-image dicts with numpy arrays, suitable for
    downstream precision-recall and confusion-matrix computation.
    """
    predictions, targets = _collect_predictions(model, loader, device, dataset.split)

    all_results: List[dict] = []
    for pred, tgt in zip(predictions, targets):
        image_id = tgt["image_id"]
        for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
            if float(score) < score_threshold:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            all_results.append({
                "image_id": image_id,
                "category_id": dataset.label_to_coco_id[int(label)],
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": float(score),
            })

    if not all_results:
        metrics: Dict[str, float] = {
            "mAP": 0.0,
            "mAP50": 0.0,
            "mAP75": 0.0,
            "AR_100": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }
        for label, name in dataset.label_to_name.items():
            metrics[f"AP_{name}"] = 0.0
        return metrics, predictions, targets

    coco_dt = dataset.coco.loadRes(all_results)
    coco_eval = COCOeval(dataset.coco, coco_dt, iouType="bbox")
    coco_eval.params.imgIds = dataset.image_ids
    coco_eval.params.catIds = [dataset.name_to_coco_id[name] for name in dataset.class_names]
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    metrics = {
        "mAP": float(coco_eval.stats[0]),
        "mAP50": float(coco_eval.stats[1]),
        "mAP75": float(coco_eval.stats[2]),
        "AR_100": float(coco_eval.stats[8]),
    }
    metrics.update(_compute_per_class_ap(coco_eval, dataset))

    pr_summary = _compute_precision_recall_summary(
        predictions, targets, dataset.label_to_name,
    )
    metrics.update(pr_summary)

    return metrics, predictions, targets


def save_metrics_csv(history: List[Dict[str, float]], output_path: str | Path) -> None:
    """Save epoch-wise history to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        return

    # Keep column order deterministic so CSV diffs stay readable across runs.
    fieldnames = sorted({key for row in history for key in row.keys()})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_training_curves(history: List[Dict[str, float]], output_dir: str | Path) -> None:
    """Save separate Faster R-CNN training charts."""
    save_fasterrcnn_training_charts(history=history, output_dir=output_dir)


def save_checkpoint(model, optimizer, scheduler, epoch: int, metrics: Dict[str, float], path: str | Path) -> None:
    """Persist a training checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )
