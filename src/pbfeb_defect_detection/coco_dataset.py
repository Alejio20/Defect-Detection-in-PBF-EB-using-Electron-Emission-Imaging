"""COCO dataset loader tailored to the uploaded PBF-EB export.

The dataset wrapper makes three project-specific safety guarantees:

1. Only the configured target classes (``pore`` and ``swelling``) are kept.
   Any extra metadata categories such as ``defect`` are silently filtered out.
2. The remaining class IDs are remapped to **contiguous** TorchVision labels
   starting at 1 (0 is reserved for background).  The reverse mapping is kept
   on the instance so predictions can be converted back to the original COCO
   IDs for COCOeval.
3. Bounding boxes are clipped to image bounds and converted from COCO's
   ``[x, y, w, h]`` format to TorchVision's ``[x1, y1, x2, y2]`` format.
   Boxes that collapse to a degenerate area after clipping are dropped.

The dataset also exposes :meth:`PbfEbCocoDataset.image_level_class_weights`
for optional image-level weighted sampling, which helps when the rarer class
(``pore`` in the current export) would otherwise be under-represented.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset

from .constants import EXPECTED_CLASS_NAMES


def infer_modality(file_name: str) -> str:
    """Infer the modality token from a Roboflow-exported filename."""
    clean = re.sub(r"\.rf\.[^.]+(?=\.[^.]+$)", "", file_name)
    for token in ("sum", "topo01_23", "topo02_13", "topo0_3", "topo1_2"):
        if f"_{token}_png" in clean:
            return token
    return "unknown"


class HorizontalFlipTransform:
    """Simple detection-safe horizontal flip for tensors and boxes.

    This transform is intentionally kept separate and minimal because the
    reconstructed EB-PBF images carry physical meaning; aggressive image
    augmentation is avoided on purpose.
    """

    def __init__(self, probability: float = 0.0) -> None:
        self.probability = float(probability)

    def __call__(self, image: torch.Tensor, target: Dict[str, torch.Tensor]):
        if torch.rand(1).item() >= self.probability:
            return image, target

        _, _, width = image.shape
        image = torch.flip(image, dims=[2])

        boxes = target["boxes"].clone()
        if boxes.numel() > 0:
            # Mirror the left/right box edges around the image width after the
            # image tensor itself has been flipped horizontally.
            x1 = boxes[:, 0].clone()
            x2 = boxes[:, 2].clone()
            boxes[:, 0] = width - x2
            boxes[:, 2] = width - x1
            target["boxes"] = boxes

        return image, target


class PbfEbCocoDataset(Dataset):
    """PyTorch dataset for the uploaded COCO export.

    The loader makes three important choices:
    1. It only keeps the expected classes: `pore` and `swelling`.
    2. It remaps class IDs to contiguous labels expected by Faster R-CNN.
    3. It safely handles images with zero valid boxes even if future exports include them.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str,
        class_names: Sequence[str] = EXPECTED_CLASS_NAMES,
        horizontal_flip_prob: float = 0.0,
        return_paths: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.class_names = tuple(class_names)
        self.return_paths = return_paths

        self.image_dir = self.root_dir / split
        self.annotation_path = self.image_dir / "_annotations.coco.json"
        if not self.annotation_path.exists():
            raise FileNotFoundError(f"Missing annotation file: {self.annotation_path}")

        self.coco = COCO(str(self.annotation_path))
        all_categories = self.coco.loadCats(self.coco.getCatIds())

        self.name_to_coco_id: Dict[str, int] = {}
        # Some exports include extra metadata classes such as `defect`; keep
        # only the classes we explicitly train and evaluate on.
        for cat in all_categories:
            if cat["name"] in self.class_names:
                self.name_to_coco_id[cat["name"]] = int(cat["id"])

        missing = sorted(set(self.class_names) - set(self.name_to_coco_id))
        if missing:
            raise ValueError(
                "The requested classes are not all available in the COCO file. "
                f"Missing: {missing}"
            )

        self.label_to_name = {idx + 1: name for idx, name in enumerate(self.class_names)}
        self.name_to_label = {name: idx for idx, name in self.label_to_name.items()}
        # Store the reverse mapping needed when predicted labels are converted
        # back into the original COCO category IDs for COCOeval.
        self.label_to_coco_id = {
            self.name_to_label[name]: coco_id for name, coco_id in self.name_to_coco_id.items()
        }

        self.image_ids = sorted(self.coco.getImgIds())
        self.flip_transform = HorizontalFlipTransform(horizontal_flip_prob)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image_id = int(self.image_ids[index])
        image_info = self.coco.loadImgs([image_id])[0]
        image_path = self.image_dir / image_info["file_name"]

        image = Image.open(image_path).convert("RGB")
        # Faster R-CNN expects floating-point tensors in CHW format scaled to [0, 1].
        image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0

        ann_ids = self.coco.getAnnIds(
            imgIds=[image_id],
            catIds=[self.name_to_coco_id[name] for name in self.class_names],
            iscrowd=None,
        )
        annotations = self.coco.loadAnns(ann_ids)

        boxes: List[List[float]] = []
        labels: List[int] = []
        areas: List[float] = []
        iscrowd: List[int] = []

        # COCO stores boxes as [x, y, width, height]; TorchVision detection
        # models expect [x1, y1, x2, y2], so convert and clip to image bounds.
        for ann in annotations:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if w <= 1 or h <= 1:
                continue

            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(image_info["width"]), x + w)
            y2 = min(float(image_info["height"]), y + h)

            if x2 <= x1 or y2 <= y1:
                continue

            class_name = self.coco.loadCats([ann["category_id"]])[0]["name"]
            if class_name not in self.name_to_label:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.name_to_label[class_name])
            areas.append((x2 - x1) * (y2 - y1))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": torch.tensor(areas, dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64),
            "orig_size": torch.tensor([image_info["height"], image_info["width"]], dtype=torch.int64),
            "size": torch.tensor([image_info["height"], image_info["width"]], dtype=torch.int64),
        }

        image_tensor, target = self.flip_transform(image_tensor, target)

        if self.return_paths:
            return image_tensor, target, str(image_path)
        return image_tensor, target

    def image_level_class_weights(self) -> List[float]:
        """Compute inverse-frequency image weights for optional weighted sampling.

        This is intentionally image-level rather than box-level because the data
        loader samples images, not individual boxes.
        """
        class_counts = Counter()
        image_labels: List[List[int]] = []

        for idx in range(len(self)):
            _, target = self[idx]
            labels = target["labels"].tolist()
            unique_labels = sorted(set(int(label) for label in labels))
            image_labels.append(unique_labels)
            for label in unique_labels:
                class_counts[label] += 1

        weights: List[float] = []
        for labels in image_labels:
            if not labels:
                weights.append(1.0)
                continue

            # If an image contains multiple classes, use the strongest minority
            # class weight so the sampler still boosts that image.
            label_weights = [1.0 / max(class_counts[label], 1) for label in labels]
            weights.append(float(max(label_weights)))

        return weights
