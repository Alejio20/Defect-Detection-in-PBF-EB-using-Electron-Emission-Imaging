"""Shared library for the PBF-EB defect detection project.

The package collects the reusable building blocks consumed by the CLI scripts:

* :mod:`pbfeb_defect_detection.constants`
    Project-wide constants (class names, modality tokens, palette).
* :mod:`pbfeb_defect_detection.utils`
    IO and path helpers, YAML / JSON loaders, and reproducibility helpers.
* :mod:`pbfeb_defect_detection.coco_dataset`
    PyTorch dataset that wraps the uploaded COCO export and remaps class IDs
    safely.
* :mod:`pbfeb_defect_detection.fasterrcnn_model`
    Faster R-CNN ResNet50 FPN V2 builder with a V1 fallback for older
    TorchVision releases.
* :mod:`pbfeb_defect_detection.fasterrcnn_engine`
    Train / eval loops, COCO evaluation, precision / recall summaries and
    confusion matrices.
* :mod:`pbfeb_defect_detection.visualization`
    Prediction overlays, training charts, and PR / F1 plots reused across YOLO
    and Faster R-CNN runs.
"""

__all__ = [
    "constants",
    "utils",
    "visualization",
    "coco_dataset",
    "fasterrcnn_model",
    "fasterrcnn_engine",
]

__version__ = "1.0.0"
