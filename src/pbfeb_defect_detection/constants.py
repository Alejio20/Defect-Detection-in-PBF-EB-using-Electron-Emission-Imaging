"""Project-wide constants.

These constants are intentionally centralised here so that the audit script,
the COCO dataset loader, and the prediction overlays all share exactly the
same definitions of "active classes", "known modalities", and "per-class
colors".  This avoids subtle drift between modules.
"""

from __future__ import annotations

EXPECTED_CLASS_NAMES = ("pore", "swelling")
"""Classes used as training targets.

The COCO export sometimes contains additional categories (notably ``defect``)
that are not actually annotated.  Anything outside this tuple is filtered out
by :class:`pbfeb_defect_detection.coco_dataset.PbfEbCocoDataset` and ignored
by the audit script.
"""

KNOWN_MODALITIES = ("sum", "topo01_23", "topo02_13", "topo0_3", "topo1_2")
"""Modality tokens embedded in exported image filenames.

These tokens are produced by the upstream Roboflow export.  They are used to
infer the imaging modality of each image so the audit report can show how
each class is distributed across modalities.
"""

DEFAULT_IMAGE_SIZE = 512
"""Shared default image size used by the provided YOLO / Faster R-CNN configs."""

CLASS_NAME_TO_COLOR = {
    "pore": (235, 87, 87),
    "swelling": (47, 128, 237),
}
"""Per-class RGB colors used for qualitative prediction overlays.

Both the YOLO and Faster R-CNN prediction scripts read from this mapping so
the same defect class is always drawn with the same color across model
families.
"""
