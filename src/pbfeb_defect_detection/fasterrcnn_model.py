"""Model builder for the Faster R-CNN baseline.

This module exposes a single helper, :func:`build_fasterrcnn_model`, which
returns a TorchVision Faster R-CNN ResNet50 FPN detector with the box
predictor replaced for the project's class count.

The builder tries the V2 architecture first
(:func:`torchvision.models.detection.fasterrcnn_resnet50_fpn_v2`) and falls
back to the V1 architecture if the V2 builder is not available on the
installed TorchVision version.  This keeps the project portable across the
TorchVision versions typically installed alongside different PyTorch wheels.
"""

from __future__ import annotations

import torch.nn as nn


def build_fasterrcnn_model(
    num_classes: int,
    pretrained: bool = True,
    trainable_backbone_layers: int = 3,
    min_size: int = 512,
    max_size: int = 512,
    detections_per_image: int = 100,
):
    """Build a Faster R-CNN model and replace the classification head.

    `num_classes` should include background, so for two classes this should be 3.
    """
    try:
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            box_detections_per_img=detections_per_image,
        )
    except Exception:
        # Fall back to the older builder for environments where the V2 variant
        # is unavailable. This keeps the script portable across torchvision versions.
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_Weights,
            fasterrcnn_resnet50_fpn,
        )

        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_resnet50_fpn(
            weights=weights,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            box_detections_per_img=detections_per_image,
        )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    # Reuse the pretrained backbone/proposal stack, but replace the box head so
    # its classifier and regressor match the project-specific label count.
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model
