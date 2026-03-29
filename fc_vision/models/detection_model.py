"""Detection models for fc-vision.

Phase 3 wraps torchvision's battle-tested Faster R-CNN implementation so we
get a correct, numerically-validated model immediately.  Future phases can
swap the internals for custom heads registered via HEAD_REGISTRY.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.models.detection as tv_det
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)

from fc_vision.models.base import BaseModel
from fc_vision.models.classification_model import MODEL_REGISTRY


@MODEL_REGISTRY.register
class FasterRCNN(BaseModel):
    """Faster R-CNN with ResNet-50 FPN backbone, wrapping torchvision.

    During training ``forward`` returns::

        {"loss_classifier": ..., "loss_box_reg": ...,
         "loss_objectness": ..., "loss_rpn_box_reg": ...}

    During inference ``forward`` returns a list of per-image dicts::

        [{"boxes": FloatTensor[N,4], "labels": LongTensor[N], "scores": FloatTensor[N],
          "image_id": int}, ...]

    Args:
        num_classes: Number of foreground classes (background is added automatically).
        backbone: ``"resnet50_fpn"`` (default), ``"resnet50_fpn_v2"``, or
                  ``"mobilenet_v3_large_fpn"``.
        pretrained: Load COCO-pretrained weights.
        pretrained_backbone: Load ImageNet-pretrained backbone (only when
                             ``pretrained=False``).
        min_size: Minimum image dimension passed to the transform layer.
        max_size: Maximum image dimension passed to the transform layer.
        box_score_thresh: Minimum score for a detection to be returned.
        box_nms_thresh: IoU threshold for NMS.
        box_detections_per_img: Maximum detections per image.
    """

    def __init__(
        self,
        num_classes: int = 91,
        backbone: str = "resnet50_fpn",
        pretrained: bool = False,
        pretrained_backbone: bool = True,
        min_size: int = 800,
        max_size: int = 1333,
        box_score_thresh: float = 0.05,
        box_nms_thresh: float = 0.5,
        box_detections_per_img: int = 100,
    ) -> None:
        super().__init__()

        kwargs = dict(
            min_size=min_size,
            max_size=max_size,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            box_detections_per_img=box_detections_per_img,
        )

        if backbone == "resnet50_fpn":
            if pretrained:
                weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
                self._model = tv_det.fasterrcnn_resnet50_fpn(weights=weights, **kwargs)
            else:
                backbone_weights = "IMAGENET1K_V1" if pretrained_backbone else None
                self._model = tv_det.fasterrcnn_resnet50_fpn(
                    weights=None,
                    weights_backbone=backbone_weights,
                    num_classes=num_classes,
                    **kwargs,
                )
        elif backbone == "resnet50_fpn_v2":
            if pretrained:
                weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
                self._model = tv_det.fasterrcnn_resnet50_fpn_v2(weights=weights, **kwargs)
            else:
                self._model = tv_det.fasterrcnn_resnet50_fpn_v2(
                    weights=None, num_classes=num_classes, **kwargs
                )
        elif backbone == "mobilenet_v3_large_fpn":
            if pretrained:
                weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
                self._model = tv_det.fasterrcnn_mobilenet_v3_large_fpn(weights=weights, **kwargs)
            else:
                self._model = tv_det.fasterrcnn_mobilenet_v3_large_fpn(
                    weights=None, num_classes=num_classes, **kwargs
                )
        else:
            raise ValueError(
                f"Unknown backbone '{backbone}'. "
                "Choose from: resnet50_fpn, resnet50_fpn_v2, mobilenet_v3_large_fpn"
            )

        # If pretrained on COCO (91 classes) but we need a different num_classes,
        # replace the box predictor head.
        if pretrained and num_classes != 91:
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            in_features = self._model.roi_heads.box_predictor.cls_score.in_features
            self._model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Args:
            images: Float tensor ``(N, C, H, W)`` in ``[0, 1]``.
            targets: List of per-image dicts with keys ``"boxes"``
                     (FloatTensor[K,4] xyxy) and ``"labels"`` (Int64Tensor[K]).
                     ``None`` during inference.
        """
        # Torchvision expects a list of individual (C, H, W) tensors
        image_list = [images[i] for i in range(images.shape[0])]

        if self.training:
            assert targets is not None
            loss_dict = self._model(image_list, targets)
            return loss_dict

        # Inference
        self._model.eval()
        with torch.no_grad():
            preds = self._model(image_list)
        return preds

    # Delegate training-mode toggling to the inner model too
    def train(self, mode: bool = True):
        super().train(mode)
        self._model.train(mode)
        return self

    def eval(self):
        return self.train(False)
