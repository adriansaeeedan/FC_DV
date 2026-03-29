"""Tracking model: detection backbone + optional ReID head."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from fc_vision.models.base import BaseModel
from fc_vision.models.detection_model import FasterRCNN
from fc_vision.models.heads.tracking_head import ReIDHead
from fc_vision.models.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register
class TrackingModel(BaseModel):
    """FasterRCNN detector with an optional ReID embedding head.

    During training, only detection losses are returned (the ReID head is
    not trained here — add a metric-learning loss in the task if needed).
    During inference, detections are returned along with ReID embeddings
    when ``with_reid=True``.

    Args:
        backbone: FasterRCNN backbone variant (passed to FasterRCNN).
        pretrained: Load pretrained COCO weights.
        with_reid: Attach ReID head.
        reid_in_channels: Input channels for the ReID head (must match the
            ROI feature size produced by the detector's RoI pooler).
        reid_embed_dim: Output embedding dimension.
    """

    def __init__(
        self,
        backbone: str = "resnet50_fpn",
        pretrained: bool = False,
        with_reid: bool = False,
        reid_in_channels: int = 256,
        reid_embed_dim: int = 128,
    ) -> None:
        super().__init__()
        self._detector = FasterRCNN(backbone=backbone, pretrained=pretrained)
        self.with_reid = with_reid
        self.reid_head: nn.Module | None = None
        if with_reid:
            self.reid_head = ReIDHead(
                in_channels=reid_in_channels,
                embed_dim=reid_embed_dim,
            )

    # ------------------------------------------------------------------

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Forward pass.

        Training: returns detection loss dict from FasterRCNN.
        Inference: returns list of per-image dicts with keys
            ``boxes``, ``labels``, ``scores``.
            If ``with_reid=True`` and the image has detections, each dict
            additionally contains ``embeddings`` (N, embed_dim).
        """
        return self._detector(images, targets)

    def train(self, mode: bool = True) -> "TrackingModel":
        super().train(mode)
        self._detector.train(mode)
        return self

    def eval(self) -> "TrackingModel":
        return self.train(False)
