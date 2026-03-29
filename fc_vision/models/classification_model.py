"""ClassificationModel: backbone + classification head."""

from __future__ import annotations

from typing import Any

import torch

from fc_vision.models.backbones.registry import BACKBONE_REGISTRY
from fc_vision.models.base import BaseModel
from fc_vision.models.heads.registry import HEAD_REGISTRY
from fc_vision.registry import Registry

MODEL_REGISTRY = Registry("model")


@MODEL_REGISTRY.register
class ClassificationModel(BaseModel):
    """Image classification model composed of a backbone and a classification head.

    Args:
        backbone: Config dict for the backbone (``{"type": "ResNet", "depth": 50, ...}``).
        head: Config dict for the head (``{"type": "ClassificationHead", ...}``).
              If omitted, a default ``ClassificationHead`` is built from the
              backbone's last output channel count.
        num_classes: Number of classes. Required if ``head`` is omitted.
    """

    def __init__(
        self,
        backbone: dict[str, Any],
        num_classes: int | None = None,
        head: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = BACKBONE_REGISTRY.build(backbone)

        if head is not None:
            self.head = HEAD_REGISTRY.build(head)
        else:
            if num_classes is None:
                raise ValueError("Provide either 'head' config or 'num_classes'.")
            in_channels = self.backbone.out_channels[max(self.backbone.out_indices)]
            self.head = HEAD_REGISTRY.build({
                "type": "ClassificationHead",
                "in_channels": in_channels,
                "num_classes": num_classes,
            })

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        features = self.backbone(images)
        logits = self.head(features)

        if targets is not None:
            # targets may be a collated dict or a list of dicts
            if isinstance(targets, dict):
                labels = targets["labels"]
            else:
                labels = torch.stack([t["labels"] for t in targets])
            loss = torch.nn.functional.cross_entropy(logits, labels)
            return {"loss_cls": loss}

        # Inference: return per-image prediction dicts
        probs = torch.softmax(logits, dim=1)
        return [
            {"logits": logits[i], "probs": probs[i], "pred": logits[i].argmax()}
            for i in range(len(images))
        ]
