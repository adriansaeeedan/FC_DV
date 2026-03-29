"""Panoptic segmentation task for fc-vision."""

from __future__ import annotations

from typing import Any

import torch

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.evaluation.panoptic_evaluator import PanopticEvaluator
from fc_vision.models.classification_model import MODEL_REGISTRY
from fc_vision.tasks.base import BaseTask
from fc_vision.tasks.registry import TASK_REGISTRY


@TASK_REGISTRY.register
class PanopticSegmentationTask(BaseTask):
    """Wires a panoptic model + PanopticEvaluator.

    Args:
        model: Config dict for the model,
               e.g. ``{"type": "PanopticFPN", "num_thing_classes": 80}``.
        categories: Dict mapping category_id → {``"isthing"``: bool, ``"name"``: str}
                    used by the evaluator.
    """

    def __init__(
        self,
        model: dict[str, Any],
        categories: dict[int, dict] | None = None,
    ) -> None:
        built_model = MODEL_REGISTRY.build(model)
        super().__init__(model=built_model)
        self._evaluator = PanopticEvaluator(categories=categories)

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        images, targets = batch
        self.model.train()
        return self.model(images, targets)

    def eval_step(self, batch: Any) -> list[dict[str, Any]]:
        images, targets = batch
        self.model.eval()
        with torch.no_grad():
            preds = self.model(images)
        # Attach image_ids from targets
        for i, pred in enumerate(preds):
            target = targets[i] if isinstance(targets, list) else {}
            pred["image_id"] = target.get("image_id", i)
        return preds

    def get_default_evaluator(self) -> BaseEvaluator:
        return self._evaluator


@TASK_REGISTRY.register
class SemanticSegmentationTask(BaseTask):
    """Semantic-only segmentation task using SemanticFPN.

    Args:
        model: Config dict, e.g.
               ``{"type": "SemanticFPN", "num_classes": 133}``.
        num_classes: Used to build a simple per-class IoU evaluator.
    """

    def __init__(
        self,
        model: dict[str, Any],
        num_classes: int = 133,
    ) -> None:
        built_model = MODEL_REGISTRY.build(model)
        super().__init__(model=built_model)
        self._num_classes = num_classes

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        images, targets = batch
        self.model.train()
        return self.model(images, targets)

    def eval_step(self, batch: Any) -> list[dict[str, Any]]:
        images, targets = batch
        self.model.eval()
        with torch.no_grad():
            logits = self.model(images)   # (N, C, H, W)
        pred_masks = logits.argmax(dim=1)  # (N, H, W)
        return [{"semantic_seg": pred_masks[i]} for i in range(len(images))]

    def get_default_evaluator(self) -> BaseEvaluator:
        return _SemanticMeanIoU(num_classes=self._num_classes)


class _SemanticMeanIoU(BaseEvaluator):
    """Mean IoU evaluator for semantic segmentation."""

    def __init__(self, num_classes: int, ignore_index: int = 255) -> None:
        self._num_classes = num_classes
        self._ignore_index = ignore_index
        self._intersection = torch.zeros(num_classes)
        self._union = torch.zeros(num_classes)

    def reset(self) -> None:
        self._intersection = torch.zeros(self._num_classes)
        self._union = torch.zeros(self._num_classes)

    def process(
        self,
        predictions: list[dict[str, Any]],
        targets: list[dict[str, Any]],
    ) -> None:
        for pred, target in zip(predictions, targets):
            p = pred["semantic_seg"].cpu().flatten()
            g = target["semantic_seg"].cpu().flatten()
            valid = g != self._ignore_index
            p, g = p[valid], g[valid]
            for c in range(self._num_classes):
                tp = ((p == c) & (g == c)).sum().item()
                fp = ((p == c) & (g != c)).sum().item()
                fn = ((p != c) & (g == c)).sum().item()
                self._intersection[c] += tp
                self._union[c] += tp + fp + fn

    def evaluate(self) -> dict[str, float]:
        valid = self._union > 0
        if valid.sum() == 0:
            return {"miou": 0.0}
        iou = self._intersection[valid] / self._union[valid]
        return {"miou": float(iou.mean() * 100.0)}
