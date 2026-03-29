"""Object detection task for fc-vision."""

from __future__ import annotations

from typing import Any

import torch

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.evaluation.coco_evaluator import COCOEvaluator
from fc_vision.models.classification_model import MODEL_REGISTRY
from fc_vision.tasks.base import BaseTask
from fc_vision.tasks.registry import TASK_REGISTRY


@TASK_REGISTRY.register
class DetectionTask(BaseTask):
    """Wires a detection model (e.g. FasterRCNN) with COCOEvaluator.

    Args:
        model: Config dict for the detection model, e.g.::

            {"type": "FasterRCNN", "num_classes": 80, "backbone": "resnet50_fpn"}

        coco_gt: Optional ``pycocotools.coco.COCO`` ground-truth object for
                 mAP evaluation.  Can be set later via
                 ``task.evaluator.set_coco_gt(coco_gt)``.
    """

    def __init__(
        self,
        model: dict[str, Any],
        coco_gt: Any | None = None,
    ) -> None:
        built_model = MODEL_REGISTRY.build(model)
        super().__init__(model=built_model)
        self._evaluator = COCOEvaluator(coco_gt=coco_gt)

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        """
        Args:
            batch: ``(images, targets)`` where
                   ``images`` is ``FloatTensor[N, C, H, W]`` in ``[0, 1]`` and
                   ``targets`` is a **list** of dicts (not a collated dict) with
                   ``"boxes"`` and ``"labels"`` keys.
        """
        images, targets = batch
        self.model.train()
        return self.model(images, targets)

    def eval_step(self, batch: Any) -> list[dict[str, Any]]:
        """Run inference and attach image_ids to predictions.

        Args:
            batch: ``(images, targets)`` — targets are used only to propagate
                   ``image_id`` into the prediction dicts.

        Returns:
            List of per-image prediction dicts with keys
            ``"image_id"``, ``"boxes"``, ``"labels"``, ``"scores"``.
        """
        images, targets = batch
        self.model.eval()
        with torch.no_grad():
            raw_preds = self.model(images)

        preds = []
        for i, pred in enumerate(raw_preds):
            image_id = targets[i].get("image_id", i) if isinstance(targets, list) else i
            preds.append({
                "image_id": image_id,
                "boxes": pred["boxes"],
                "labels": pred["labels"],
                "scores": pred["scores"],
            })
        return preds

    def get_default_evaluator(self) -> BaseEvaluator:
        return self._evaluator
