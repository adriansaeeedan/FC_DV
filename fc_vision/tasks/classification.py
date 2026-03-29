"""Classification task for fc-vision."""

from __future__ import annotations

from typing import Any

import torch

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.evaluation.classification_evaluator import ClassificationEvaluator
from fc_vision.models.classification_model import MODEL_REGISTRY
from fc_vision.tasks.base import BaseTask
from fc_vision.tasks.registry import TASK_REGISTRY


@TASK_REGISTRY.register
class ClassificationTask(BaseTask):
    """Wires ClassificationModel + CrossEntropyLoss + ClassificationEvaluator.

    Args:
        model: Config dict for the model, e.g.::

            {
                "type": "ClassificationModel",
                "backbone": {"type": "ResNet", "depth": 50},
                "num_classes": 1000
            }

        topk: Top-k values for evaluation (default ``(1, 5)``).
    """

    def __init__(
        self,
        model: dict[str, Any],
        topk: tuple[int, ...] = (1, 5),
    ) -> None:
        built_model = MODEL_REGISTRY.build(model)
        super().__init__(model=built_model)
        self.topk = topk

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        images, targets = batch
        return self.model(images, targets)

    def eval_step(self, batch: Any) -> list[dict[str, Any]]:
        images, targets = batch
        with torch.no_grad():
            return self.model(images)

    def get_default_evaluator(self) -> BaseEvaluator:
        return ClassificationEvaluator(topk=self.topk)
