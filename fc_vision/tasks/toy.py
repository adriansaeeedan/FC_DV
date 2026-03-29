"""Toy task, model, and dataset used for smoke testing Phase 1.

These components are intentionally minimal — they exist only to verify that
the registry, config, trainer, and hook system wire together correctly.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.models.base import BaseModel
from fc_vision.tasks.base import BaseTask
from fc_vision.tasks.registry import TASK_REGISTRY


# ------------------------------------------------------------------
# Toy model
# ------------------------------------------------------------------

class _ToyModel(BaseModel):
    """Single linear layer — used only for smoke tests."""

    def __init__(self, in_features: int = 4, out_features: int = 2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self._loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, Any]] | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        logits = self.linear(images)
        if targets is not None:
            # Accept both a collated dict {"label": Tensor[N]} and a list of dicts
            if isinstance(targets, dict):
                labels = targets["label"]
            else:
                labels = torch.stack([t["label"] for t in targets])
            loss = self._loss_fn(logits, labels)
            return {"loss": loss}
        return [{"logits": logits[i]} for i in range(len(images))]


# ------------------------------------------------------------------
# Toy dataset
# ------------------------------------------------------------------

class ToyDataset(Dataset):
    """Random tensor dataset — used only for smoke tests."""

    def __init__(self, size: int = 100, in_features: int = 4, num_classes: int = 2) -> None:
        self._data = torch.randn(size, in_features)
        self._labels = torch.randint(0, num_classes, (size,))

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: int):
        return self._data[index], {"label": self._labels[index]}


# ------------------------------------------------------------------
# Toy evaluator
# ------------------------------------------------------------------

class _ToyEvaluator(BaseEvaluator):
    def __init__(self) -> None:
        self._correct = 0
        self._total = 0

    def reset(self) -> None:
        self._correct = 0
        self._total = 0

    def process(
        self,
        predictions: list[dict[str, Any]],
        targets: list[dict[str, Any]],
    ) -> None:
        for pred, target in zip(predictions, targets):
            pred_label = pred["logits"].argmax().item()
            true_label = target["label"].item()
            self._correct += int(pred_label == true_label)
            self._total += 1

    def evaluate(self) -> dict[str, float]:
        acc = self._correct / max(self._total, 1) * 100.0
        return {"toy_accuracy": acc}


# ------------------------------------------------------------------
# Toy task
# ------------------------------------------------------------------

@TASK_REGISTRY.register
class ToyTask(BaseTask):
    """Minimal task that wraps _ToyModel for smoke testing."""

    def __init__(self, in_features: int = 4, out_features: int = 2) -> None:
        model = _ToyModel(in_features=in_features, out_features=out_features)
        super().__init__(model=model)

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        images, targets = batch
        return self.model(images, targets)

    def eval_step(self, batch: Any) -> list[dict[str, Any]]:
        images, targets = batch
        with torch.no_grad():
            return self.model(images)

    def get_default_evaluator(self) -> BaseEvaluator:
        return _ToyEvaluator()
