"""Base class for all fc-vision tasks.

A Task is the central wiring unit: it owns a model, a loss, and knows which
evaluator to use. The Trainer only talks to tasks — it never touches the
model or loss directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.models.base import BaseModel


class BaseTask(ABC):
    """Wires model + loss + evaluator for a specific task.

    Subclasses must implement :meth:`train_step`, :meth:`eval_step`,
    and :meth:`get_default_evaluator`.
    """

    def __init__(self, model: BaseModel) -> None:
        self.model = model

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    @abstractmethod
    def train_step(
        self,
        batch: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute losses for one training batch.

        Args:
            batch: Whatever the DataLoader returns for this task.

        Returns:
            Dict of named scalar loss tensors,
            e.g. ``{"loss_cls": tensor, "loss_box": tensor}``.
            The Trainer will sum all values to obtain the total loss.
        """

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @abstractmethod
    def eval_step(
        self,
        batch: Any,
    ) -> list[dict[str, Any]]:
        """Run inference for one evaluation batch.

        Args:
            batch: Whatever the DataLoader returns for this task.

        Returns:
            List of per-image prediction dicts.
        """

    @abstractmethod
    def get_default_evaluator(self) -> BaseEvaluator:
        """Return the default evaluator for this task."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def parameters(self):
        """Delegate to model.parameters() for optimizer construction."""
        return self.model.parameters()

    def train(self, mode: bool = True) -> "BaseTask":
        self.model.train(mode)
        return self

    def eval(self) -> "BaseTask":
        self.model.eval()
        return self

    def to(self, device: torch.device | str) -> "BaseTask":
        self.model.to(device)
        return self

    def state_dict(self) -> dict:
        return self.model.state_dict()

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> None:
        self.model.load_state_dict(state_dict, strict=strict)
