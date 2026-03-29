"""Base class for all fc-vision evaluators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEvaluator(ABC):
    """Stateful evaluator that accumulates predictions over a dataset.

    The typical usage pattern mirrors detectron2::

        evaluator.reset()
        for batch in dataloader:
            predictions = task.eval_step(batch)
            evaluator.process(predictions, batch["targets"])
        results = evaluator.evaluate()

    Subclasses must implement :meth:`reset`, :meth:`process`,
    and :meth:`evaluate`.
    """

    @abstractmethod
    def reset(self) -> None:
        """Clear all accumulated state. Call before each evaluation run."""

    @abstractmethod
    def process(
        self,
        predictions: list[dict[str, Any]],
        targets: list[dict[str, Any]],
    ) -> None:
        """Accumulate one batch of predictions and targets.

        Args:
            predictions: List of per-image prediction dicts.
            targets: List of per-image ground-truth dicts.
        """

    @abstractmethod
    def evaluate(self) -> dict[str, float]:
        """Compute and return metrics over all accumulated data.

        Returns:
            Dict mapping metric name to float value,
            e.g. ``{"top1": 76.3, "top5": 93.1}``.
        """
