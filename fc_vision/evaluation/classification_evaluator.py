"""Top-1 / Top-5 accuracy evaluator for classification."""

from __future__ import annotations

from typing import Any

import torch

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.evaluation.registry import EVALUATOR_REGISTRY


@EVALUATOR_REGISTRY.register
class ClassificationEvaluator(BaseEvaluator):
    """Accumulates predictions and computes Top-k accuracies.

    Args:
        topk: Tuple of k values to evaluate (default ``(1, 5)``).
    """

    def __init__(self, topk: tuple[int, ...] = (1, 5)) -> None:
        self.topk = topk
        self._correct: dict[int, int] = {k: 0 for k in topk}
        self._total: int = 0

    def reset(self) -> None:
        self._correct = {k: 0 for k in self.topk}
        self._total = 0

    def process(
        self,
        predictions: list[dict[str, Any]],
        targets: list[dict[str, Any]],
    ) -> None:
        """Accumulate one batch.

        Args:
            predictions: List of per-image dicts with key ``"logits"`` (shape ``(C,)``).
            targets: List of per-image dicts with key ``"labels"`` (scalar tensor).
        """
        logits = torch.stack([p["logits"] for p in predictions])   # (N, C)
        labels = torch.stack([t["labels"] for t in targets])       # (N,)
        self._update(logits, labels)

    def process_batch(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        """Convenience method when you already have batched tensors."""
        self._update(logits, labels)

    def evaluate(self) -> dict[str, float]:
        results = {}
        for k in self.topk:
            results[f"top{k}"] = self._correct[k] / max(self._total, 1) * 100.0
        return results

    # ------------------------------------------------------------------

    def _update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """Update accumulators given a batch of logits and labels."""
        batch_size = labels.size(0)
        max_k = max(self.topk)
        _, pred_topk = logits.topk(min(max_k, logits.size(1)), dim=1, largest=True, sorted=True)
        pred_topk = pred_topk.t()                      # (k, N)
        correct = pred_topk.eq(labels.view(1, -1).expand_as(pred_topk))  # (k, N)

        for k in self.topk:
            self._correct[k] += correct[:k].any(dim=0).sum().item()
        self._total += batch_size
