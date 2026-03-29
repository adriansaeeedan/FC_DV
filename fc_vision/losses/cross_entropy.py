"""Cross-entropy loss for classification."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fc_vision.losses.base import BaseLoss
from fc_vision.losses.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register
class CrossEntropyLoss(BaseLoss):
    """Wrapper around ``torch.nn.functional.cross_entropy``.

    Args:
        label_smoothing: Label smoothing factor in ``[0, 1)`` (default 0).
        weight: Optional per-class weight tensor.
        ignore_index: Target value to ignore (default -100).
    """

    def __init__(
        self,
        label_smoothing: float = 0.0,
        weight: list[float] | None = None,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self.register_buffer(
            "weight",
            torch.tensor(weight) if weight is not None else None,
        )

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: Logits of shape ``(N, C)``.
            targets: Class indices of shape ``(N,)``.

        Returns:
            Scalar loss tensor.
        """
        return F.cross_entropy(
            predictions,
            targets,
            weight=self.weight,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
