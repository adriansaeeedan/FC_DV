"""Focal loss for dense object detection.

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fc_vision.losses.base import BaseLoss
from fc_vision.losses.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register
class FocalLoss(BaseLoss):
    """Sigmoid focal loss for binary / multi-label classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Weighting factor for the rare class (default 0.25).
        gamma: Focusing parameter; 0 reduces to cross-entropy (default 2.0).
        reduction: ``"mean"``, ``"sum"``, or ``"none"``.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            predictions: Logits of shape ``(N,)`` or ``(N, C)``.
            targets: Binary labels of the same shape as *predictions*.

        Returns:
            Focal loss (scalar if ``reduction != "none"``).
        """
        bce = F.binary_cross_entropy_with_logits(predictions, targets.float(), reduction="none")
        p_t = torch.exp(-bce)                         # probability of the true class
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
