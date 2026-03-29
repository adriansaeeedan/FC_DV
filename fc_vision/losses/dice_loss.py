"""Dice / soft-IoU loss for segmentation tasks."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fc_vision.losses.base import BaseLoss
from fc_vision.losses.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register
class DiceLoss(BaseLoss):
    """Soft Dice loss for binary or multi-class segmentation.

    For binary segmentation:
        Dice = 2 * |P ∩ G| / (|P| + |G|)
        Loss = 1 - Dice

    For multi-class segmentation each class is treated independently and
    the per-class losses are averaged.

    Args:
        smooth: Additive smoothing constant to prevent division by zero.
        reduction: ``"mean"`` (default) or ``"none"`` (per-class losses).
        multiclass: If True, apply softmax to predictions before computing
                    per-class Dice.  If False, apply sigmoid (binary mode).
        ignore_index: Class index to ignore (only used in multiclass mode).
    """

    def __init__(
        self,
        smooth: float = 1.0,
        reduction: str = "mean",
        multiclass: bool = False,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction
        self.multiclass = multiclass
        self.ignore_index = ignore_index

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Dice loss.

        Args:
            predictions:
                Binary mode   – logits of shape ``(N,)`` or ``(N, H, W)``.
                Multiclass    – logits of shape ``(N, C, H, W)``
                               (raw, before softmax).
            targets:
                Binary mode   – float mask same shape as predictions.
                Multiclass    – long class indices of shape ``(N, H, W)``.

        Returns:
            Scalar Dice loss.
        """
        if self.multiclass:
            return self._multiclass_dice(predictions, targets)
        return self._binary_dice(predictions, targets)

    # ------------------------------------------------------------------

    def _binary_dice(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).flatten()
        targets = targets.float().flatten()
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / \
               (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice

    def _multiclass_dice(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Per-class soft Dice, averaged over classes."""
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)   # (N, C, H, W)

        dice_per_class: list[torch.Tensor] = []
        for c in range(num_classes):
            if c == self.ignore_index:
                continue
            mask_c = (targets != self.ignore_index).float()     # valid pixels
            gt_c = (targets == c).float() * mask_c              # (N, H, W)
            # Skip classes absent from GT — they don't contribute to the loss
            if gt_c.sum() == 0:
                continue
            pred_c = probs[:, c] * mask_c                       # (N, H, W)
            intersection = (pred_c * gt_c).sum()
            dice_c = (2.0 * intersection + self.smooth) / \
                     (pred_c.sum() + gt_c.sum() + self.smooth)
            dice_per_class.append(1.0 - dice_c)

        if not dice_per_class:
            return logits.sum() * 0.0   # zero loss, differentiable

        stacked = torch.stack(dice_per_class)
        return stacked.mean() if self.reduction == "mean" else stacked
