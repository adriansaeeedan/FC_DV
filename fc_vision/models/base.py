"""Base class for all fc-vision models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class BaseModel(ABC, nn.Module):
    """Abstract base for every model in fc-vision.

    Subclasses must implement :meth:`forward`.

    During training ``forward`` receives both ``images`` and ``targets`` and
    should return a dict of named scalar losses::

        {"loss_cls": tensor, "loss_box": tensor}

    During inference ``targets`` is ``None`` and ``forward`` should return a
    list of per-image prediction dicts whose keys depend on the task.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run the model.

        Args:
            images: Float tensor of shape ``(N, C, H, W)``.
            targets: List of per-image target dicts, one per image.
                     ``None`` during inference.

        Returns:
            During training: dict of named loss tensors.
            During inference: list of per-image prediction dicts.
        """

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def freeze_backbone(self) -> None:
        """Freeze all parameters in ``self.backbone`` (if it exists)."""
        backbone = getattr(self, "backbone", None)
        if backbone is None:
            return
        for param in backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters in ``self.backbone`` (if it exists)."""
        backbone = getattr(self, "backbone", None)
        if backbone is None:
            return
        for param in backbone.parameters():
            param.requires_grad = True

    def num_parameters(self, trainable_only: bool = False) -> int:
        """Return total (or trainable-only) parameter count."""
        params = (
            (p for p in self.parameters() if p.requires_grad)
            if trainable_only
            else self.parameters()
        )
        return sum(p.numel() for p in params)
