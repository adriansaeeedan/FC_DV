"""Base class for all fc-vision losses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class BaseLoss(ABC, nn.Module):
    """Abstract base for every loss in fc-vision.

    All losses receive model predictions and targets and return a scalar
    (or dict-of-scalars) tensor.

    Subclasses must implement :meth:`forward`.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(
        self,
        predictions: Any,
        targets: Any,
    ) -> torch.Tensor:
        """Compute the loss.

        Args:
            predictions: Model output (format is loss-specific).
            targets: Ground-truth (format is loss-specific).

        Returns:
            Scalar loss tensor.
        """
