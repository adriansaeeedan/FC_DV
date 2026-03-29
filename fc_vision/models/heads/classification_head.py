"""Classification head: global average pool + linear classifier."""

from __future__ import annotations

import torch
import torch.nn as nn

from fc_vision.models.heads.registry import HEAD_REGISTRY


@HEAD_REGISTRY.register
class ClassificationHead(nn.Module):
    """Global average pool followed by a linear classifier.

    Args:
        in_channels: Number of input feature channels.
        num_classes: Number of output classes.
        dropout: Dropout probability applied before the linear layer (0 = disabled).
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, features: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: Either a list of feature maps (takes the last one) or
                      a single feature map tensor of shape ``(N, C, H, W)``.

        Returns:
            Logits tensor of shape ``(N, num_classes)``.
        """
        feat = features[-1] if isinstance(features, list) else features
        feat = self.pool(feat)           # (N, C, 1, 1)
        feat = feat.flatten(start_dim=1) # (N, C)
        feat = self.dropout(feat)
        return self.fc(feat)             # (N, num_classes)
