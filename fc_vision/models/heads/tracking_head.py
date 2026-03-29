"""ReID embedding head for multi-object tracking."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fc_vision.models.heads.registry import HEAD_REGISTRY


@HEAD_REGISTRY.register
class ReIDHead(nn.Module):
    """ROI-pooled feature → L2-normalised embedding.

    Takes a batch of RoI-pooled feature tensors (B, C, H, W) and produces
    L2-normalised embedding vectors (B, embed_dim) suitable for cosine-distance
    re-identification.

    Args:
        in_channels: Number of input channels.
        embed_dim: Dimension of the output embedding vector.
        dropout: Dropout rate before the final projection.
    """

    def __init__(
        self,
        in_channels: int = 256,
        embed_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.proj = nn.Linear(in_channels, embed_dim)

    def forward(self, roi_features: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            roi_features: (B, C, H, W) RoI-pooled features.

        Returns:
            embeddings: (B, embed_dim) L2-normalised embedding vectors.
        """
        x = self.pool(roi_features).flatten(1)   # (B, C)
        x = self.dropout(x)
        x = self.proj(x)                          # (B, embed_dim)
        return F.normalize(x, p=2, dim=-1)
