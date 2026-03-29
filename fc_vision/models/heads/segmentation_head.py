"""Semantic segmentation head for fc-vision (Semantic FPN head).

Reference: Kirillov et al., "Panoptic Feature Pyramid Networks", CVPR 2019.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fc_vision.models.heads.registry import HEAD_REGISTRY


@HEAD_REGISTRY.register
class SemanticFPNHead(nn.Module):
    """FPN-based semantic segmentation head.

    Upsamples each FPN level to the same spatial scale (finest level = P2 at
    1/4 input resolution), sums them, applies a series of 3×3 convolutions,
    then upsamples to full resolution and produces per-pixel class logits.

    Args:
        in_channels: Number of channels in each FPN feature map (all equal after FPN).
        num_classes: Number of semantic classes (including background if desired).
        hidden_channels: Intermediate channel count (default 128).
        num_convs: Number of 3×3 conv layers after feature merging (default 4).
        output_stride: Output resolution relative to input. 1 = full resolution,
                       4 = 1/4 resolution (default 1 for panoptic/semantic tasks).
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_channels: int = 128,
        num_convs: int = 4,
        output_stride: int = 1,
    ) -> None:
        super().__init__()
        self.output_stride = output_stride

        # Per-level projection convs (reduce to hidden_channels before merging)
        self.scale_heads: nn.ModuleList  # populated dynamically in forward
        self._in_channels = in_channels
        self._hidden_channels = hidden_channels

        # Shared conv tower after merging
        layers: list[nn.Module] = []
        for i in range(num_convs):
            in_c = hidden_channels if i > 0 else in_channels
            layers += [
                nn.Conv2d(in_c, hidden_channels, 3, padding=1, bias=False),
                nn.GroupNorm(32, hidden_channels),
                nn.ReLU(inplace=True),
            ]
        self.conv_tower = nn.Sequential(*layers)
        self.predictor = nn.Conv2d(hidden_channels, num_classes, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        features: list[torch.Tensor],
        target_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            features: List of FPN feature maps in order of decreasing spatial
                      resolution, e.g. ``[P2, P3, P4, P5]`` where P2 is finest.
                      All must have the same channel count as ``in_channels``.
            target_size: ``(H, W)`` of the output.  If ``None``, the output
                         spatial size is ``features[0].shape[-2:]``
                         (P2 resolution = 1/4 of input).

        Returns:
            Logit tensor of shape ``(N, num_classes, H_out, W_out)``.
        """
        # Upsample all levels to the resolution of the finest level (features[0])
        finest_size = features[0].shape[-2:]
        merged = features[0]
        for feat in features[1:]:
            merged = merged + F.interpolate(feat, size=finest_size, mode="bilinear",
                                            align_corners=False)

        x = self.conv_tower(merged)
        logits = self.predictor(x)

        # Upsample to requested output size
        out_size = target_size if target_size is not None else finest_size
        if logits.shape[-2:] != out_size:
            logits = F.interpolate(logits, size=out_size, mode="bilinear",
                                   align_corners=False)
        return logits
