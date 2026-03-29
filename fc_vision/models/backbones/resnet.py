"""ResNet backbone wrapping torchvision.models.resnet."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torchvision.models as tv_models

from fc_vision.models.backbones.registry import BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register
class ResNet(nn.Module):
    """ResNet backbone with optional pretrained weights.

    Returns a list of feature maps from the selected output stages.
    By default returns the final-stage feature map only (for classification).
    For detection/segmentation, set ``out_indices`` to get multi-scale features.

    Args:
        depth: One of 18, 34, 50, 101, 152.
        pretrained: If True, load ImageNet-1k weights from torchvision.
        out_indices: Tuple of stage indices (0-4) whose outputs to return.
                     Stage 0 = stem+pool, stages 1-4 = layer1-layer4.
                     Defaults to ``(4,)`` (final feature map only).
        frozen_stages: Freeze parameters in stages 0..frozen_stages (inclusive).
                       -1 means nothing frozen.
    """

    _CONSTRUCTORS: dict[int, Callable] = {
        18:  tv_models.resnet18,
        34:  tv_models.resnet34,
        50:  tv_models.resnet50,
        101: tv_models.resnet101,
        152: tv_models.resnet152,
    }

    def __init__(
        self,
        depth: int = 50,
        pretrained: bool = False,
        out_indices: tuple[int, ...] = (4,),
        frozen_stages: int = -1,
    ) -> None:
        super().__init__()
        if depth not in self._CONSTRUCTORS:
            raise ValueError(f"Unsupported ResNet depth: {depth}. Choose from {list(self._CONSTRUCTORS)}")

        weights = "IMAGENET1K_V1" if pretrained else None
        backbone = self._CONSTRUCTORS[depth](weights=weights)

        # Split into named stages for selective feature extraction
        self.stage0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.stage1 = backbone.layer1
        self.stage2 = backbone.layer2
        self.stage3 = backbone.layer3
        self.stage4 = backbone.layer4

        self.out_indices = out_indices
        self._freeze_stages(frozen_stages)

        # Output channel counts per stage (for neck/head construction)
        base = 64
        multiplier = 4 if depth >= 50 else 1
        self.out_channels: tuple[int, ...] = (
            base,
            base * multiplier,
            base * 2 * multiplier,
            base * 4 * multiplier,
            base * 8 * multiplier,
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return feature maps for the requested ``out_indices``.

        Args:
            x: Input tensor of shape ``(N, 3, H, W)``.

        Returns:
            List of feature tensors, one per requested stage index.
        """
        stages = [self.stage0, self.stage1, self.stage2, self.stage3, self.stage4]
        outs: list[torch.Tensor] = []
        feat = x
        for i, stage in enumerate(stages):
            feat = stage(feat)
            if i in self.out_indices:
                outs.append(feat)
        return outs

    def _freeze_stages(self, frozen_stages: int) -> None:
        stages = [self.stage0, self.stage1, self.stage2, self.stage3, self.stage4]
        for i in range(frozen_stages + 1):
            for param in stages[i].parameters():
                param.requires_grad = False
