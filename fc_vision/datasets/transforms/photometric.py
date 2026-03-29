"""Photometric (colour/intensity) transforms for fc-vision."""

from __future__ import annotations

import random
from typing import Any

import torch
import torchvision.transforms.functional as TF
from PIL import Image

from fc_vision.datasets.registry import TRANSFORM_REGISTRY


@TRANSFORM_REGISTRY.register
class ColorJitter:
    """Randomly jitter brightness, contrast, saturation, and hue.

    Args:
        brightness: Amount of brightness jitter (float or (min, max)).
        contrast: Amount of contrast jitter.
        saturation: Amount of saturation jitter.
        hue: Amount of hue jitter (max ±0.5).
    """

    def __init__(
        self,
        brightness: float | tuple[float, float] = 0.0,
        contrast: float | tuple[float, float] = 0.0,
        saturation: float | tuple[float, float] = 0.0,
        hue: float | tuple[float, float] = 0.0,
    ) -> None:
        import torchvision.transforms as T
        self._jitter = T.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
        )

    def __call__(
        self, image: Image.Image, target: dict[str, Any]
    ) -> tuple[Image.Image, dict[str, Any]]:
        return self._jitter(image), target


@TRANSFORM_REGISTRY.register
class RandomGrayscale:
    """Convert image to grayscale with probability *p*."""

    def __init__(self, p: float = 0.1) -> None:
        self.p = p

    def __call__(
        self, image: Image.Image, target: dict[str, Any]
    ) -> tuple[Image.Image, dict[str, Any]]:
        if random.random() < self.p:
            num_channels = len(image.getbands())
            image = TF.rgb_to_grayscale(image, num_output_channels=num_channels)
        return image, target


@TRANSFORM_REGISTRY.register
class RandomErasing:
    """Randomly erase a rectangular region of a tensor image.

    Must be applied after :class:`ToTensor`.
    """

    def __init__(
        self,
        p: float = 0.5,
        scale: tuple[float, float] = (0.02, 0.33),
        ratio: tuple[float, float] = (0.3, 3.3),
        value: float = 0.0,
    ) -> None:
        import torchvision.transforms as T
        self._erasing = T.RandomErasing(p=p, scale=scale, ratio=ratio, value=value)

    def __call__(
        self, image: torch.Tensor, target: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return self._erasing(image), target
