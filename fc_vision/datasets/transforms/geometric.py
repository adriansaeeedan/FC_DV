"""Geometric transforms for fc-vision.

All transforms follow the contract::

    image, target = transform(image, target)

where ``image`` is a PIL Image or ``torch.Tensor`` and ``target`` is a dict.
Bbox-aware variants also update ``target["boxes"]`` when present.
"""

from __future__ import annotations

import random
from typing import Any

import torch
import torchvision.transforms.functional as TF
from PIL import Image

from fc_vision.datasets.registry import TRANSFORM_REGISTRY


@TRANSFORM_REGISTRY.register
class Resize:
    """Resize image (and boxes, if present) to a fixed size.

    Args:
        size: ``(H, W)`` or a single int for square resize.
        interpolation: PIL interpolation mode.
    """

    def __init__(self, size: int | tuple[int, int], interpolation=Image.BILINEAR) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.interpolation = interpolation

    def __call__(
        self, image: Image.Image, target: dict[str, Any]
    ) -> tuple[Image.Image, dict[str, Any]]:
        orig_w, orig_h = image.size
        new_h, new_w = self.size
        image = TF.resize(image, [new_h, new_w], interpolation=self.interpolation)
        if "boxes" in target and len(target["boxes"]):
            boxes = target["boxes"].clone().float()
            boxes[:, [0, 2]] *= new_w / orig_w
            boxes[:, [1, 3]] *= new_h / orig_h
            target = {**target, "boxes": boxes}
        return image, target


@TRANSFORM_REGISTRY.register
class RandomHorizontalFlip:
    """Randomly flip image and boxes horizontally.

    Args:
        p: Probability of flipping (default 0.5).
    """

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(
        self, image: Image.Image, target: dict[str, Any]
    ) -> tuple[Image.Image, dict[str, Any]]:
        if random.random() >= self.p:
            return image, target
        image = TF.hflip(image)
        if "boxes" in target and len(target["boxes"]):
            w = image.size[0]
            boxes = target["boxes"].clone()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            target = {**target, "boxes": boxes}
        return image, target


@TRANSFORM_REGISTRY.register
class RandomCrop:
    """Random crop to a fixed size, with optional padding.

    Args:
        size: ``(H, W)`` or a single int for square crop.
        padding: Pixels of padding to add on each side before cropping.
        pad_if_needed: If True, pad image if smaller than crop size.
        fill: Padding fill value.
    """

    def __init__(
        self,
        size: int | tuple[int, int],
        padding: int = 0,
        pad_if_needed: bool = False,
        fill: int = 0,
    ) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.padding = padding
        self.pad_if_needed = pad_if_needed
        self.fill = fill

    def __call__(
        self, image: Image.Image, target: dict[str, Any]
    ) -> tuple[Image.Image, dict[str, Any]]:
        if self.padding > 0:
            image = TF.pad(image, self.padding, fill=self.fill)
        w, h = image.size
        th, tw = self.size
        if self.pad_if_needed:
            if w < tw:
                image = TF.pad(image, (tw - w, 0), fill=self.fill)
            if h < th:
                image = TF.pad(image, (0, th - h), fill=self.fill)
            w, h = image.size
        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        image = TF.crop(image, i, j, th, tw)
        # Note: box cropping is not implemented here; for detection use
        # dedicated detection-specific transforms.
        return image, target


@TRANSFORM_REGISTRY.register
class CenterCrop:
    """Center-crop the image to a fixed size.

    Args:
        size: ``(H, W)`` or a single int.
    """

    def __init__(self, size: int | tuple[int, int]) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)

    def __call__(
        self, image: Image.Image, target: dict[str, Any]
    ) -> tuple[Image.Image, dict[str, Any]]:
        image = TF.center_crop(image, list(self.size))
        return image, target


@TRANSFORM_REGISTRY.register
class ToTensor:
    """Convert a PIL Image to a float tensor in ``[0, 1]``."""

    def __call__(
        self, image: Image.Image, target: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return TF.to_tensor(image), target


@TRANSFORM_REGISTRY.register
class Normalize:
    """Normalize a tensor image with mean and std.

    Args:
        mean: Per-channel mean (e.g. ``[0.485, 0.456, 0.406]``).
        std: Per-channel std (e.g. ``[0.229, 0.224, 0.225]``).
    """

    def __init__(self, mean: list[float], std: list[float]) -> None:
        self.mean = mean
        self.std = std

    def __call__(
        self, image: torch.Tensor, target: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return TF.normalize(image, mean=self.mean, std=self.std), target
