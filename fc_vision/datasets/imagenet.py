"""ImageNet (ImageFolder-compatible) dataset for fc-vision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torchvision.datasets as tv_datasets

from fc_vision.datasets.base import BaseDataset
from fc_vision.datasets.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register
class ImageNet(BaseDataset):
    """Wrapper around ``torchvision.datasets.ImageFolder`` for ImageNet.

    Expects the dataset laid out as::

        root/
          train/
            class_a/
              img1.JPEG ...
            class_b/
              ...
          val/
            ...

    Args:
        root: Path to the split directory (e.g. ``/data/imagenet/train``).
        transforms: List of fc-vision transform objects applied in sequence.
    """

    def __init__(
        self,
        root: str | Path,
        transforms: list | None = None,
    ) -> None:
        super().__init__(transforms=transforms)
        self._dataset = tv_datasets.ImageFolder(root=str(root))

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        image, label = self._dataset[index]   # PIL Image, int
        target = {"labels": torch.tensor(label, dtype=torch.long), "image_id": index}
        image, target = self._apply_transforms(image, target)
        return image, target

    @property
    def class_to_idx(self) -> dict[str, int]:
        return self._dataset.class_to_idx

    @property
    def classes(self) -> list[str]:
        return self._dataset.classes
