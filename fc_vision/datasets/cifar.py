"""CIFAR-10 / CIFAR-100 datasets for fc-vision.

Used for fast end-to-end validation of the classification pipeline
without requiring a full ImageNet download.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torchvision.datasets as tv_datasets

from fc_vision.datasets.base import BaseDataset
from fc_vision.datasets.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register
class CIFAR10(BaseDataset):
    """CIFAR-10 dataset.

    Args:
        root: Directory where the dataset is stored / downloaded.
        train: If True, use the training split; else the test split.
        download: Download the dataset if not already present.
        transforms: List of fc-vision transform objects.
    """

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        download: bool = True,
        transforms: list | None = None,
    ) -> None:
        super().__init__(transforms=transforms)
        self._dataset = tv_datasets.CIFAR10(
            root=str(root), train=train, download=download
        )
        self.num_classes = 10

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        image, label = self._dataset[index]
        target = {"labels": torch.tensor(label, dtype=torch.long), "image_id": index}
        image, target = self._apply_transforms(image, target)
        return image, target


@DATASET_REGISTRY.register
class CIFAR100(BaseDataset):
    """CIFAR-100 dataset.

    Args:
        root: Directory where the dataset is stored / downloaded.
        train: If True, use the training split; else the test split.
        download: Download the dataset if not already present.
        transforms: List of fc-vision transform objects.
    """

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        download: bool = True,
        transforms: list | None = None,
    ) -> None:
        super().__init__(transforms=transforms)
        self._dataset = tv_datasets.CIFAR100(
            root=str(root), train=train, download=download
        )
        self.num_classes = 100

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        image, label = self._dataset[index]
        target = {"labels": torch.tensor(label, dtype=torch.long), "image_id": index}
        image, target = self._apply_transforms(image, target)
        return image, target
