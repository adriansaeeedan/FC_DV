"""Base class for all fc-vision datasets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch.utils.data import Dataset


class BaseDataset(ABC, Dataset):
    """Abstract base for every dataset in fc-vision.

    Subclasses must implement :meth:`__len__` and :meth:`__getitem__`.

    ``__getitem__`` must return a 2-tuple ``(image, target)`` where:

    * ``image`` is a float ``torch.Tensor`` of shape ``(C, H, W)``
      with values in ``[0, 1]`` (or normalised).
    * ``target`` is a task-specific dict.  Common keys:

      - ``image_id`` (int or str)
      - ``boxes``   (``FloatTensor[N, 4]``, xyxy format)
      - ``labels``  (``LongTensor[N]``)
      - ``masks``   (``BoolTensor[N, H, W]``) — segmentation only
      - ``track_id``(``LongTensor[N]``)       — tracking only

    Transforms are applied inside ``__getitem__`` before returning.
    """

    def __init__(self, transforms: list | None = None) -> None:
        super().__init__()
        self.transforms: list = transforms or []

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""

    @abstractmethod
    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        """Return (image_tensor, target_dict) for *index*."""

    def _apply_transforms(
        self,
        image: Any,
        target: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Apply the registered transform pipeline in order."""
        for t in self.transforms:
            image, target = t(image, target)
        return image, target
