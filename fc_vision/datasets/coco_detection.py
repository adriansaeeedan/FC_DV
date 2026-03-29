"""COCO object detection dataset for fc-vision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from fc_vision.datasets.base import BaseDataset
from fc_vision.datasets.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register
class COCODetection(BaseDataset):
    """COCO detection dataset.

    Requires ``pycocotools``::

        pip install pycocotools

    Expects the standard COCO directory layout::

        root/
          train2017/          ← images
          val2017/
          annotations/
            instances_train2017.json
            instances_val2017.json

    Each ``__getitem__`` returns ``(image_tensor, target)`` where target contains:

    * ``image_id`` (int)
    * ``boxes``    (FloatTensor[N, 4], xyxy format)
    * ``labels``   (Int64Tensor[N], 1-indexed COCO category IDs)
    * ``area``     (FloatTensor[N])
    * ``iscrowd``  (Int64Tensor[N])

    Note: Images with zero valid (non-crowd) annotations are skipped.

    Args:
        root: Path to the image directory (e.g. ``/data/coco/train2017``).
        ann_file: Path to the COCO annotation JSON file.
        transforms: List of fc-vision transform objects.
        remove_crowd: If True (default), skip crowd annotations.
    """

    def __init__(
        self,
        root: str | Path,
        ann_file: str | Path,
        transforms: list | None = None,
        remove_crowd: bool = True,
    ) -> None:
        super().__init__(transforms=transforms)
        try:
            from pycocotools.coco import COCO
        except ImportError as e:
            raise ImportError(
                "pycocotools is required for COCODetection. "
                "Install it with: pip install pycocotools"
            ) from e

        self.root = Path(root)
        self.remove_crowd = remove_crowd
        self.coco = COCO(str(ann_file))

        # Only keep images that have at least one valid annotation
        all_ids = list(self.coco.imgs.keys())
        self.ids: list[int] = []
        for img_id in all_ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False if remove_crowd else None)
            if len(ann_ids) > 0:
                self.ids.append(img_id)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        img_id = self.ids[index]
        img_info = self.coco.loadImgs(img_id)[0]
        image_path = self.root / img_info["file_name"]
        image = Image.open(image_path).convert("RGB")

        ann_ids = self.coco.getAnnIds(
            imgIds=img_id,
            iscrowd=False if self.remove_crowd else None,
        )
        anns = self.coco.loadAnns(ann_ids)

        boxes, labels, areas, crowds = [], [], [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])       # xywh → xyxy
            labels.append(ann["category_id"])
            areas.append(ann["area"])
            crowds.append(ann.get("iscrowd", 0))

        target: dict[str, Any] = {
            "image_id": img_id,
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(crowds, dtype=torch.int64),
        }

        image, target = self._apply_transforms(image, target)
        return image, target
