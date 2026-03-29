"""COCO Panoptic Segmentation dataset for fc-vision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from fc_vision.datasets.base import BaseDataset
from fc_vision.datasets.registry import DATASET_REGISTRY


def _rgb_to_id(color: np.ndarray) -> np.ndarray:
    """Convert a 3-channel RGB array to a segment-ID array.

    COCO panoptic encodes segment IDs as R + G×256 + B×256² in the PNG.
    """
    return color[..., 0].astype(np.int32) + \
           color[..., 1].astype(np.int32) * 256 + \
           color[..., 2].astype(np.int32) * 256 ** 2


@DATASET_REGISTRY.register
class COCOPanoptic(BaseDataset):
    """COCO panoptic segmentation dataset.

    Expected layout::

        images_dir/           ← RGB images (e.g. train2017/)
        panoptic_dir/         ← Panoptic PNG files (one per image)
        ann_file              ← panoptic_train2017.json

    Each ``__getitem__`` returns ``(image_tensor, target)`` where target has:

    * ``image_id``     (int)
    * ``panoptic_seg`` (LongTensor[H, W]) — unique segment IDs (0 = void)
    * ``semantic_seg`` (LongTensor[H, W]) — per-pixel category IDs (255 = void)
    * ``segments_info`` (list of dicts) — ``id``, ``category_id``, ``isthing``, ``area``
    * ``boxes``        (FloatTensor[N, 4]) — xyxy bounding boxes of segments
    * ``labels``       (Int64Tensor[N])    — category IDs

    Args:
        images_dir: Path to the image directory.
        panoptic_dir: Path to the panoptic PNG directory.
        ann_file: Path to the COCO panoptic JSON annotation file.
        transforms: List of fc-vision transform objects.
    """

    def __init__(
        self,
        images_dir: str | Path,
        panoptic_dir: str | Path,
        ann_file: str | Path,
        transforms: list | None = None,
    ) -> None:
        super().__init__(transforms=transforms)
        self.images_dir = Path(images_dir)
        self.panoptic_dir = Path(panoptic_dir)

        with open(ann_file) as f:
            data = json.load(f)

        self._images: dict[int, dict] = {img["id"]: img for img in data["images"]}
        self._annotations: dict[int, dict] = {
            ann["image_id"]: ann for ann in data["annotations"]
        }
        self._categories: dict[int, dict] = {
            cat["id"]: cat for cat in data["categories"]
        }
        self.ids: list[int] = [img["id"] for img in data["images"]
                                if img["id"] in self._annotations]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        img_id = self.ids[index]
        img_info = self._images[img_id]
        ann = self._annotations[img_id]

        # Load image
        image = Image.open(self.images_dir / img_info["file_name"]).convert("RGB")

        # Load panoptic PNG → segment ID map
        pan_png = np.array(
            Image.open(self.panoptic_dir / ann["file_name"]).convert("RGB"),
            dtype=np.uint8,
        )
        segment_id_map = _rgb_to_id(pan_png)   # (H, W) int32

        # Build semantic_seg and collect segment metadata
        h, w = segment_id_map.shape
        semantic_seg = np.full((h, w), 255, dtype=np.int64)   # 255 = void
        segments_info: list[dict] = []
        boxes: list[list[float]] = []
        labels: list[int] = []

        for seg in ann["segments_info"]:
            seg_id = seg["id"]
            cat_id = seg["category_id"]
            cat = self._categories.get(cat_id, {})
            isthing = bool(cat.get("isthing", 0))

            mask = segment_id_map == seg_id
            if not mask.any():
                continue

            semantic_seg[mask] = cat_id

            # Bounding box from mask
            ys, xs = np.where(mask)
            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), \
                              float(xs.max()), float(ys.max())
            boxes.append([x1, y1, x2, y2])
            labels.append(cat_id)

            segments_info.append({
                "id": seg_id,
                "category_id": cat_id,
                "isthing": isthing,
                "area": int(mask.sum()),
                "iscrowd": seg.get("iscrowd", 0),
            })

        target: dict[str, Any] = {
            "image_id": img_id,
            "panoptic_seg": torch.from_numpy(segment_id_map.astype(np.int64)),
            "semantic_seg": torch.from_numpy(semantic_seg),
            "segments_info": segments_info,
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
        }

        image, target = self._apply_transforms(image, target)
        return image, target
