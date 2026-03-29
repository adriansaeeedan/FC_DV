"""MOT17 / MOT20 dataset loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from fc_vision.datasets.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register
class MOTDataset(Dataset):
    """Dataset for MOT Challenge sequences (MOT17 / MOT20).

    Directory layout expected::

        root/
          MOT17-02-FRCNN/
            img1/
              000001.jpg
              000002.jpg
              ...
            gt/
              gt.txt      # frame, id, x, y, w, h, conf, class, visibility

    Each ``__getitem__`` call returns a single sequence as
    ``(frames, targets)`` where:

    * ``frames``: list of ``(C, H, W)`` float tensors (length = sequence length).
    * ``targets``: list of dicts, one per frame, with keys:
        - ``boxes``  – (N, 4) float tensor in xyxy format
        - ``track_ids`` – (N,) long tensor
        - ``frame_id`` – int
        - ``seq_name`` – str

    Args:
        root: Root directory containing sequence subdirectories.
        split: ``"train"`` or ``"test"`` (test sequences have no gt.txt).
        sequences: Optional list of sequence names to load.  If ``None`` all
                   sequences found under ``root`` are used.
        min_visibility: GT annotations with visibility below this are skipped.
        gt_class_id: Only keep GT detections with this class ID (1 = pedestrian).
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        sequences: list[str] | None = None,
        min_visibility: float = 0.0,
        gt_class_id: int = 1,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.min_visibility = min_visibility
        self.gt_class_id = gt_class_id

        if sequences is not None:
            self._seqs = sequences
        else:
            self._seqs = sorted(
                d.name for d in self.root.iterdir() if d.is_dir()
            )

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._seqs)

    def __getitem__(self, idx: int) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
        seq_name = self._seqs[idx]
        seq_dir = self.root / seq_name
        img_dir = seq_dir / "img1"

        img_paths = sorted(img_dir.glob("*.jpg"))
        gt = self._load_gt(seq_dir / "gt" / "gt.txt", len(img_paths))

        frames: list[torch.Tensor] = []
        targets: list[dict[str, Any]] = []

        for frame_idx, img_path in enumerate(img_paths):
            frame_id = frame_idx + 1  # MOT uses 1-based frame IDs
            image = Image.open(img_path).convert("RGB")
            tensor = torch.from_numpy(
                __import__("numpy").array(image, dtype="float32") / 255.0
            ).permute(2, 0, 1)  # (C, H, W)

            ann = gt.get(frame_id, {"boxes": [], "track_ids": []})
            boxes = torch.tensor(ann["boxes"], dtype=torch.float32).reshape(-1, 4)
            track_ids = torch.tensor(ann["track_ids"], dtype=torch.long)

            frames.append(tensor)
            targets.append({
                "boxes": boxes,
                "track_ids": track_ids,
                "frame_id": frame_id,
                "seq_name": seq_name,
            })

        return frames, targets

    # ------------------------------------------------------------------

    def _load_gt(self, gt_path: Path, n_frames: int) -> dict[int, dict]:
        """Parse gt.txt and return per-frame annotation dicts."""
        gt: dict[int, dict] = {}
        if not gt_path.exists():
            return gt

        with gt_path.open() as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                if len(parts) < 9:
                    continue
                frame = int(parts[0])
                track_id = int(parts[1])
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                conf = float(parts[6])
                cls = int(parts[7])
                vis = float(parts[8])

                if conf == 0:          # ignore flag
                    continue
                if cls != self.gt_class_id:
                    continue
                if vis < self.min_visibility:
                    continue

                # xywh → xyxy
                box = [x, y, x + w, y + h]
                if frame not in gt:
                    gt[frame] = {"boxes": [], "track_ids": []}
                gt[frame]["boxes"].append(box)
                gt[frame]["track_ids"].append(track_id)

        return gt
