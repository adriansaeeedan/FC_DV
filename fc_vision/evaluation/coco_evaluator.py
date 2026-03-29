"""COCO mAP evaluator for fc-vision.

Requires ``pycocotools``::

    pip install pycocotools
"""

from __future__ import annotations

import copy
import io
import logging
from contextlib import redirect_stdout
from typing import Any

import torch

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.evaluation.registry import EVALUATOR_REGISTRY

logger = logging.getLogger(__name__)


@EVALUATOR_REGISTRY.register
class COCOEvaluator(BaseEvaluator):
    """Accumulates detection predictions and computes COCO mAP metrics.

    Wraps ``pycocotools.cocoeval.COCOeval``.

    Args:
        coco_gt: A ``pycocotools.coco.COCO`` ground-truth object.
                 If ``None``, you must call :meth:`set_coco_gt` before evaluating.
        iou_types: List of IoU types to evaluate.  Currently only ``["bbox"]``
                   is supported.
    """

    def __init__(
        self,
        coco_gt: Any | None = None,
        iou_types: list[str] | None = None,
    ) -> None:
        self._coco_gt = coco_gt
        self.iou_types = iou_types or ["bbox"]
        self._predictions: list[dict] = []

    def set_coco_gt(self, coco_gt: Any) -> None:
        """Set the COCO ground-truth object (for tasks that build it lazily)."""
        self._coco_gt = coco_gt

    def reset(self) -> None:
        self._predictions = []

    def process(
        self,
        predictions: list[dict[str, Any]],
        targets: list[dict[str, Any]],
    ) -> None:
        """Accumulate one batch of predictions.

        Args:
            predictions: List of per-image dicts with keys:
                - ``"image_id"`` (int)
                - ``"boxes"``    (FloatTensor[N, 4], xyxy)
                - ``"labels"``   (Int64Tensor[N])
                - ``"scores"``   (FloatTensor[N])
            targets: List of per-image ground-truth dicts (not used here —
                     ground truth comes from the COCO object).
        """
        for pred in predictions:
            image_id = int(pred["image_id"])
            boxes = pred["boxes"]        # xyxy
            labels = pred["labels"]
            scores = pred["scores"]

            if isinstance(boxes, torch.Tensor):
                boxes = boxes.cpu().tolist()
            if isinstance(labels, torch.Tensor):
                labels = labels.cpu().tolist()
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().tolist()

            for box, label, score in zip(boxes, labels, scores):
                x1, y1, x2, y2 = box
                self._predictions.append({
                    "image_id": image_id,
                    "category_id": int(label),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],   # xyxy → xywh
                    "score": float(score),
                })

    def evaluate(self) -> dict[str, float]:
        """Run COCOeval and return metric dict.

        Returns:
            Dict with keys: ``mAP``, ``mAP_50``, ``mAP_75``,
            ``mAP_s``, ``mAP_m``, ``mAP_l``,
            ``mAR_1``, ``mAR_10``, ``mAR_100``,
            ``mAR_s``, ``mAR_m``, ``mAR_l``.
        """
        try:
            from pycocotools.cocoeval import COCOeval
        except ImportError as e:
            raise ImportError(
                "pycocotools is required for COCOEvaluator. "
                "Install with: pip install pycocotools"
            ) from e

        if self._coco_gt is None:
            raise RuntimeError(
                "COCOEvaluator requires a COCO ground-truth object. "
                "Call set_coco_gt(coco) before evaluating."
            )

        if not self._predictions:
            logger.warning("COCOEvaluator: no predictions accumulated — returning zeros.")
            return {k: 0.0 for k in _METRIC_NAMES}

        coco_gt = self._coco_gt
        coco_dt = coco_gt.loadRes(copy.deepcopy(self._predictions))

        results: dict[str, float] = {}
        for iou_type in self.iou_types:
            coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
            # Suppress pycocotools stdout
            with redirect_stdout(io.StringIO()):
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()

            stats = coco_eval.stats
            if iou_type == "bbox":
                for name, value in zip(_METRIC_NAMES, stats):
                    results[name] = float(value) * 100.0   # convert 0-1 → 0-100

        return results


_METRIC_NAMES = [
    "mAP", "mAP_50", "mAP_75",
    "mAP_s", "mAP_m", "mAP_l",
    "mAR_1", "mAR_10", "mAR_100",
    "mAR_s", "mAR_m", "mAR_l",
]
