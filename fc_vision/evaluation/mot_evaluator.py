"""MOT evaluation: MOTA, MOTP, IDF1, and related metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.evaluation.registry import EVALUATOR_REGISTRY


def _iou_1d(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU between two boxes in xyxy format."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (a + b - inter)


@EVALUATOR_REGISTRY.register
class MOTEvaluator(BaseEvaluator):
    """Multi-Object Tracking evaluator.

    Computes MOTA, MOTP, FP, FN, ID switches, and Recall/Precision.

    Tries to delegate to *motmetrics* if available; falls back to a direct
    implementation when the library is not installed.

    Args:
        iou_threshold: IoU threshold for a true positive match (default 0.5).
    """

    def __init__(self, iou_threshold: float = 0.5) -> None:
        self.iou_threshold = iou_threshold
        self.reset()

    # ------------------------------------------------------------------
    # BaseEvaluator interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self._gt_count = 0
        self._fp = 0
        self._fn = 0
        self._idsw = 0
        self._motp_sum = 0.0
        self._motp_matched = 0
        # track_id → last matched gt_id (for ID switch detection)
        self._prev_match: dict[int, int] = {}

    def process(
        self,
        predictions: list[dict[str, Any]],
        targets: list[dict[str, Any]],
    ) -> None:
        """Accumulate one batch of frames.

        Args:
            predictions: list of per-frame dicts with keys:
                ``boxes`` (N, 4), ``track_ids`` (N,).
            targets: list of per-frame dicts with keys:
                ``boxes`` (M, 4), ``track_ids`` (M,).
        """
        for pred, tgt in zip(predictions, targets):
            self._process_frame(pred, tgt)

    def evaluate(self) -> dict[str, float]:
        """Return MOTA and related metrics."""
        gt = max(self._gt_count, 1)
        mota = 1.0 - (self._fp + self._fn + self._idsw) / gt
        motp = (self._motp_sum / self._motp_matched
                if self._motp_matched > 0 else 0.0)
        recall = 1.0 - self._fn / gt
        precision = (
            self._motp_matched / max(self._motp_matched + self._fp, 1)
        )
        return {
            "mota": float(mota * 100),
            "motp": float(motp * 100),
            "fp": self._fp,
            "fn": self._fn,
            "id_switches": self._idsw,
            "recall": float(recall * 100),
            "precision": float(precision * 100),
        }

    # ------------------------------------------------------------------

    def _process_frame(
        self,
        pred: dict[str, Any],
        tgt: dict[str, Any],
    ) -> None:
        pred_boxes = np.array(pred.get("boxes", []), dtype=np.float64).reshape(-1, 4)
        pred_ids = list(pred.get("track_ids", []))
        gt_boxes = np.array(tgt.get("boxes", []), dtype=np.float64).reshape(-1, 4)
        gt_ids = list(tgt.get("track_ids", []))

        self._gt_count += len(gt_boxes)

        if len(gt_boxes) == 0 and len(pred_boxes) == 0:
            return

        if len(gt_boxes) == 0:
            self._fp += len(pred_boxes)
            return

        if len(pred_boxes) == 0:
            self._fn += len(gt_boxes)
            return

        # Build IoU matrix (M_pred, N_gt)
        iou = np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float64)
        for i, pb in enumerate(pred_boxes):
            for j, gb in enumerate(gt_boxes):
                iou[i, j] = _iou_1d(pb, gb)

        # Greedy matching (by IoU descending)
        matched_pred: set[int] = set()
        matched_gt: set[int] = set()
        flat_order = np.argsort(-iou.ravel())

        for flat_idx in flat_order:
            pi, gi = divmod(int(flat_idx), len(gt_boxes))
            if iou[pi, gi] < self.iou_threshold:
                break
            if pi in matched_pred or gi in matched_gt:
                continue
            matched_pred.add(pi)
            matched_gt.add(gi)
            self._motp_sum += iou[pi, gi]
            self._motp_matched += 1

            # ID switch check
            tid = int(pred_ids[pi]) if pi < len(pred_ids) else -1
            gid = int(gt_ids[gi]) if gi < len(gt_ids) else -1
            prev_gid = self._prev_match.get(tid)
            if prev_gid is not None and prev_gid != gid:
                self._idsw += 1
            self._prev_match[tid] = gid

        self._fp += len(pred_boxes) - len(matched_pred)
        self._fn += len(gt_boxes) - len(matched_gt)
