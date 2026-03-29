"""Panoptic Quality (PQ) evaluator for fc-vision.

Implements PQ, SQ, RQ directly without requiring panopticapi, following:
  Kirillov et al., "Panoptic Segmentation", CVPR 2019.

PQ = SQ × RQ
SQ = mean IoU of matched (TP) segment pairs
RQ = TP / (TP + ½FP + ½FN)   (equivalent to F1 score on segment detection)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from fc_vision.evaluation.base import BaseEvaluator
from fc_vision.evaluation.registry import EVALUATOR_REGISTRY


def _compute_iou_matrix(
    pred_seg: torch.Tensor,
    gt_seg: torch.Tensor,
    pred_ids: list[int],
    gt_ids: list[int],
) -> dict[tuple[int, int], float]:
    """Compute pairwise IoU between all predicted and GT segments."""
    iou_map: dict[tuple[int, int], float] = {}
    for pid in pred_ids:
        pmask = pred_seg == pid
        for gid in gt_ids:
            gmask = gt_seg == gid
            intersection = (pmask & gmask).sum().item()
            if intersection == 0:
                continue
            union = (pmask | gmask).sum().item()
            iou_map[(pid, gid)] = intersection / union
    return iou_map


@EVALUATOR_REGISTRY.register
class PanopticEvaluator(BaseEvaluator):
    """Accumulates panoptic predictions and computes PQ/SQ/RQ.

    Args:
        categories: Dict mapping ``category_id`` → ``{"isthing": bool, "name": str}``.
                    If ``None``, all encountered categories are treated as "stuff".
        iou_threshold: IoU threshold for matching (default 0.5, per the paper).
    """

    def __init__(
        self,
        categories: dict[int, dict] | None = None,
        iou_threshold: float = 0.5,
    ) -> None:
        self._categories = categories or {}
        self._iou_threshold = iou_threshold
        self._stats: dict[int, dict[str, float]] = defaultdict(
            lambda: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "iou_sum": 0.0}
        )

    def reset(self) -> None:
        self._stats = defaultdict(
            lambda: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "iou_sum": 0.0}
        )

    def process(
        self,
        predictions: list[dict[str, Any]],
        targets: list[dict[str, Any]],
    ) -> None:
        """Accumulate one batch.

        Args:
            predictions: List of per-image prediction dicts, each with:
                - ``"panoptic_seg"``   LongTensor (H, W) — predicted segment IDs
                - ``"segments_info"``  list of dicts with ``id``, ``category_id``
            targets: List of per-image ground-truth dicts, each with:
                - ``"panoptic_seg"``   LongTensor (H, W) — GT segment IDs
                - ``"segments_info"``  list of dicts with ``id``, ``category_id``
        """
        for pred, target in zip(predictions, targets):
            self._process_single(pred, target)

    def evaluate(self) -> dict[str, float]:
        """Compute PQ, SQ, RQ averaged across all categories.

        Returns:
            Dict with keys ``pq``, ``sq``, ``rq``,
            ``pq_things``, ``pq_stuff``, plus per-category values.
        """
        all_pq, all_sq, all_rq = [], [], []
        thing_pq, stuff_pq = [], []

        for cat_id, s in self._stats.items():
            tp, fp, fn, iou_sum = s["tp"], s["fp"], s["fn"], s["iou_sum"]
            if tp + fp + fn == 0:
                continue
            rq = tp / (tp + 0.5 * fp + 0.5 * fn)
            sq = iou_sum / tp if tp > 0 else 0.0
            pq = sq * rq

            all_pq.append(pq)
            all_sq.append(sq)
            all_rq.append(rq)

            cat = self._categories.get(cat_id, {})
            if cat.get("isthing", False):
                thing_pq.append(pq)
            else:
                stuff_pq.append(pq)

        def _mean(lst: list[float]) -> float:
            return (sum(lst) / len(lst) * 100.0) if lst else 0.0

        return {
            "pq":         _mean(all_pq),
            "sq":         _mean(all_sq),
            "rq":         _mean(all_rq),
            "pq_things":  _mean(thing_pq),
            "pq_stuff":   _mean(stuff_pq),
        }

    # ------------------------------------------------------------------

    def _process_single(
        self,
        pred: dict[str, Any],
        target: dict[str, Any],
    ) -> None:
        pred_seg = pred["panoptic_seg"]   # (H, W) long
        gt_seg = target["panoptic_seg"]   # (H, W) long

        pred_info = {seg["id"]: seg for seg in pred.get("segments_info", [])}
        gt_info = {seg["id"]: seg for seg in target.get("segments_info", [])}

        # Group segments by category
        cat_to_pred: dict[int, list[int]] = defaultdict(list)
        cat_to_gt: dict[int, list[int]] = defaultdict(list)

        for seg_id, seg in pred_info.items():
            cat_to_pred[seg["category_id"]].append(seg_id)
        for seg_id, seg in gt_info.items():
            cat_to_gt[seg["category_id"]].append(seg_id)

        all_cats = set(cat_to_pred) | set(cat_to_gt)

        for cat_id in all_cats:
            p_ids = cat_to_pred.get(cat_id, [])
            g_ids = cat_to_gt.get(cat_id, [])

            iou_map = _compute_iou_matrix(pred_seg, gt_seg, p_ids, g_ids)
            matched_p: set[int] = set()
            matched_g: set[int] = set()

            # Greedy matching (IoU > threshold guarantees unique matching)
            for (pid, gid), iou in sorted(iou_map.items(), key=lambda x: -x[1]):
                if iou < self._iou_threshold:
                    break
                if pid in matched_p or gid in matched_g:
                    continue
                matched_p.add(pid)
                matched_g.add(gid)
                self._stats[cat_id]["tp"] += 1
                self._stats[cat_id]["iou_sum"] += iou

            self._stats[cat_id]["fp"] += len(p_ids) - len(matched_p)
            self._stats[cat_id]["fn"] += len(g_ids) - len(matched_g)
