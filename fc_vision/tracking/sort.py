"""SORT: Simple Online and Realtime Tracking.

Reference: Bewley et al., 2016 — "Simple Online and Realtime Tracking".
"""

from __future__ import annotations

import numpy as np

from fc_vision.tracking.kalman import KalmanBoxTracker


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of boxes (xyxy format).

    Args:
        boxes_a: (M, 4)
        boxes_b: (N, 4)

    Returns:
        iou: (M, N)
    """
    M, N = len(boxes_a), len(boxes_b)
    if M == 0 or N == 0:
        return np.zeros((M, N), dtype=np.float64)

    # Broadcast: (M, 1, 4) vs (1, N, 4)
    a = boxes_a[:, None]   # (M, 1, 4)
    b = boxes_b[None]      # (1, N, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    union = area_a[:, None] + area_b[None] - intersection
    union = np.maximum(union, 1e-6)

    return intersection / union


def _linear_assignment(cost: np.ndarray) -> np.ndarray:
    """Run Hungarian algorithm on a cost matrix.

    Returns array of shape (K, 2) with matched [row, col] pairs.
    """
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(cost)
        return np.stack([rows, cols], axis=1)
    except ImportError:
        # Greedy fallback when scipy is not available
        matched: list[list[int]] = []
        used_rows, used_cols = set(), set()
        flat_idx = np.argsort(cost.ravel())
        for idx in flat_idx:
            r, c = divmod(int(idx), cost.shape[1])
            if r not in used_rows and c not in used_cols:
                matched.append([r, c])
                used_rows.add(r)
                used_cols.add(c)
        return np.array(matched, dtype=int).reshape(-1, 2)


class SORT:
    """SORT multi-object tracker.

    Args:
        max_age: Maximum number of frames a track can be missing before deletion.
        min_hits: Minimum number of hits before a track is reported.
        iou_threshold: Minimum IoU for a detection-track association.
    """

    def __init__(
        self,
        max_age: int = 1,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._trackers: list[KalmanBoxTracker] = []
        self._frame_count: int = 0

    # ------------------------------------------------------------------

    def update(self, detections: np.ndarray) -> np.ndarray:
        """Update tracker state with new detections.

        Args:
            detections: (M, 5) array [x1, y1, x2, y2, score].
                        Pass an empty array to signal a frame with no detections.

        Returns:
            (K, 5) array of active tracks: [x1, y1, x2, y2, track_id].
            Only tracks that have been confirmed (≥min_hits or first frames) are returned.
        """
        self._frame_count += 1

        # --- Predict all trackers ---
        predicted: list[np.ndarray] = []
        to_delete: list[int] = []
        for i, trk in enumerate(self._trackers):
            pred = trk.predict()
            if np.any(np.isnan(pred)):
                to_delete.append(i)
            else:
                predicted.append(pred)
        for i in reversed(to_delete):
            self._trackers.pop(i)

        pred_boxes = (
            np.array(predicted, dtype=np.float64)
            if predicted
            else np.empty((0, 4), dtype=np.float64)
        )

        # --- Match detections to predictions ---
        det_boxes = detections[:, :4] if len(detections) else np.empty((0, 4))
        matched, unmatched_dets, unmatched_trks = self._associate(det_boxes, pred_boxes)

        # --- Update matched trackers ---
        for det_idx, trk_idx in matched:
            self._trackers[trk_idx].update(det_boxes[det_idx])

        # --- Create new trackers for unmatched detections ---
        for det_idx in unmatched_dets:
            self._trackers.append(KalmanBoxTracker(det_boxes[det_idx]))

        # --- Collect results and purge dead tracks ---
        results: list[np.ndarray] = []
        alive: list[KalmanBoxTracker] = []
        for trk in self._trackers:
            if trk.time_since_update <= self.max_age:
                alive.append(trk)
                if (
                    trk.hit_streak >= self.min_hits
                    or self._frame_count <= self.min_hits
                ):
                    box = trk.get_state()
                    results.append(np.append(box, trk.id))
        self._trackers = alive

        return (
            np.array(results, dtype=np.float64)
            if results
            else np.empty((0, 5), dtype=np.float64)
        )

    def reset(self) -> None:
        """Reset tracker state (call between sequences)."""
        self._trackers.clear()
        self._frame_count = 0
        KalmanBoxTracker.reset_id_counter()

    # ------------------------------------------------------------------

    def _associate(
        self,
        det_boxes: np.ndarray,
        pred_boxes: np.ndarray,
    ) -> tuple[np.ndarray, list[int], list[int]]:
        """Associate detections with predicted boxes using IoU + Hungarian.

        Returns:
            matched: (K, 2) pairs of [det_idx, trk_idx]
            unmatched_dets: list of unmatched detection indices
            unmatched_trks: list of unmatched tracker indices
        """
        if len(pred_boxes) == 0:
            return (
                np.empty((0, 2), dtype=int),
                list(range(len(det_boxes))),
                [],
            )
        if len(det_boxes) == 0:
            return (
                np.empty((0, 2), dtype=int),
                [],
                list(range(len(pred_boxes))),
            )

        iou = _iou_matrix(det_boxes, pred_boxes)          # (M, N)
        cost = 1.0 - iou
        raw_matches = _linear_assignment(cost)            # (K, 2)

        matched: list[list[int]] = []
        unmatched_dets = list(range(len(det_boxes)))
        unmatched_trks = list(range(len(pred_boxes)))

        for det_idx, trk_idx in raw_matches:
            if iou[det_idx, trk_idx] < self.iou_threshold:
                # below threshold — treat as unmatched
                continue
            matched.append([det_idx, trk_idx])
            if det_idx in unmatched_dets:
                unmatched_dets.remove(det_idx)
            if trk_idx in unmatched_trks:
                unmatched_trks.remove(trk_idx)

        return np.array(matched, dtype=int).reshape(-1, 2), unmatched_dets, unmatched_trks
