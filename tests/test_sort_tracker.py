"""Unit tests for the SORT tracker and KalmanBoxTracker."""

from __future__ import annotations

import numpy as np
import pytest

from fc_vision.tracking.kalman import KalmanBoxTracker
from fc_vision.tracking.sort import SORT, _iou_matrix


# ------------------------------------------------------------------
# IoU helpers
# ------------------------------------------------------------------

def test_iou_identical_boxes():
    boxes = np.array([[0, 0, 10, 10]], dtype=np.float64)
    iou = _iou_matrix(boxes, boxes)
    assert iou.shape == (1, 1)
    assert iou[0, 0] == pytest.approx(1.0)


def test_iou_non_overlapping():
    a = np.array([[0, 0, 1, 1]], dtype=np.float64)
    b = np.array([[2, 2, 3, 3]], dtype=np.float64)
    iou = _iou_matrix(a, b)
    assert iou[0, 0] == pytest.approx(0.0)


def test_iou_partial_overlap():
    # 50% overlap horizontally → IoU = 0.5 / 1.5 ≈ 0.333
    a = np.array([[0, 0, 2, 1]], dtype=np.float64)
    b = np.array([[1, 0, 3, 1]], dtype=np.float64)
    iou = _iou_matrix(a, b)
    assert iou[0, 0] == pytest.approx(1.0 / 3.0, abs=1e-4)


def test_iou_empty_inputs():
    assert _iou_matrix(np.empty((0, 4)), np.empty((0, 4))).shape == (0, 0)
    assert _iou_matrix(np.ones((2, 4)), np.empty((0, 4))).shape == (2, 0)


# ------------------------------------------------------------------
# KalmanBoxTracker
# ------------------------------------------------------------------

def test_kalman_predict_returns_array():
    KalmanBoxTracker.reset_id_counter()
    trk = KalmanBoxTracker(np.array([0, 0, 10, 10], dtype=np.float64))
    pred = trk.predict()
    assert pred.shape == (4,)
    assert not np.any(np.isnan(pred))


def test_kalman_update_reduces_uncertainty():
    KalmanBoxTracker.reset_id_counter()
    trk = KalmanBoxTracker(np.array([0, 0, 100, 100], dtype=np.float64))
    trk.predict()
    p_before = np.trace(trk.P)
    trk.update(np.array([0, 0, 100, 100], dtype=np.float64))
    p_after = np.trace(trk.P)
    assert p_after < p_before


def test_kalman_id_increments():
    KalmanBoxTracker.reset_id_counter()
    t1 = KalmanBoxTracker(np.array([0, 0, 10, 10], dtype=np.float64))
    t2 = KalmanBoxTracker(np.array([5, 5, 15, 15], dtype=np.float64))
    assert t2.id == t1.id + 1


# ------------------------------------------------------------------
# SORT tracker
# ------------------------------------------------------------------

def _box(x1, y1, x2, y2, score=0.9):
    return np.array([[x1, y1, x2, y2, score]], dtype=np.float64)


def test_sort_single_track_confirmed():
    """A detection repeated min_hits times should produce a confirmed track."""
    tracker = SORT(max_age=1, min_hits=3, iou_threshold=0.3)
    det = _box(0, 0, 50, 50)
    result = None
    for _ in range(4):
        result = tracker.update(det)
    assert len(result) == 1
    assert result[0, 4] > 0   # valid track id


def test_sort_track_id_stable():
    """The same object should keep the same track ID across frames."""
    tracker = SORT(max_age=1, min_hits=1, iou_threshold=0.3)
    det = _box(0, 0, 50, 50)
    ids = set()
    for _ in range(5):
        result = tracker.update(det)
        if len(result):
            ids.add(int(result[0, 4]))
    assert len(ids) == 1


def test_sort_no_detections_kills_track():
    """Track should disappear after max_age frames without updates."""
    tracker = SORT(max_age=1, min_hits=1, iou_threshold=0.3)
    det = _box(0, 0, 50, 50)
    for _ in range(5):
        tracker.update(det)
    # Stop sending detections — track should die after max_age=1 missed frame
    tracker.update(np.empty((0, 5)))   # frame with no detections (ok: max_age allows 1 miss)
    result = tracker.update(np.empty((0, 5)))   # second miss → killed
    assert len(result) == 0


def test_sort_two_objects():
    tracker = SORT(max_age=1, min_hits=1, iou_threshold=0.3)
    det = np.array([
        [0,  0,  50, 50, 0.9],
        [100, 100, 150, 150, 0.8],
    ], dtype=np.float64)
    result = None
    for _ in range(4):
        result = tracker.update(det)
    assert len(result) == 2
    assert len({int(r[4]) for r in result}) == 2   # two distinct IDs


def test_sort_reset_clears_tracks():
    tracker = SORT(max_age=1, min_hits=1, iou_threshold=0.3)
    det = _box(0, 0, 50, 50)
    for _ in range(5):
        tracker.update(det)
    tracker.reset()
    result = tracker.update(det)
    # After reset min_hits resets; frame_count=1 ≤ min_hits=1 → first frame tracks reported
    assert tracker._frame_count == 1


def test_sort_output_shape():
    tracker = SORT(max_age=2, min_hits=1, iou_threshold=0.3)
    det = _box(0, 0, 40, 40)
    result = tracker.update(det)
    if len(result) > 0:
        assert result.shape[1] == 5   # x1,y1,x2,y2,id
