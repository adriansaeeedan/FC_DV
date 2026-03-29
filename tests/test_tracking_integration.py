"""Integration tests for the TrackingTask."""

from __future__ import annotations

import torch
import numpy as np
import pytest

from fc_vision.tracking.sort import SORT
from fc_vision.evaluation.mot_evaluator import MOTEvaluator


# ------------------------------------------------------------------
# Synthetic sequence helpers
# ------------------------------------------------------------------

def _linear_boxes(n_frames: int, x_start: int = 0, step: int = 5) -> list[np.ndarray]:
    """Generate a linearly moving box over n_frames."""
    return [
        np.array([[x_start + i * step, 10, x_start + i * step + 40, 50, 0.95]])
        for i in range(n_frames)
    ]


# ------------------------------------------------------------------
# SORT integration tests
# ------------------------------------------------------------------

def test_sort_tracks_linear_motion():
    """SORT should maintain a stable ID for a smoothly moving object."""
    tracker = SORT(max_age=1, min_hits=1, iou_threshold=0.3)
    frames = _linear_boxes(10, x_start=0, step=3)

    track_ids = set()
    for dets in frames:
        result = tracker.update(dets)
        for r in result:
            track_ids.add(int(r[4]))

    assert len(track_ids) == 1, "Smoothly moving object should keep one track ID"


def test_sort_two_crossing_objects():
    """Two objects that never overlap should maintain distinct IDs."""
    tracker = SORT(max_age=1, min_hits=1, iou_threshold=0.3)

    ids_seen: set[int] = set()
    for i in range(8):
        dets = np.array([
            [i * 5,       10, i * 5 + 30,       40, 0.9],
            [200 - i * 5, 10, 230 - i * 5,       40, 0.9],
        ], dtype=np.float64)
        result = tracker.update(dets)
        for r in result:
            ids_seen.add(int(r[4]))

    assert len(ids_seen) == 2


def test_sort_object_disappears_and_reappears():
    """When an object disappears for longer than max_age, a new ID is assigned."""
    tracker = SORT(max_age=1, min_hits=1, iou_threshold=0.3)
    box = np.array([[0, 0, 50, 50, 0.9]])

    ids_phase1: set[int] = set()
    for _ in range(5):
        result = tracker.update(box)
        for r in result:
            ids_phase1.add(int(r[4]))

    # Gap of 3 frames — exceeds max_age=1
    for _ in range(3):
        tracker.update(np.empty((0, 5)))

    ids_phase2: set[int] = set()
    for _ in range(5):
        result = tracker.update(box)
        for r in result:
            ids_phase2.add(int(r[4]))

    assert ids_phase1.isdisjoint(ids_phase2), (
        "Re-appearing object after long gap should get a fresh ID"
    )


# ------------------------------------------------------------------
# MOTEvaluator + SORT end-to-end
# ------------------------------------------------------------------

def test_sort_plus_evaluator_perfect():
    """End-to-end: perfect tracking on a synthetic sequence → MOTA ≈ 100."""
    tracker = SORT(max_age=1, min_hits=1, iou_threshold=0.3)
    evaluator = MOTEvaluator(iou_threshold=0.5)

    box = [0, 0, 50, 50]
    for frame_idx in range(10):
        det = np.array([[*box, 0.95]])
        tracks = tracker.update(det)

        pred_boxes = [list(t[:4]) for t in tracks]
        pred_ids = [int(t[4]) for t in tracks]

        evaluator.process(
            [{"boxes": pred_boxes, "track_ids": pred_ids}],
            [{"boxes": [box], "track_ids": [42]}],
        )

    results = evaluator.evaluate()
    assert results["mota"] == pytest.approx(100.0, abs=1.0)
    assert results["fp"] == 0
    assert results["fn"] == 0
