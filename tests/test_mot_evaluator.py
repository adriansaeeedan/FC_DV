"""Unit tests for MOTEvaluator."""

from __future__ import annotations

import torch
import pytest

from fc_vision.evaluation.mot_evaluator import MOTEvaluator


def _frame(boxes, track_ids):
    return {
        "boxes": boxes,
        "track_ids": track_ids,
        "frame_id": 1,
    }


def test_perfect_tracking_mota():
    """MOTA should be 100 when predictions exactly match GT."""
    ev = MOTEvaluator(iou_threshold=0.5)
    boxes = [[0, 0, 50, 50], [100, 100, 150, 150]]
    pred = _frame(boxes, [1, 2])
    tgt = _frame(boxes, [1, 2])
    ev.process([pred], [tgt])
    results = ev.evaluate()
    assert results["mota"] == pytest.approx(100.0, abs=1e-3)
    assert results["fp"] == 0
    assert results["fn"] == 0
    assert results["id_switches"] == 0


def test_no_predictions_mota_zero():
    # 0 preds, 1 GT → MOTA = 1 - (FP=0 + FN=1 + IDSW=0) / GT=1 = 0%
    ev = MOTEvaluator()
    tgt = _frame([[0, 0, 50, 50]], [1])
    pred = _frame([], [])
    ev.process([pred], [tgt])
    results = ev.evaluate()
    assert results["fn"] == 1
    assert results["mota"] == pytest.approx(0.0, abs=1e-3)


def test_false_positives():
    ev = MOTEvaluator()
    pred = _frame([[0, 0, 50, 50], [200, 200, 250, 250]], [1, 2])
    tgt = _frame([[0, 0, 50, 50]], [1])
    ev.process([pred], [tgt])
    results = ev.evaluate()
    assert results["fp"] == 1
    assert results["fn"] == 0


def test_id_switch_detected():
    ev = MOTEvaluator(iou_threshold=0.5)
    box = [[0, 0, 100, 100]]
    # Frame 1: pred track 1 matched to GT track A
    ev.process([_frame(box, [1])], [_frame(box, [10])])
    # Frame 2: same pred track 1 now overlaps GT track B (different GT id)
    ev.process([_frame(box, [1])], [_frame(box, [99])])
    results = ev.evaluate()
    assert results["id_switches"] >= 1


def test_reset_clears_state():
    ev = MOTEvaluator()
    ev.process([_frame([[0, 0, 50, 50]], [1])], [_frame([[0, 0, 50, 50]], [1])])
    ev.reset()
    results = ev.evaluate()
    assert results["fp"] == 0
    assert results["fn"] == 0


def test_accumulation_across_frames():
    ev = MOTEvaluator(iou_threshold=0.5)
    box = [[0, 0, 50, 50]]
    for _ in range(5):
        ev.process([_frame(box, [1])], [_frame(box, [1])])
    results = ev.evaluate()
    assert results["mota"] == pytest.approx(100.0, abs=1e-3)


def test_registered():
    from fc_vision.evaluation.registry import EVALUATOR_REGISTRY
    assert "MOTEvaluator" in EVALUATOR_REGISTRY
    ev = EVALUATOR_REGISTRY.build({"type": "MOTEvaluator", "iou_threshold": 0.5})
    assert isinstance(ev, MOTEvaluator)
