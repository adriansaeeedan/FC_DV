"""Unit tests for PanopticEvaluator (PQ/SQ/RQ)."""

import torch
import pytest

from fc_vision.evaluation.panoptic_evaluator import PanopticEvaluator


_CATS = {
    1: {"isthing": True,  "name": "cat"},
    2: {"isthing": True,  "name": "dog"},
    3: {"isthing": False, "name": "sky"},
}


def _make_pan_seg(h: int, w: int, mapping: dict[tuple, int]) -> torch.Tensor:
    """Build a panoptic_seg tensor.

    mapping: {(row_slice, col_slice): segment_id}
    """
    seg = torch.zeros(h, w, dtype=torch.long)
    for (rs, cs), sid in mapping.items():
        seg[rs, cs] = sid
    return seg


def test_perfect_match_pq_is_1():
    """PQ=1 when predictions perfectly match GT."""
    ev = PanopticEvaluator(categories=_CATS)
    ev.reset()

    pan_seg = _make_pan_seg(10, 10, {
        (slice(0, 5), slice(0, 10)): 1,   # segment id=1 → category 1
        (slice(5, 10), slice(0, 10)): 2,  # segment id=2 → category 2
    })
    info = [
        {"id": 1, "category_id": 1},
        {"id": 2, "category_id": 2},
    ]
    pred = {"panoptic_seg": pan_seg, "segments_info": info}
    target = {"panoptic_seg": pan_seg.clone(), "segments_info": info}

    ev.process([pred], [target])
    results = ev.evaluate()
    assert results["pq"] == pytest.approx(100.0, abs=1.0)
    assert results["sq"] == pytest.approx(100.0, abs=1.0)
    assert results["rq"] == pytest.approx(100.0, abs=1.0)


def test_no_predictions_pq_is_0():
    """PQ=0 when there are no predictions."""
    ev = PanopticEvaluator(categories=_CATS)
    ev.reset()
    pan_gt = _make_pan_seg(10, 10, {(slice(0, 10), slice(0, 10)): 1})
    gt_info = [{"id": 1, "category_id": 1}]
    pred = {"panoptic_seg": torch.zeros(10, 10, dtype=torch.long), "segments_info": []}
    target = {"panoptic_seg": pan_gt, "segments_info": gt_info}
    ev.process([pred], [target])
    results = ev.evaluate()
    assert results["pq"] == pytest.approx(0.0, abs=1.0)


def test_things_vs_stuff_separation():
    """pq_things and pq_stuff should reflect class types."""
    ev = PanopticEvaluator(categories=_CATS)
    ev.reset()

    # Perfect prediction for a "things" class
    pan_seg = _make_pan_seg(10, 10, {(slice(0, 10), slice(0, 10)): 1})
    things_info = [{"id": 1, "category_id": 1}]   # cat (thing)
    ev.process(
        [{"panoptic_seg": pan_seg, "segments_info": things_info}],
        [{"panoptic_seg": pan_seg.clone(), "segments_info": things_info}],
    )
    results = ev.evaluate()
    assert results["pq_things"] == pytest.approx(100.0, abs=1.0)
    assert results["pq_stuff"] == pytest.approx(0.0, abs=0.5)  # no stuff evaluated


def test_reset_clears_state():
    ev = PanopticEvaluator(categories=_CATS)
    pan = _make_pan_seg(4, 4, {(slice(0, 4), slice(0, 4)): 1})
    info = [{"id": 1, "category_id": 1}]
    ev.process(
        [{"panoptic_seg": pan, "segments_info": info}],
        [{"panoptic_seg": pan.clone(), "segments_info": info}],
    )
    ev.reset()
    results = ev.evaluate()
    assert results["pq"] == pytest.approx(0.0)


def test_partial_overlap_reduces_pq():
    """Overlapping but not fully-matching prediction → PQ < 100."""
    ev = PanopticEvaluator(categories=_CATS)
    ev.reset()

    # GT: full 10x10 block
    gt_seg = _make_pan_seg(10, 10, {(slice(0, 10), slice(0, 10)): 1})
    # Pred: only half of it → IoU = 5*10 / (10*10) = 0.5, which is exactly the threshold
    pred_seg = _make_pan_seg(10, 10, {(slice(0, 5), slice(0, 10)): 1})
    info = [{"id": 1, "category_id": 1}]

    ev.process(
        [{"panoptic_seg": pred_seg, "segments_info": info}],
        [{"panoptic_seg": gt_seg, "segments_info": info}],
    )
    results = ev.evaluate()
    # IoU = 0.5 is exactly at the threshold so it is matched; SQ = 0.5
    assert results["sq"] == pytest.approx(50.0, abs=2.0)


def test_multi_batch_accumulation():
    """PQ should correctly accumulate across multiple batches."""
    ev = PanopticEvaluator(categories=_CATS)
    ev.reset()
    for _ in range(3):
        pan = _make_pan_seg(8, 8, {(slice(0, 8), slice(0, 8)): 1})
        info = [{"id": 1, "category_id": 1}]
        ev.process(
            [{"panoptic_seg": pan, "segments_info": info}],
            [{"panoptic_seg": pan.clone(), "segments_info": info}],
        )
    results = ev.evaluate()
    assert results["pq"] == pytest.approx(100.0, abs=1.0)
