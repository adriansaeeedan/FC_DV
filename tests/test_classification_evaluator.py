"""Unit tests for ClassificationEvaluator."""

import torch
import pytest

from fc_vision.evaluation.classification_evaluator import ClassificationEvaluator


def _make_batch(preds: list[int], labels: list[int], num_classes: int = 10):
    """Build prediction/target lists from integer lists."""
    predictions = []
    for p in preds:
        logits = torch.zeros(num_classes)
        logits[p] = 10.0   # high score for predicted class
        predictions.append({"logits": logits})
    targets = [{"labels": torch.tensor(l, dtype=torch.long)} for l in labels]
    return predictions, targets


def test_perfect_top1():
    ev = ClassificationEvaluator(topk=(1,))
    ev.reset()
    preds, targets = _make_batch([0, 1, 2, 3], [0, 1, 2, 3])
    ev.process(preds, targets)
    results = ev.evaluate()
    assert results["top1"] == pytest.approx(100.0)


def test_zero_accuracy():
    ev = ClassificationEvaluator(topk=(1,))
    ev.reset()
    preds, targets = _make_batch([0, 0, 0, 0], [1, 2, 3, 4])
    ev.process(preds, targets)
    results = ev.evaluate()
    assert results["top1"] == pytest.approx(0.0)


def test_partial_accuracy():
    ev = ClassificationEvaluator(topk=(1,))
    ev.reset()
    preds, targets = _make_batch([0, 1, 0, 1], [0, 1, 1, 0])
    ev.process(preds, targets)
    results = ev.evaluate()
    assert results["top1"] == pytest.approx(50.0)


def test_top5():
    ev = ClassificationEvaluator(topk=(1, 5))
    ev.reset()
    # Build logits where ground truth is always in top-5 but not top-1
    predictions = []
    for gt in range(4):
        logits = torch.zeros(10)
        logits[gt] = 5.0       # gt is 2nd highest
        logits[(gt + 1) % 10] = 10.0  # wrong class is highest
        predictions.append({"logits": logits})
    targets = [{"labels": torch.tensor(i, dtype=torch.long)} for i in range(4)]
    ev.process(predictions, targets)
    results = ev.evaluate()
    assert results["top1"] == pytest.approx(0.0)
    assert results["top5"] == pytest.approx(100.0)


def test_reset_clears_state():
    ev = ClassificationEvaluator(topk=(1,))
    preds, targets = _make_batch([0, 1], [0, 1])
    ev.process(preds, targets)
    ev.reset()
    results = ev.evaluate()
    assert results["top1"] == pytest.approx(0.0)   # 0/0 → 0.0


def test_multi_batch_accumulation():
    ev = ClassificationEvaluator(topk=(1,))
    ev.reset()
    # First batch: 2/2 correct
    ev.process(*_make_batch([0, 1], [0, 1]))
    # Second batch: 0/2 correct
    ev.process(*_make_batch([0, 0], [1, 1]))
    results = ev.evaluate()
    assert results["top1"] == pytest.approx(50.0)


def test_process_batch_tensor():
    ev = ClassificationEvaluator(topk=(1, 5))
    ev.reset()
    logits = torch.eye(10)      # each row: correct class has score 1.0
    labels = torch.arange(10)
    ev.process_batch(logits, labels)
    results = ev.evaluate()
    assert results["top1"] == pytest.approx(100.0)
    assert results["top5"] == pytest.approx(100.0)
