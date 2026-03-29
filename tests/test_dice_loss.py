"""Unit tests for DiceLoss."""

import torch
import pytest

from fc_vision.losses.dice_loss import DiceLoss


def test_binary_perfect_prediction():
    """Dice loss should be ~0 for a perfect binary prediction."""
    loss_fn = DiceLoss(smooth=1e-6)
    logits = torch.tensor([10.0, 10.0, -10.0, -10.0])   # sigmoid ≈ 1,1,0,0
    targets = torch.tensor([1.0, 1.0, 0.0, 0.0])
    loss = loss_fn(logits, targets)
    assert loss.item() < 0.01


def test_binary_worst_prediction():
    """Dice loss should be ~1 for the worst possible prediction."""
    loss_fn = DiceLoss(smooth=1e-6)
    logits = torch.tensor([10.0, 10.0, -10.0, -10.0])
    targets = torch.tensor([0.0, 0.0, 1.0, 1.0])   # inverse of predictions
    loss = loss_fn(logits, targets)
    assert loss.item() > 0.9


def test_binary_range():
    torch.manual_seed(0)
    loss_fn = DiceLoss()
    logits = torch.randn(100)
    targets = torch.randint(0, 2, (100,)).float()
    loss = loss_fn(logits, targets)
    assert 0.0 <= loss.item() <= 1.0


def test_multiclass_perfect_prediction():
    """Multiclass Dice loss ≈ 0 for a perfect one-hot prediction."""
    loss_fn = DiceLoss(multiclass=True, smooth=1e-6)
    # 4 pixels, 3 classes, perfect prediction
    logits = torch.zeros(1, 3, 2, 2)
    targets = torch.zeros(1, 2, 2, dtype=torch.long)
    logits[0, 0, :, :] = 10.0   # class 0 predicted everywhere
    loss = loss_fn(logits, targets)
    assert loss.item() < 0.1


def test_multiclass_shape():
    loss_fn = DiceLoss(multiclass=True)
    logits = torch.randn(2, 5, 16, 16)
    targets = torch.randint(0, 5, (2, 16, 16))
    loss = loss_fn(logits, targets)
    assert loss.ndim == 0


def test_multiclass_reduction_none():
    loss_fn = DiceLoss(multiclass=True, reduction="none")
    logits = torch.randn(2, 4, 8, 8)
    targets = torch.randint(0, 4, (2, 8, 8))
    loss = loss_fn(logits, targets)
    assert loss.shape == (4,)   # one value per class


def test_registered():
    from fc_vision.losses.registry import LOSS_REGISTRY
    assert "DiceLoss" in LOSS_REGISTRY
    dl = LOSS_REGISTRY.build({"type": "DiceLoss", "smooth": 1.0})
    assert isinstance(dl, DiceLoss)
