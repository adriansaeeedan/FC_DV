"""Unit tests for FocalLoss."""

import torch
import pytest

from fc_vision.losses.focal_loss import FocalLoss


def test_focal_loss_scalar():
    loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
    logits = torch.tensor([1.0, -1.0, 0.5])
    targets = torch.tensor([1.0, 0.0, 1.0])
    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert loss.item() >= 0.0


def test_focal_loss_zero_gamma_matches_bce():
    """With gamma=0 and alpha=0.5, focal loss = 0.5 * BCE."""
    import torch.nn.functional as F
    torch.manual_seed(0)
    loss_fn = FocalLoss(alpha=0.5, gamma=0.0)
    logits = torch.randn(100)
    targets = torch.randint(0, 2, (100,)).float()
    fl = loss_fn(logits, targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="mean")
    # alpha=0.5 applies a 0.5 weight to every element → FL = 0.5 * BCE
    assert abs(fl.item() - 0.5 * bce.item()) < 1e-4


def test_focal_loss_reduction_none():
    loss_fn = FocalLoss(reduction="none")
    logits = torch.randn(8)
    targets = torch.randint(0, 2, (8,)).float()
    loss = loss_fn(logits, targets)
    assert loss.shape == (8,)


def test_focal_loss_reduction_sum():
    loss_fn_mean = FocalLoss(reduction="mean")
    loss_fn_sum = FocalLoss(reduction="sum")
    loss_fn_none = FocalLoss(reduction="none")
    logits = torch.randn(10)
    targets = torch.randint(0, 2, (10,)).float()
    assert abs(loss_fn_sum(logits, targets).item() -
               loss_fn_none(logits, targets).sum().item()) < 1e-5
    assert abs(loss_fn_mean(logits, targets).item() -
               loss_fn_none(logits, targets).mean().item()) < 1e-5


def test_focal_loss_registered():
    from fc_vision.losses.registry import LOSS_REGISTRY
    assert "FocalLoss" in LOSS_REGISTRY
    fl = LOSS_REGISTRY.build({"type": "FocalLoss", "alpha": 0.25, "gamma": 2.0})
    assert isinstance(fl, FocalLoss)
