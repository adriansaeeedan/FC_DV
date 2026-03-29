"""Unit tests for SemanticFPNHead."""

import torch
import pytest

from fc_vision.models.heads.segmentation_head import SemanticFPNHead


def _fpn_features(batch: int, channels: int, base_size: int = 56) -> list[torch.Tensor]:
    """Fake FPN outputs at 1/4, 1/8, 1/16, 1/32 resolution."""
    sizes = [base_size, base_size // 2, base_size // 4, base_size // 8]
    return [torch.randn(batch, channels, s, s) for s in sizes]


def test_output_shape_default():
    """Default: output matches finest FPN level spatial size."""
    head = SemanticFPNHead(in_channels=256, num_classes=10)
    feats = _fpn_features(2, 256)
    out = head(feats)
    assert out.shape == (2, 10, 56, 56)


def test_output_shape_custom_target():
    """Output should be resized to the requested target_size."""
    head = SemanticFPNHead(in_channels=128, num_classes=20)
    feats = _fpn_features(1, 128, base_size=32)
    out = head(feats, target_size=(224, 224))
    assert out.shape == (1, 20, 224, 224)


def test_single_feature_map():
    """Head should handle a single FPN level (no upsampling needed)."""
    head = SemanticFPNHead(in_channels=64, num_classes=5)
    feat = [torch.randn(2, 64, 32, 32)]
    out = head(feat)
    assert out.shape == (2, 5, 32, 32)


def test_gradient_flows():
    head = SemanticFPNHead(in_channels=64, num_classes=3, num_convs=2)
    feats = [torch.randn(1, 64, 16, 16, requires_grad=True),
             torch.randn(1, 64, 8, 8, requires_grad=True)]
    out = head(feats)
    out.sum().backward()
    assert feats[0].grad is not None


def test_batch_independence():
    """Same input, different batch sizes, should give same spatial output shape."""
    head = SemanticFPNHead(in_channels=64, num_classes=4)
    for batch in [1, 2, 4]:
        feats = _fpn_features(batch, 64, base_size=32)
        out = head(feats)
        assert out.shape[0] == batch
        assert out.shape[1] == 4


def test_registered_in_head_registry():
    from fc_vision.models.heads.registry import HEAD_REGISTRY
    assert "SemanticFPNHead" in HEAD_REGISTRY
    h = HEAD_REGISTRY.build({"type": "SemanticFPNHead", "in_channels": 64, "num_classes": 5})
    assert isinstance(h, SemanticFPNHead)
