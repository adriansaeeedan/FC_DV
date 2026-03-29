"""Unit tests for the FPN neck."""

import torch
import pytest

from fc_vision.models.necks.fpn import FPN


def _feature_maps(channels: list[int], base_size: int = 64) -> list[torch.Tensor]:
    """Create fake backbone feature maps (shrinking spatial size per stage)."""
    maps = []
    size = base_size
    for c in channels:
        maps.append(torch.randn(2, c, size, size))
        size //= 2
    return maps


def test_fpn_output_channels():
    in_channels = [256, 512, 1024, 2048]
    out_channels = 256
    fpn = FPN(in_channels, out_channels)
    inputs = _feature_maps(in_channels)
    outs = fpn(inputs)
    assert len(outs) == len(in_channels)
    for out in outs:
        assert out.shape[1] == out_channels


def test_fpn_spatial_sizes_preserved():
    """Each output level should match the spatial size of the corresponding input."""
    in_channels = [128, 256, 512]
    fpn = FPN(in_channels, out_channels=128)
    sizes = [32, 16, 8]
    inputs = [torch.randn(1, c, s, s) for c, s in zip(in_channels, sizes)]
    outs = fpn(inputs)
    for out, expected_size in zip(outs, sizes):
        assert out.shape[-2:] == (expected_size, expected_size)


def test_fpn_extra_levels():
    in_channels = [256, 512, 1024, 2048]
    fpn = FPN(in_channels, out_channels=256, num_outs=5)
    inputs = _feature_maps(in_channels, base_size=128)
    outs = fpn(inputs)
    assert len(outs) == 5


def test_fpn_wrong_input_count_raises():
    fpn = FPN([256, 512], out_channels=128)
    with pytest.raises(AssertionError):
        fpn([torch.randn(1, 256, 32, 32)])  # only 1 input, expects 2


def test_fpn_batch_size_preserved():
    fpn = FPN([128, 256], out_channels=64)
    inputs = [torch.randn(4, 128, 32, 32), torch.randn(4, 256, 16, 16)]
    outs = fpn(inputs)
    for out in outs:
        assert out.shape[0] == 4


def test_fpn_gradient_flows():
    fpn = FPN([64, 128], out_channels=64)
    inputs = [torch.randn(2, 64, 16, 16, requires_grad=True),
              torch.randn(2, 128, 8, 8, requires_grad=True)]
    outs = fpn(inputs)
    loss = sum(o.sum() for o in outs)
    loss.backward()
    assert inputs[0].grad is not None
    assert inputs[1].grad is not None
