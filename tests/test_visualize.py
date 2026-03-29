"""Unit tests for visualization utilities (numpy-only, no OpenCV required)."""

from __future__ import annotations

import numpy as np
import pytest
import torch


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _rand_image_np(h=64, w=64, c=3) -> np.ndarray:
    return (np.random.rand(h, w, c) * 255).astype(np.uint8)


def _rand_image_chw(h=64, w=64) -> torch.Tensor:
    return torch.rand(3, h, w)


# ------------------------------------------------------------------
# _to_numpy_uint8 internals
# ------------------------------------------------------------------

def test_chw_tensor_converted():
    from fc_vision.utils.visualize import _to_numpy_uint8
    t = torch.rand(3, 32, 32)
    out = _to_numpy_uint8(t)
    assert out.shape == (32, 32, 3)
    assert out.dtype == np.uint8


def test_float_0_1_scaled():
    from fc_vision.utils.visualize import _to_numpy_uint8
    arr = np.ones((10, 10, 3), dtype=np.float32) * 0.5
    out = _to_numpy_uint8(arr)
    assert out.dtype == np.uint8
    assert out.max() == 127 or out.max() == 128  # floor(0.5 * 255)


def test_uint8_passthrough():
    from fc_vision.utils.visualize import _to_numpy_uint8
    arr = np.zeros((8, 8, 3), dtype=np.uint8)
    out = _to_numpy_uint8(arr)
    assert out.dtype == np.uint8


# ------------------------------------------------------------------
# draw_segmentation_mask (no OpenCV needed)
# ------------------------------------------------------------------

def test_segmentation_mask_shape():
    from fc_vision.utils.visualize import draw_segmentation_mask
    img = _rand_image_np(32, 32)
    mask = np.zeros((32, 32), dtype=np.int64)
    mask[16:, :] = 1
    out = draw_segmentation_mask(img, mask, alpha=0.5)
    assert out.shape == (32, 32, 3)
    assert out.dtype == np.uint8


def test_segmentation_mask_tensor_input():
    from fc_vision.utils.visualize import draw_segmentation_mask
    img = _rand_image_chw(32, 32)
    mask = torch.zeros(32, 32, dtype=torch.long)
    out = draw_segmentation_mask(img, mask, alpha=0.3)
    assert out.shape == (32, 32, 3)


def test_segmentation_mask_ignore_index_unchanged():
    from fc_vision.utils.visualize import draw_segmentation_mask
    img = np.full((8, 8, 3), 128, dtype=np.uint8)
    mask = np.full((8, 8), 255, dtype=np.int64)   # all ignore
    out = draw_segmentation_mask(img, mask, ignore_index=255)
    np.testing.assert_array_equal(out, img)


def test_segmentation_custom_colors():
    from fc_vision.utils.visualize import draw_segmentation_mask
    img = _rand_image_np(16, 16)
    mask = np.zeros((16, 16), dtype=np.int64)
    out = draw_segmentation_mask(img, mask, class_colors={0: (255, 0, 0)}, alpha=1.0)
    # With alpha=1.0, all pixels should be the custom color (R=255, G=0, B=0)
    assert out[0, 0, 0] == 255
    assert out[0, 0, 1] == 0


# ------------------------------------------------------------------
# draw_boxes / draw_tracks — only run if cv2 available
# ------------------------------------------------------------------

cv2 = pytest.importorskip("cv2", reason="opencv-python not installed")


def test_draw_boxes_basic():
    from fc_vision.utils.visualize import draw_boxes
    img = _rand_image_np(128, 128)
    boxes = np.array([[10, 10, 60, 60], [70, 70, 120, 120]])
    out = draw_boxes(img, boxes)
    assert out.shape == (128, 128, 3)
    assert out.dtype == np.uint8


def test_draw_boxes_with_labels_scores():
    from fc_vision.utils.visualize import draw_boxes
    img = _rand_image_np(64, 64)
    boxes = torch.tensor([[5.0, 5.0, 30.0, 30.0]])
    out = draw_boxes(img, boxes, labels=[2], scores=[0.95], class_names={2: "car"})
    assert out.shape == (64, 64, 3)


def test_draw_boxes_empty():
    from fc_vision.utils.visualize import draw_boxes
    img = _rand_image_np(32, 32)
    out = draw_boxes(img, np.empty((0, 4)))
    assert out.shape == (32, 32, 3)


def test_draw_tracks_basic():
    from fc_vision.utils.visualize import draw_tracks
    img = _rand_image_np(128, 128)
    tracks = np.array([[10, 10, 60, 60, 1], [70, 70, 120, 120, 2]], dtype=np.float64)
    out = draw_tracks(img, tracks)
    assert out.shape == (128, 128, 3)


def test_draw_tracks_tensor_input():
    from fc_vision.utils.visualize import draw_tracks
    img = _rand_image_chw(64, 64)
    tracks = torch.tensor([[0.0, 0.0, 30.0, 30.0, 5.0]])
    out = draw_tracks(img, tracks)
    assert out.shape == (64, 64, 3)


def test_make_segmentation_legend():
    from fc_vision.utils.visualize import make_segmentation_legend
    legend = make_segmentation_legend({0: "background", 1: "person", 2: "car"})
    assert legend.ndim == 3
    assert legend.shape[2] == 3
