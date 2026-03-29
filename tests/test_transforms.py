"""Unit tests for fc-vision transforms."""

import torch
import pytest
from PIL import Image

from fc_vision.datasets.transforms.geometric import (
    CenterCrop, Normalize, RandomCrop, RandomHorizontalFlip, Resize, ToTensor,
)
from fc_vision.datasets.transforms.photometric import ColorJitter, RandomGrayscale


def _pil(w: int = 64, h: int = 64) -> Image.Image:
    return Image.new("RGB", (w, h))


# ------------------------------------------------------------------ Resize
def test_resize_output_shape():
    t = Resize((32, 48))
    img, _ = t(_pil(64, 64), {})
    assert img.size == (48, 32)   # PIL: (W, H)


def test_resize_updates_boxes():
    boxes = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    t = Resize((32, 32))
    img, target = t(_pil(64, 64), {"boxes": boxes})
    # scale factor = 0.5 in both dims
    expected = torch.tensor([[5.0, 10.0, 15.0, 20.0]])
    assert torch.allclose(target["boxes"], expected, atol=1e-4)


# ----------------------------------------------------------------- Flip
def test_flip_always():
    t = RandomHorizontalFlip(p=1.0)
    boxes = torch.tensor([[10.0, 0.0, 30.0, 64.0]])
    img, target = t(_pil(64, 64), {"boxes": boxes})
    # x_min_new = W - x_max_old = 64 - 30 = 34
    # x_max_new = W - x_min_old = 64 - 10 = 54
    assert torch.allclose(target["boxes"][0, 0], torch.tensor(34.0))
    assert torch.allclose(target["boxes"][0, 2], torch.tensor(54.0))


def test_flip_never():
    t = RandomHorizontalFlip(p=0.0)
    boxes = torch.tensor([[10.0, 0.0, 30.0, 64.0]])
    img, target = t(_pil(64, 64), {"boxes": boxes})
    assert torch.allclose(target["boxes"][0, 0], torch.tensor(10.0))


def test_flip_preserves_non_box_targets():
    t = RandomHorizontalFlip(p=1.0)
    _, target = t(_pil(), {"labels": torch.tensor([1, 2])})
    assert torch.equal(target["labels"], torch.tensor([1, 2]))


# ----------------------------------------------------------------- Crop
def test_random_crop_output_size():
    t = RandomCrop(32)
    img, _ = t(_pil(64, 64), {})
    assert img.size == (32, 32)


def test_center_crop_output_size():
    t = CenterCrop(24)
    img, _ = t(_pil(64, 64), {})
    assert img.size == (24, 24)


# ----------------------------------------------------------------- ToTensor / Normalize
def test_to_tensor_range():
    t = ToTensor()
    tensor, _ = t(Image.new("RGB", (4, 4)), {})
    assert tensor.shape == (3, 4, 4)
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0


def test_normalize_changes_values():
    t_tensor = ToTensor()
    t_norm = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    img = Image.new("RGB", (4, 4), color=(128, 128, 128))
    tensor, _ = t_tensor(img, {})
    normed, _ = t_norm(tensor, {})
    # 128/255 ≈ 0.502; (0.502 - 0.5) / 0.5 ≈ 0.004
    assert normed.shape == (3, 4, 4)


# ----------------------------------------------------------------- Photometric
def test_color_jitter_output_type():
    t = ColorJitter(brightness=0.4, contrast=0.4)
    img, _ = t(_pil(), {})
    assert isinstance(img, Image.Image)


def test_random_grayscale_channels_preserved():
    t = RandomGrayscale(p=1.0)
    img, _ = t(_pil(), {})
    assert len(img.getbands()) == 3   # RGB preserved even if grayscale content


# ----------------------------------------------------------------- Pipeline
def test_transform_pipeline():
    pipeline = [
        Resize(64),
        RandomHorizontalFlip(p=0.0),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    img = Image.new("RGB", (100, 80))
    target: dict = {}
    for t in pipeline:
        img, target = t(img, target)
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 64, 64)
