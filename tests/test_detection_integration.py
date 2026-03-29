"""Integration test: overfit FasterRCNN on synthetic detection data."""

from __future__ import annotations

import tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from fc_vision.config.parser import config_from_dict
from fc_vision.datasets.collate import detection_collate
from fc_vision.engine.trainer import Trainer
from fc_vision.optim import build_optimizer, build_scheduler
from fc_vision.tasks.detection import DetectionTask


# ------------------------------------------------------------------
# Synthetic dataset — no files required
# ------------------------------------------------------------------

class _SyntheticDetectionDataset(Dataset):
    """Small fixed dataset of random images with one box per image."""

    def __init__(self, size: int = 8, img_size: int = 224) -> None:
        torch.manual_seed(0)
        self.images = torch.rand(size, 3, img_size, img_size)
        # One box per image: random xyxy in [0, img_size]
        x1 = torch.rand(size) * (img_size // 2)
        y1 = torch.rand(size) * (img_size // 2)
        x2 = x1 + 50
        y2 = y1 + 50
        self.boxes = torch.stack([x1, y1, x2, y2], dim=1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        target = {
            "boxes": self.boxes[idx].unsqueeze(0),               # (1, 4)
            "labels": torch.ones(1, dtype=torch.int64),          # class 1
            "image_id": idx,
        }
        return self.images[idx], target


def _build_task() -> DetectionTask:
    return DetectionTask(model={
        "type": "FasterRCNN",
        "num_classes": 2,        # background + 1 foreground
        "backbone": "resnet50_fpn",
        "pretrained": False,
        "pretrained_backbone": False,
        "min_size": 224,
        "max_size": 224,
    })


def test_detection_forward_training():
    """model.forward in training mode should return a loss dict."""
    task = _build_task()
    task.train()
    images = torch.rand(2, 3, 224, 224)
    targets = [
        {"boxes": torch.tensor([[10., 10., 100., 100.]]), "labels": torch.tensor([1])},
        {"boxes": torch.tensor([[20., 20., 150., 150.]]), "labels": torch.tensor([1])},
    ]
    loss_dict = task.train_step((images, targets))
    assert len(loss_dict) > 0
    for v in loss_dict.values():
        assert v.ndim == 0     # all losses are scalars
        assert not torch.isnan(v)


def test_detection_forward_inference():
    """model.forward in eval mode should return per-image prediction dicts."""
    task = _build_task()
    task.eval()
    images = torch.rand(2, 3, 224, 224)
    targets = [{"image_id": 0}, {"image_id": 1}]
    preds = task.eval_step((images, targets))
    assert len(preds) == 2
    for pred in preds:
        assert "boxes" in pred and "labels" in pred and "scores" in pred


def test_detection_training_loss_decreases():
    """Total detection loss should decrease over a few epochs of overfitting."""
    dataset = _SyntheticDetectionDataset(size=4)
    loader = DataLoader(dataset, batch_size=2, shuffle=False,
                        num_workers=0, collate_fn=detection_collate)
    task = _build_task()

    # Measure initial loss
    task.train()
    batch = next(iter(loader))
    initial_losses = task.train_step(batch)
    initial_total = sum(v.item() for v in initial_losses.values())

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = config_from_dict({
            "training": {
                "epochs": 5,
                "batch_size": 2,
                "num_workers": 0,
                "log_interval": 100,
                "checkpoint_interval": 100,
                "output_dir": tmpdir,
                "device": "cpu",
                "seed": 0,
            },
            "optimizer": {"type": "SGD", "lr": 0.005, "momentum": 0.9, "weight_decay": 1e-4},
            "scheduler": {"type": "StepLR", "step_size": 100, "gamma": 0.1},
        })
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)
        trainer = Trainer(task=task, train_dataloader=loader,
                          optimizer=optimizer, cfg=cfg, scheduler=scheduler)
        trainer.train()

    task.train()
    final_losses = task.train_step(batch)
    final_total = sum(v.item() for v in final_losses.values())

    assert final_total < initial_total, (
        f"Expected loss to decrease: {initial_total:.4f} → {final_total:.4f}"
    )


def test_collate_fn():
    """detection_collate should stack images but keep targets as a list."""
    dataset = _SyntheticDetectionDataset(size=4)
    loader = DataLoader(dataset, batch_size=4, collate_fn=detection_collate, num_workers=0)
    images, targets = next(iter(loader))
    assert images.shape == (4, 3, 224, 224)
    assert isinstance(targets, list)
    assert len(targets) == 4
    assert "boxes" in targets[0]
