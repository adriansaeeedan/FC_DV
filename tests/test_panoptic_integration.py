"""Integration tests for panoptic/semantic segmentation models."""

from __future__ import annotations

import tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from fc_vision.config.parser import config_from_dict
from fc_vision.datasets.collate import detection_collate
from fc_vision.engine.trainer import Trainer
from fc_vision.models.panoptic_model import SemanticFPN
from fc_vision.optim import build_optimizer, build_scheduler
from fc_vision.tasks.panoptic_segmentation import SemanticSegmentationTask


# ------------------------------------------------------------------
# Synthetic dataset — no files required
# ------------------------------------------------------------------

class _SyntheticPanopticDataset(Dataset):
    """Fixed synthetic dataset for panoptic segmentation smoke testing."""

    def __init__(self, size: int = 4, img_size: int = 128, num_classes: int = 5) -> None:
        torch.manual_seed(42)
        self.images = torch.rand(size, 3, img_size, img_size)
        self.sem_segs = torch.randint(0, num_classes, (size, img_size, img_size))
        self.num_classes = num_classes
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        target = {
            "semantic_seg": self.sem_segs[idx],
            "image_id": idx,
        }
        return self.images[idx], target


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

def test_semantic_fpn_forward_training():
    """SemanticFPN in training mode should return a loss dict."""
    model = SemanticFPN(num_classes=5, pretrained_backbone=False, num_convs=2)
    model.train()
    images = torch.rand(2, 3, 128, 128)
    targets = [{"semantic_seg": torch.randint(0, 5, (128, 128))} for _ in range(2)]
    loss_dict = model(images, targets)
    assert "loss_semantic" in loss_dict
    assert loss_dict["loss_semantic"].ndim == 0
    assert not torch.isnan(loss_dict["loss_semantic"])


def test_semantic_fpn_forward_inference():
    """SemanticFPN in eval mode should return logit tensor (N, C, H, W)."""
    model = SemanticFPN(num_classes=5, pretrained_backbone=False, num_convs=2)
    model.eval()
    images = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (2, 5, 128, 128)


def test_semantic_fpn_output_no_nan():
    model = SemanticFPN(num_classes=10, pretrained_backbone=False, num_convs=2)
    model.eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 64, 64))
    assert not torch.isnan(out).any()


def test_semantic_task_train_step():
    task = SemanticSegmentationTask(
        model={"type": "SemanticFPN", "num_classes": 5,
               "pretrained_backbone": False, "num_convs": 2},
        num_classes=5,
    )
    images = torch.rand(2, 3, 64, 64)
    targets = [{"semantic_seg": torch.randint(0, 5, (64, 64))} for _ in range(2)]
    loss_dict = task.train_step((images, targets))
    assert "loss_semantic" in loss_dict
    assert loss_dict["loss_semantic"].requires_grad


def test_semantic_task_eval_step():
    task = SemanticSegmentationTask(
        model={"type": "SemanticFPN", "num_classes": 5,
               "pretrained_backbone": False, "num_convs": 2},
        num_classes=5,
    )
    task.eval()
    images = torch.rand(2, 3, 64, 64)
    targets = [{"semantic_seg": torch.randint(0, 5, (64, 64))} for _ in range(2)]
    preds = task.eval_step((images, targets))
    assert len(preds) == 2
    assert preds[0]["semantic_seg"].shape == (64, 64)
    assert preds[0]["semantic_seg"].dtype == torch.long


def test_semantic_training_loss_decreases():
    """Loss should decrease over a short overfitting run on a tiny dataset."""
    dataset = _SyntheticPanopticDataset(size=4, img_size=64, num_classes=5)
    loader = DataLoader(dataset, batch_size=2, shuffle=False,
                        num_workers=0, collate_fn=detection_collate)

    task = SemanticSegmentationTask(
        model={"type": "SemanticFPN", "num_classes": 5,
               "pretrained_backbone": False, "num_convs": 2},
        num_classes=5,
    )

    # Initial loss
    task.train()
    batch = next(iter(loader))
    initial_loss = task.train_step(batch)["loss_semantic"].item()

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = config_from_dict({
            "training": {
                "epochs": 15,
                "batch_size": 2,
                "num_workers": 0,
                "log_interval": 100,
                "checkpoint_interval": 100,
                "output_dir": tmpdir,
                "device": "cpu",
                "seed": 0,
                "grad_clip": 1.0,
            },
            "optimizer": {"type": "Adam", "lr": 0.0005},
            "scheduler": {"type": "StepLR", "step_size": 100, "gamma": 0.1},
        })
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)
        trainer = Trainer(task=task, train_dataloader=loader,
                          optimizer=optimizer, cfg=cfg, scheduler=scheduler)
        trainer.train()

    task.train()
    final_loss = task.train_step(batch)["loss_semantic"].item()
    assert final_loss < initial_loss, (
        f"Expected loss to decrease: {initial_loss:.4f} → {final_loss:.4f}"
    )
