"""Tests for trainer hook ordering and after_backward event."""

from __future__ import annotations

import tempfile
from typing import Any

import torch
from torch.utils.data import DataLoader

from fc_vision.config.parser import config_from_dict
from fc_vision.engine.hooks import GradientClipHook, TrainerHook
from fc_vision.engine.trainer import Trainer
from fc_vision.optim import build_optimizer, build_scheduler
from fc_vision.tasks.toy import ToyDataset, ToyTask


# ------------------------------------------------------------------
# Hook event order recorder
# ------------------------------------------------------------------

class _EventRecorder(TrainerHook):
    def __init__(self) -> None:
        self.events: list[str] = []

    def before_train(self, trainer: Any) -> None:
        self.events.append("before_train")

    def before_epoch(self, trainer: Any) -> None:
        self.events.append("before_epoch")

    def before_step(self, trainer: Any) -> None:
        self.events.append("before_step")

    def after_backward(self, trainer: Any) -> None:
        self.events.append("after_backward")

    def after_step(self, trainer: Any, loss_dict: Any) -> None:
        self.events.append("after_step")

    def after_epoch(self, trainer: Any) -> None:
        self.events.append("after_epoch")

    def after_train(self, trainer: Any) -> None:
        self.events.append("after_train")


# ------------------------------------------------------------------
# Tests — use ToyTask (flat 4-dim vectors, 2 classes)
# ------------------------------------------------------------------

def _make_loader():
    ds = ToyDataset(size=4, in_features=4, num_classes=2)
    return DataLoader(ds, batch_size=2, shuffle=False)


def _make_cfg(tmpdir: str) -> dict:
    return config_from_dict({
        "training": {
            "epochs": 1, "batch_size": 2, "num_workers": 0,
            "log_interval": 100, "checkpoint_interval": 100,
            "output_dir": tmpdir, "device": "cpu", "seed": 0,
        },
        "optimizer": {"type": "Adam", "lr": 0.001},
        "scheduler": {"type": "StepLR", "step_size": 10, "gamma": 0.1},
    })


def test_hook_event_ordering():
    """Events should fire in the expected sequence."""
    recorder = _EventRecorder()
    loader = _make_loader()
    task = ToyTask(in_features=4, out_features=2)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _make_cfg(tmpdir)
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)
        trainer = Trainer(
            task=task, train_dataloader=loader,
            optimizer=optimizer, cfg=cfg, scheduler=scheduler,
            hooks=[recorder],
        )
        trainer.train()

    events = recorder.events
    assert events[0] == "before_train"
    assert events[-1] == "after_train"

    # Each iteration: before_step → after_backward → after_step
    step_events = [e for e in events if e in ("before_step", "after_backward", "after_step")]
    # Should appear in triplets
    for i in range(0, len(step_events), 3):
        assert step_events[i] == "before_step"
        assert step_events[i + 1] == "after_backward"
        assert step_events[i + 2] == "after_step"


def test_after_backward_fires_once_per_step():
    recorder = _EventRecorder()
    loader = _make_loader()
    task = ToyTask(in_features=4, out_features=2)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _make_cfg(tmpdir)
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)
        trainer = Trainer(
            task=task, train_dataloader=loader,
            optimizer=optimizer, cfg=cfg, scheduler=scheduler,
            hooks=[recorder],
        )
        trainer.train()

    n_steps = recorder.events.count("after_step")
    n_backward = recorder.events.count("after_backward")
    assert n_backward == n_steps, (
        f"after_backward ({n_backward}) should fire once per step ({n_steps})"
    )


def test_gradient_clip_hook_runs_after_backward():
    """GradientClipHook should not raise and should not interfere with training."""
    loader = _make_loader()
    task = ToyTask(in_features=4, out_features=2)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _make_cfg(tmpdir)
        cfg["training"]["grad_clip"] = 0.5
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)
        trainer = Trainer(
            task=task, train_dataloader=loader,
            optimizer=optimizer, cfg=cfg, scheduler=scheduler,
        )
        trainer.train()   # should not raise
