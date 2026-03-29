"""Unit tests for fc_vision.engine.checkpointer."""

import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from fc_vision.engine.checkpointer import Checkpointer
from fc_vision.tasks.toy import ToyTask


class _FakeScheduler:
    def __init__(self):
        self._state = {"last_epoch": 0}

    def state_dict(self):
        return dict(self._state)

    def load_state_dict(self, state):
        self._state = dict(state)


class _FakeTrainer:
    def __init__(self, task):
        self.task = task
        self.optimizer = torch.optim.Adam(task.parameters(), lr=1e-3)
        self.scheduler = _FakeScheduler()
        self.epoch = 3
        self.global_step = 150
        self.cfg = {"training": {"output_dir": "output"}}


def test_save_and_load_roundtrip():
    task = ToyTask()
    trainer = _FakeTrainer(task)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Checkpointer(tmpdir)
        path = ckpt.save(trainer, filename="test.pth")
        assert path.exists()

        # Mutate epoch/step to verify they get restored
        trainer.epoch = 0
        trainer.global_step = 0
        ckpt.load(trainer, path)

        assert trainer.epoch == 3
        assert trainer.global_step == 150


def test_load_weights_only():
    task = ToyTask()
    orig_weight = task.model.linear.weight.data.clone()

    # Save a checkpoint with the original task
    trainer = _FakeTrainer(task)
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Checkpointer(tmpdir)
        path = ckpt.save(trainer)

        # Create a fresh task and load weights into it
        new_task = ToyTask()
        nn.init.zeros_(new_task.model.linear.weight)
        ckpt.load_weights_only(new_task, path)

        assert torch.allclose(new_task.model.linear.weight.data, orig_weight)


def test_missing_checkpoint_raises():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Checkpointer(tmpdir)
        task = ToyTask()
        trainer = _FakeTrainer(task)
        with __import__("pytest").raises(FileNotFoundError):
            ckpt.load(trainer, Path(tmpdir) / "nonexistent.pth")
