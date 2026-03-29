"""Integration smoke test: full training loop on the toy task."""

import tempfile

import torch
from torch.utils.data import DataLoader

from fc_vision.config.parser import config_from_dict
from fc_vision.engine.trainer import Trainer
from fc_vision.optim import build_optimizer, build_scheduler
from fc_vision.tasks.toy import ToyDataset, ToyTask


def _make_cfg(output_dir: str) -> dict:
    return config_from_dict({
        "training": {
            "epochs": 2,
            "batch_size": 16,
            "num_workers": 0,
            "log_interval": 5,
            "checkpoint_interval": 1,
            "output_dir": output_dir,
            "device": "cpu",
            "seed": 0,
        },
        "optimizer": {"type": "Adam", "lr": 0.01},
        "scheduler": {"type": "StepLR", "step_size": 5, "gamma": 0.5},
    })


def test_training_loop_runs():
    """Training loop should complete 2 epochs without error."""
    dataset = ToyDataset(size=64)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    task = ToyTask()

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _make_cfg(tmpdir)
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)

        trainer = Trainer(
            task=task,
            train_dataloader=loader,
            optimizer=optimizer,
            cfg=cfg,
            scheduler=scheduler,
        )
        trainer.train()

        assert trainer.epoch == 2
        assert trainer.global_step > 0


def test_training_loss_decreases():
    """Loss should be lower after training than at init."""
    dataset = ToyDataset(size=256)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    task = ToyTask()

    # Measure initial loss
    task.model.eval()
    with torch.no_grad():
        sample, targets = dataset[0]
        loss_before = task.model(sample.unsqueeze(0), [targets])["loss"].item()

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _make_cfg(tmpdir)
        cfg["training"]["epochs"] = 5
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)

        trainer = Trainer(
            task=task,
            train_dataloader=loader,
            optimizer=optimizer,
            cfg=cfg,
            scheduler=scheduler,
        )
        trainer.train()

    task.model.eval()
    with torch.no_grad():
        loss_after = task.model(sample.unsqueeze(0), [targets])["loss"].item()

    assert loss_after < loss_before, (
        f"Expected loss to decrease, got {loss_before:.4f} → {loss_after:.4f}"
    )


def test_checkpoint_saved():
    """Checkpoint files should exist after training."""
    import os

    dataset = ToyDataset(size=32)
    loader = DataLoader(dataset, batch_size=16)
    task = ToyTask()

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _make_cfg(tmpdir)
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)

        trainer = Trainer(
            task=task,
            train_dataloader=loader,
            optimizer=optimizer,
            cfg=cfg,
            scheduler=scheduler,
        )
        trainer.train()

        ckpt_files = [f for f in os.listdir(tmpdir) if f.endswith(".pth")]
        assert len(ckpt_files) > 0, "Expected at least one checkpoint file"
