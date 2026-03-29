"""Checkpoint save/load utilities for fc-vision."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from fc_vision.engine.trainer import Trainer

logger = logging.getLogger(__name__)


class Checkpointer:
    """Saves and loads training checkpoints.

    A checkpoint contains:
    - model state dict
    - optimizer state dict
    - scheduler state dict (if present)
    - current epoch
    - global step
    - arbitrary extra metadata
    """

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        trainer: "Trainer",
        filename: str = "checkpoint.pth",
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Save a checkpoint to *output_dir/filename*."""
        state: dict[str, Any] = {
            "epoch": trainer.epoch,
            "global_step": trainer.global_step,
            "model": trainer.task.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
        }
        if trainer.scheduler is not None:
            state["scheduler"] = trainer.scheduler.state_dict()
        if extra:
            state.update(extra)

        path = self.output_dir / filename
        torch.save(state, path)
        return path

    def load(
        self,
        trainer: "Trainer",
        path: str | Path,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Load a checkpoint into *trainer* and return the raw state dict."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = torch.load(path, map_location="cpu")
        trainer.task.load_state_dict(state["model"], strict=strict)
        trainer.optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state and trainer.scheduler is not None:
            trainer.scheduler.load_state_dict(state["scheduler"])
        trainer.epoch = state.get("epoch", 0)
        trainer.global_step = state.get("global_step", 0)
        logger.info(
            "Loaded checkpoint from %s (epoch %d, step %d)",
            path, trainer.epoch, trainer.global_step,
        )
        return state

    def load_weights_only(
        self,
        task_or_model: Any,
        path: str | Path,
        strict: bool = True,
    ) -> None:
        """Load only model weights (no optimizer/scheduler state)."""
        path = Path(path)
        state = torch.load(path, map_location="cpu")
        model_state = state.get("model", state)  # support bare state dicts
        task_or_model.load_state_dict(model_state, strict=strict)
        logger.info("Loaded model weights from %s", path)
