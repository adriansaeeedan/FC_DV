"""Main training loop for fc-vision."""

from __future__ import annotations

import logging
import random
from typing import Any

import torch
from torch.utils.data import DataLoader

from fc_vision.engine.hooks import (
    CheckpointHook,
    GradientClipHook,
    LRSchedulerHook,
    LoggingHook,
    TrainerHook,
)
from fc_vision.tasks.base import BaseTask

logger = logging.getLogger(__name__)


class Trainer:
    """Configurable training loop.

    Args:
        task: The task object (owns model + loss + evaluator).
        train_dataloader: DataLoader for the training set.
        optimizer: Torch optimizer.
        cfg: Full experiment config dict.
        scheduler: Optional LR scheduler.
        hooks: Additional hooks appended after the default ones.
    """

    def __init__(
        self,
        task: BaseTask,
        train_dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        cfg: dict[str, Any],
        scheduler: Any | None = None,
        hooks: list[TrainerHook] | None = None,
    ) -> None:
        self.task = task
        self.train_dataloader = train_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.cfg = cfg

        train_cfg = cfg.get("training", {})
        self.epochs: int = train_cfg.get("epochs", 12)
        self.log_interval: int = train_cfg.get("log_interval", 50)
        self.checkpoint_interval: int = train_cfg.get("checkpoint_interval", 1)
        self.grad_clip: float | None = train_cfg.get("grad_clip", None)
        self.mixed_precision: bool = train_cfg.get("mixed_precision", False)
        self.output_dir: str = train_cfg.get("output_dir", "output")
        self.device = torch.device(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

        # Mutable state updated during training
        self.epoch: int = 0
        self.global_step: int = 0
        self.last_val_results: dict[str, float] = {}

        # AMP scaler
        self._scaler = torch.amp.GradScaler("cuda") if self.mixed_precision else None

        # Build default hook list
        self._hooks: list[TrainerHook] = [
            LoggingHook(log_interval=self.log_interval),
            CheckpointHook(interval=self.checkpoint_interval),
            LRSchedulerHook(),
        ]
        if self.grad_clip is not None:
            self._hooks.append(GradientClipHook(max_norm=self.grad_clip))
        if hooks:
            self._hooks.extend(hooks)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop."""
        self._seed()
        self.task.to(self.device)
        self.task.train()

        self._call_hooks("before_train")
        logger.info(
            "Starting training: %d epochs, device=%s, mixed_precision=%s",
            self.epochs, self.device, self.mixed_precision,
        )

        for epoch in range(self.epoch + 1, self.epochs + 1):
            self.epoch = epoch
            self._call_hooks("before_epoch")
            self._run_epoch()
            self._call_hooks("after_epoch")

        self._call_hooks("after_train")
        logger.info("Training complete.")

    def resume(self, checkpoint_path: str) -> None:
        """Resume from a checkpoint before calling :meth:`train`."""
        from fc_vision.engine.checkpointer import Checkpointer
        ckpt = Checkpointer(self.output_dir)
        ckpt.load(self, checkpoint_path)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_epoch(self) -> None:
        for batch in self.train_dataloader:
            batch = self._batch_to_device(batch)
            self._call_hooks("before_step")
            self.optimizer.zero_grad()

            if self.mixed_precision and self._scaler is not None:
                with torch.amp.autocast("cuda"):
                    loss_dict = self.task.train_step(batch)
                total_loss = sum(loss_dict.values())
                self._scaler.scale(total_loss).backward()
                self._scaler.unscale_(self.optimizer)   # unscale before grad clip
                self._call_hooks("after_backward")
                self._scaler.step(self.optimizer)
                self._scaler.update()
            else:
                loss_dict = self.task.train_step(batch)
                total_loss = sum(loss_dict.values())
                total_loss.backward()
                self._call_hooks("after_backward")
                self.optimizer.step()

            self.global_step += 1
            self._call_hooks("after_step", loss_dict)

    def _batch_to_device(self, batch: Any) -> Any:
        if isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        if isinstance(batch, (list, tuple)):
            moved = [self._batch_to_device(b) for b in batch]
            return type(batch)(moved)
        if isinstance(batch, dict):
            return {k: self._batch_to_device(v) for k, v in batch.items()}
        return batch

    def _call_hooks(self, event: str, *args: Any) -> None:
        for hook in self._hooks:
            getattr(hook, event)(self, *args)

    def _seed(self) -> None:
        seed = self.cfg.get("training", {}).get("seed", 42)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
