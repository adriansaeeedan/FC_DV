"""Trainer hook system for fc-vision.

Hooks are called at defined lifecycle points during training. Built-in hooks
cover logging, checkpointing, validation, LR scheduling, and gradient clipping.

Custom hooks should subclass :class:`TrainerHook`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fc_vision.engine.trainer import Trainer

logger = logging.getLogger(__name__)


class TrainerHook:
    """Base class for all trainer hooks.

    Every method receives the Trainer instance so hooks have access to
    the full training state without coupling.
    """

    def before_train(self, trainer: "Trainer") -> None:
        """Called once before the training loop starts."""

    def before_epoch(self, trainer: "Trainer") -> None:
        """Called at the beginning of each epoch."""

    def before_step(self, trainer: "Trainer") -> None:
        """Called before the forward pass of each iteration."""

    def after_backward(self, trainer: "Trainer") -> None:
        """Called after loss.backward() and before optimizer.step().

        Use this for gradient clipping or gradient inspection.
        """

    def after_step(self, trainer: "Trainer", loss_dict: dict[str, Any]) -> None:
        """Called after each optimizer step."""

    def after_epoch(self, trainer: "Trainer") -> None:
        """Called at the end of each epoch."""

    def after_train(self, trainer: "Trainer") -> None:
        """Called once after the training loop finishes."""


# ------------------------------------------------------------------
# Built-in hooks
# ------------------------------------------------------------------


class LoggingHook(TrainerHook):
    """Logs loss values to console (and optionally to TensorBoard/W&B)."""

    def __init__(self, log_interval: int = 50) -> None:
        self.log_interval = log_interval
        self._tb_writer = None

    def before_train(self, trainer: "Trainer") -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
            output_dir = trainer.cfg.get("training", {}).get("output_dir", "output")
            self._tb_writer = SummaryWriter(log_dir=str(output_dir))
        except ImportError:
            pass

    def after_step(self, trainer: "Trainer", loss_dict: dict[str, Any]) -> None:
        if trainer.global_step % self.log_interval != 0:
            return
        total = sum(v.item() for v in loss_dict.values())
        parts = " | ".join(f"{k}: {v.item():.4f}" for k, v in loss_dict.items())
        logger.info(
            "[epoch %d / step %d] total_loss: %.4f | %s",
            trainer.epoch,
            trainer.global_step,
            total,
            parts,
        )
        if self._tb_writer is not None:
            for k, v in loss_dict.items():
                self._tb_writer.add_scalar(f"train/{k}", v.item(), trainer.global_step)
            self._tb_writer.add_scalar("train/total_loss", total, trainer.global_step)

    def after_train(self, trainer: "Trainer") -> None:
        if self._tb_writer is not None:
            self._tb_writer.close()


class CheckpointHook(TrainerHook):
    """Saves checkpoints periodically and tracks the best model."""

    def __init__(self, interval: int = 1, metric: str | None = None) -> None:
        """
        Args:
            interval: Save every *interval* epochs.
            metric: If set, also track the best value of this metric and
                    save a separate ``best_model.pth``.
        """
        self.interval = interval
        self.metric = metric
        self._best_value: float | None = None

    def after_epoch(self, trainer: "Trainer") -> None:
        if trainer.epoch % self.interval != 0:
            return
        from fc_vision.engine.checkpointer import Checkpointer
        ckpt = Checkpointer(trainer.cfg.get("training", {}).get("output_dir", "output"))
        ckpt.save(
            trainer,
            filename=f"checkpoint_epoch_{trainer.epoch:04d}.pth",
        )
        logger.info("Saved checkpoint at epoch %d", trainer.epoch)


class LRSchedulerHook(TrainerHook):
    """Steps the LR scheduler at the end of each epoch."""

    def after_epoch(self, trainer: "Trainer") -> None:
        if trainer.scheduler is not None:
            trainer.scheduler.step()
            lr = trainer.scheduler.get_last_lr()
            logger.info("LR after epoch %d: %s", trainer.epoch, lr)


class GradientClipHook(TrainerHook):
    """Clips gradient norms after backward, before optimizer step."""

    def __init__(self, max_norm: float = 1.0) -> None:
        self.max_norm = max_norm

    def after_backward(self, trainer: "Trainer") -> None:
        import torch
        torch.nn.utils.clip_grad_norm_(
            trainer.task.parameters(), self.max_norm
        )


class ValidationHook(TrainerHook):
    """Runs evaluation on the validation set at the end of each epoch."""

    def __init__(self, val_dataloader: Any, interval: int = 1) -> None:
        self.val_dataloader = val_dataloader
        self.interval = interval

    def after_epoch(self, trainer: "Trainer") -> None:
        if trainer.epoch % self.interval != 0:
            return
        import torch
        evaluator = trainer.task.get_default_evaluator()
        evaluator.reset()
        trainer.task.eval()
        with torch.no_grad():
            for batch in self.val_dataloader:
                preds = trainer.task.eval_step(batch)
                targets = batch[1] if isinstance(batch, (list, tuple)) else batch["targets"]
                evaluator.process(preds, targets)
        results = evaluator.evaluate()
        trainer.task.train()
        logger.info("[epoch %d] validation: %s", trainer.epoch, results)
        trainer.last_val_results = results
