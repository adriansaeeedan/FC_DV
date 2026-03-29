"""Distributed training utilities (DDP) for fc-vision."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from fc_vision.engine.trainer import Trainer
from fc_vision.tasks.base import BaseTask

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Process group helpers
# ------------------------------------------------------------------

def init_distributed(backend: str = "nccl") -> tuple[int, int]:
    """Initialise the default process group from environment variables.

    Reads ``RANK``, ``LOCAL_RANK``, ``WORLD_SIZE``, and
    ``MASTER_ADDR`` / ``MASTER_PORT`` (set by ``torchrun`` / ``torch.distributed.launch``).

    Returns:
        (rank, world_size) — both 0 and 1 when not in a distributed job.
    """
    if not dist.is_available():
        return 0, 1

    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size <= 1:
        return 0, 1

    dist.init_process_group(backend=backend)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    logger.info("Distributed init: rank=%d world_size=%d", rank, world_size)
    return rank, world_size


def cleanup_distributed() -> None:
    """Destroy the default process group if initialised."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Return True on rank 0 (or when not running distributed)."""
    if not (dist.is_available() and dist.is_initialized()):
        return True
    return dist.get_rank() == 0


def make_distributed_dataloader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int = 4,
    shuffle: bool = True,
    **kwargs: Any,
) -> DataLoader:
    """Wrap a dataset with :class:`DistributedSampler` and return a DataLoader.

    When not running distributed, falls back to a regular DataLoader.
    """
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            **kwargs,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        **kwargs,
    )


# ------------------------------------------------------------------
# DDP Trainer
# ------------------------------------------------------------------

class DDPTrainer(Trainer):
    """Trainer variant that wraps the task model in DDP.

    Usage (via ``torchrun``)::

        torchrun --nproc_per_node=4 train_ddp.py --config configs/...

    In your training script::

        rank, world_size = init_distributed()
        trainer = DDPTrainer(task=task, train_dataloader=loader, ...)
        trainer.train()
        cleanup_distributed()

    Checkpointing and logging are performed on rank 0 only.
    """

    def __init__(
        self,
        task: BaseTask,
        train_dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        cfg: dict[str, Any],
        scheduler: Any | None = None,
        hooks: list | None = None,
    ) -> None:
        super().__init__(
            task=task,
            train_dataloader=train_dataloader,
            optimizer=optimizer,
            cfg=cfg,
            scheduler=scheduler,
            hooks=hooks,
        )
        self._rank, self._world_size = (
            (dist.get_rank(), dist.get_world_size())
            if dist.is_available() and dist.is_initialized()
            else (0, 1)
        )
        self._ddp_model: DDP | None = None

    # ------------------------------------------------------------------

    def train(self) -> None:
        """Wrap task model in DDP, then delegate to the base trainer."""
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.task.to(torch.device(f"cuda:{local_rank}"))

        if self._world_size > 1:
            self._ddp_model = DDP(
                self.task.model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )
            # Replace the task's model reference so train_step uses DDP
            self.task.model = self._ddp_model
            logger.info(
                "Rank %d/%d: model wrapped in DDP on cuda:%d",
                self._rank, self._world_size, local_rank,
            )

        super().train()

    # ------------------------------------------------------------------
    # Suppress checkpointing / logging on non-main ranks
    # ------------------------------------------------------------------

    def _call_hooks(self, event: str, *args: Any) -> None:
        """Skip CheckpointHook and LoggingHook on non-main ranks."""
        from fc_vision.engine.hooks import CheckpointHook, LoggingHook
        for hook in self._hooks:
            if not is_main_process() and isinstance(hook, (CheckpointHook, LoggingHook)):
                continue
            getattr(hook, event)(self, *args)
