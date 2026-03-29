"""Registry-based optimizer and scheduler builder for fc-vision."""

from __future__ import annotations

from typing import Any

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from fc_vision.registry import Registry

OPTIMIZER_REGISTRY = Registry("optimizer")
SCHEDULER_REGISTRY = Registry("scheduler")

# Register standard PyTorch optimizers
for _name in ["SGD", "Adam", "AdamW", "RMSprop", "Adadelta", "Adagrad"]:
    _cls = getattr(optim, _name, None)
    if _cls is not None:
        OPTIMIZER_REGISTRY.register(_cls, name=_name)

# Register standard PyTorch schedulers
for _name in [
    "StepLR", "MultiStepLR", "CosineAnnealingLR",
    "ExponentialLR", "ReduceLROnPlateau", "OneCycleLR",
    "CosineAnnealingWarmRestarts",
]:
    _cls = getattr(lr_scheduler, _name, None)
    if _cls is not None:
        SCHEDULER_REGISTRY.register(_cls, name=_name)


def build_optimizer(
    cfg: dict[str, Any],
    parameters: Any,
) -> torch.optim.Optimizer:
    """Build an optimizer from a config dict.

    Args:
        cfg: Dict with a ``"type"`` key and optimizer kwargs.
             e.g. ``{"type": "SGD", "lr": 0.01, "momentum": 0.9}``
        parameters: Model parameters (output of ``model.parameters()``).

    Returns:
        Configured optimizer instance.
    """
    cfg = dict(cfg)
    type_name = cfg.pop("type")
    klass = OPTIMIZER_REGISTRY.get(type_name)
    return klass(parameters, **cfg)


def build_scheduler(
    cfg: dict[str, Any],
    optimizer: torch.optim.Optimizer,
) -> Any:
    """Build an LR scheduler from a config dict.

    Args:
        cfg: Dict with a ``"type"`` key and scheduler kwargs.
             e.g. ``{"type": "StepLR", "step_size": 10, "gamma": 0.1}``
        optimizer: The optimizer to wrap.

    Returns:
        Configured scheduler instance.
    """
    cfg = dict(cfg)
    type_name = cfg.pop("type")
    klass = SCHEDULER_REGISTRY.get(type_name)
    return klass(optimizer, **cfg)
