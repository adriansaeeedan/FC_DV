#!/usr/bin/env python
"""Training entry point for fc-vision.

Usage::

    python -m fc_vision.tools.train --config configs/classification/resnet50_imagenet.yaml
    python -m fc_vision.tools.train --config configs/toy.yaml training.epochs=3
"""

from __future__ import annotations

import argparse
import logging

from fc_vision.config import load_config
from fc_vision.engine import Trainer
from fc_vision.optim import build_optimizer, build_scheduler
from fc_vision.tasks.registry import TASK_REGISTRY
from fc_vision.utils import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="fc-vision trainer")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Dot-notation config overrides, e.g. training.epochs=5",
    )
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, overrides=args.overrides)

    output_dir = cfg["training"]["output_dir"]
    setup_logger("fc_vision", output_dir=output_dir)
    logger = logging.getLogger("fc_vision")
    logger.info("Config loaded from %s", args.config)

    # Build task
    task_cfg = dict(cfg["task"])
    task = TASK_REGISTRY.build(task_cfg)

    # Build dataset + dataloader
    from fc_vision.datasets.registry import DATASET_REGISTRY
    from torch.utils.data import DataLoader

    dataset_cfg = dict(cfg["dataset"])
    train_dataset_cfg = {**dataset_cfg, **dataset_cfg.pop("train", {})}
    train_dataset_cfg.pop("val", None)
    train_dataset_cfg.pop("transforms", None)
    train_dataset = DATASET_REGISTRY.build(train_dataset_cfg)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
    )

    # Build optimizer + scheduler
    optimizer = build_optimizer(cfg["optimizer"], task.parameters())
    scheduler = build_scheduler(cfg["scheduler"], optimizer)

    # Build and run trainer
    trainer = Trainer(
        task=task,
        train_dataloader=train_loader,
        optimizer=optimizer,
        cfg=cfg,
        scheduler=scheduler,
    )
    if args.resume:
        trainer.resume(args.resume)

    trainer.train()


if __name__ == "__main__":
    main()
