#!/usr/bin/env python
"""Evaluation entry point for fc-vision.

Usage::

    python -m fc_vision.tools.test --config configs/classification/resnet50_imagenet.yaml \\
                                   --checkpoint output/checkpoint_epoch_0012.pth
"""

from __future__ import annotations

import argparse
import logging

import torch

from fc_vision.config import load_config
from fc_vision.engine.checkpointer import Checkpointer
from fc_vision.tasks.registry import TASK_REGISTRY
from fc_vision.utils import save_json, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="fc-vision evaluator")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, overrides=args.overrides)
    output_dir = args.output_dir or cfg["training"]["output_dir"]
    setup_logger("fc_vision", output_dir=output_dir)
    logger = logging.getLogger("fc_vision")

    device = torch.device(
        cfg["training"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )

    # Build task and load weights
    task_cfg = dict(cfg["task"])
    task = TASK_REGISTRY.build(task_cfg)
    ckpt = Checkpointer(output_dir)
    ckpt.load_weights_only(task, args.checkpoint)
    task.to(device)
    task.eval()

    # Build val dataset + dataloader
    from fc_vision.datasets.registry import DATASET_REGISTRY
    from torch.utils.data import DataLoader

    dataset_cfg = dict(cfg["dataset"])
    val_dataset_cfg = {**dataset_cfg, **dataset_cfg.pop("val", {})}
    val_dataset_cfg.pop("train", None)
    val_dataset_cfg.pop("transforms", None)
    val_dataset = DATASET_REGISTRY.build(val_dataset_cfg)
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
    )

    # Evaluate
    evaluator = task.get_default_evaluator()
    evaluator.reset()
    with torch.no_grad():
        for batch in val_loader:
            if isinstance(batch, (list, tuple)):
                images, targets = batch[0], batch[1]
                images = images.to(device)
            else:
                images = batch["images"].to(device)
                targets = batch["targets"]
            preds = task.eval_step((images, targets))
            evaluator.process(preds, targets if isinstance(targets, list) else [targets])

    results = evaluator.evaluate()
    logger.info("Results: %s", results)

    results_path = f"{output_dir}/results.json"
    save_json(results, results_path)
    logger.info("Saved results to %s", results_path)


if __name__ == "__main__":
    main()
