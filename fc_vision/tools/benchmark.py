#!/usr/bin/env python
"""Benchmarking entry point for fc-vision.

Runs evaluation across multiple configs and aggregates results into a table.

Usage::

    python -m fc_vision.tools.benchmark \\
        --configs configs/detection/faster_rcnn_r50_coco.yaml \\
                  configs/detection/retinanet_r50_coco.yaml \\
        --checkpoints output/det_ckpt.pth output/retina_ckpt.pth
"""

from __future__ import annotations

import argparse
import json
import logging

from fc_vision.utils import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="fc-vision benchmark runner")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output-dir", default="benchmark_results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger("fc_vision", output_dir=args.output_dir)
    logger = logging.getLogger("fc_vision")

    if len(args.configs) != len(args.checkpoints):
        raise ValueError("--configs and --checkpoints must have the same length")

    all_results: list[dict] = []
    for config_path, ckpt_path in zip(args.configs, args.checkpoints):
        logger.info("Evaluating: %s", config_path)
        # Lazy import to avoid circular issues at module level
        from fc_vision.config import load_config
        from fc_vision.engine.checkpointer import Checkpointer
        from fc_vision.tasks.registry import TASK_REGISTRY
        import torch
        from torch.utils.data import DataLoader
        from fc_vision.datasets.registry import DATASET_REGISTRY

        cfg = load_config(config_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        task = TASK_REGISTRY.build(dict(cfg["task"]))
        ckpt = Checkpointer(args.output_dir)
        ckpt.load_weights_only(task, ckpt_path)
        task.to(device)
        task.eval()

        dataset_cfg = dict(cfg["dataset"])
        val_dataset_cfg = {**dataset_cfg, **dataset_cfg.pop("val", {})}
        val_dataset_cfg.pop("train", None)
        val_dataset_cfg.pop("transforms", None)
        val_dataset = DATASET_REGISTRY.build(val_dataset_cfg)
        val_loader = DataLoader(val_dataset, batch_size=cfg["training"]["batch_size"], shuffle=False)

        evaluator = task.get_default_evaluator()
        evaluator.reset()
        with torch.no_grad():
            for batch in val_loader:
                images, targets = batch[0].to(device), batch[1]
                preds = task.eval_step((images, targets))
                evaluator.process(preds, targets if isinstance(targets, list) else [targets])

        results = evaluator.evaluate()
        all_results.append({"config": config_path, "checkpoint": ckpt_path, **results})
        logger.info("%s → %s", config_path, results)

    # Print summary table
    if all_results:
        keys = [k for k in all_results[0] if k not in ("config", "checkpoint")]
        header = f"{'Config':<50} " + " ".join(f"{k:>12}" for k in keys)
        logger.info("\n%s\n%s", header, "-" * len(header))
        for row in all_results:
            vals = " ".join(f"{row.get(k, float('nan')):>12.3f}" for k in keys)
            logger.info("%-50s %s", row["config"], vals)

    # Save JSON
    from fc_vision.utils import save_json
    save_json(all_results, f"{args.output_dir}/benchmark_results.json")
    logger.info("Saved benchmark results to %s/benchmark_results.json", args.output_dir)


if __name__ == "__main__":
    main()
