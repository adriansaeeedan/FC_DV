"""Auto-discovery: import all built-in modules to trigger registry registrations.

Call :func:`autodiscover` once at the start of a script (or let the
top-level ``fc_vision`` package do it) so that every built-in backbone,
neck, head, model, task, dataset, loss, and evaluator is registered
and available via the corresponding registry.

Example::

    import fc_vision
    fc_vision.autodiscover()
    from fc_vision.tasks.registry import TASK_REGISTRY
    task = TASK_REGISTRY.build({"type": "ClassificationTask", ...})
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger(__name__)

_BUILTIN_MODULES: list[str] = [
    # --- Backbones ---
    "fc_vision.models.backbones.resnet",
    # --- Necks ---
    "fc_vision.models.necks.fpn",
    # --- Heads ---
    "fc_vision.models.heads.segmentation_head",
    "fc_vision.models.heads.tracking_head",
    # --- Models ---
    "fc_vision.models.classification_model",
    "fc_vision.models.detection_model",
    "fc_vision.models.panoptic_model",
    "fc_vision.models.tracking_model",
    # --- Tasks ---
    "fc_vision.tasks.classification",
    "fc_vision.tasks.detection",
    "fc_vision.tasks.panoptic_segmentation",
    "fc_vision.tasks.tracking",
    # --- Datasets ---
    "fc_vision.datasets.coco_detection",
    "fc_vision.datasets.mot",
    # --- Losses ---
    "fc_vision.losses.cross_entropy",
    "fc_vision.losses.focal_loss",
    "fc_vision.losses.dice_loss",
    # --- Evaluators ---
    "fc_vision.evaluation.classification_evaluator",
    "fc_vision.evaluation.coco_evaluator",
    "fc_vision.evaluation.panoptic_evaluator",
    "fc_vision.evaluation.mot_evaluator",
]

_discovered: bool = False


def autodiscover(extra_modules: list[str] | None = None) -> None:
    """Import all built-in fc-vision modules to populate registries.

    Safe to call multiple times — subsequent calls are no-ops unless
    *extra_modules* are provided.

    Args:
        extra_modules: Additional module paths to import (e.g. user-defined
                       components outside the built-in set).
    """
    global _discovered

    modules = list(_BUILTIN_MODULES)
    if extra_modules:
        modules.extend(extra_modules)
    elif _discovered:
        return

    for mod_path in modules:
        try:
            importlib.import_module(mod_path)
        except ImportError as exc:
            logger.debug("Optional module %s not available: %s", mod_path, exc)

    _discovered = True
    logger.debug("fc-vision autodiscovery complete (%d modules)", len(modules))
