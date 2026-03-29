"""Tests for auto-discovery and top-level registry completeness."""

from __future__ import annotations

import pytest


def test_autodiscover_runs_without_error():
    from fc_vision.auto_discover import autodiscover
    autodiscover()


def test_autodiscover_idempotent():
    from fc_vision.auto_discover import autodiscover
    autodiscover()
    autodiscover()   # second call should be a no-op


def test_autodiscover_registers_tasks():
    from fc_vision.auto_discover import autodiscover
    from fc_vision.tasks.registry import TASK_REGISTRY
    autodiscover()
    for task_type in ("ClassificationTask", "DetectionTask",
                      "SemanticSegmentationTask", "TrackingTask"):
        assert task_type in TASK_REGISTRY, f"{task_type} not registered after autodiscover"


def test_autodiscover_registers_models():
    from fc_vision.auto_discover import autodiscover
    from fc_vision.models.registry import MODEL_REGISTRY
    autodiscover()
    for model_type in ("ClassificationModel", "FasterRCNN",
                       "SemanticFPN", "TrackingModel"):
        assert model_type in MODEL_REGISTRY, f"{model_type} not in MODEL_REGISTRY"


def test_autodiscover_registers_losses():
    from fc_vision.auto_discover import autodiscover
    from fc_vision.losses.registry import LOSS_REGISTRY
    autodiscover()
    for loss_type in ("CrossEntropyLoss", "FocalLoss", "DiceLoss"):
        assert loss_type in LOSS_REGISTRY, f"{loss_type} not in LOSS_REGISTRY"


def test_autodiscover_registers_evaluators():
    from fc_vision.auto_discover import autodiscover
    from fc_vision.evaluation.registry import EVALUATOR_REGISTRY
    autodiscover()
    for ev_type in ("ClassificationEvaluator", "COCOEvaluator",
                    "PanopticEvaluator", "MOTEvaluator"):
        assert ev_type in EVALUATOR_REGISTRY, f"{ev_type} not in EVALUATOR_REGISTRY"


def test_top_level_autodiscover_export():
    import fc_vision
    assert hasattr(fc_vision, "autodiscover")
    fc_vision.autodiscover()


def test_extra_modules_param():
    from fc_vision.auto_discover import autodiscover
    # Pass a known module as extra; should not raise
    autodiscover(extra_modules=["fc_vision.engine.trainer"])
