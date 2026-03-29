"""Unit tests for ClassificationModel and ClassificationTask."""

import torch
import pytest

from fc_vision.models.classification_model import ClassificationModel


def _resnet18_cls(num_classes: int = 10) -> ClassificationModel:
    return ClassificationModel(
        backbone={"type": "ResNet", "depth": 18, "pretrained": False},
        num_classes=num_classes,
    )


def test_classification_model_inference_shape():
    model = _resnet18_cls(num_classes=10)
    model.eval()
    images = torch.randn(2, 3, 32, 32)
    preds = model(images)
    assert len(preds) == 2
    assert preds[0]["logits"].shape == (10,)


def test_classification_model_training_returns_loss():
    model = _resnet18_cls(num_classes=10)
    images = torch.randn(4, 3, 32, 32)
    targets = {"labels": torch.randint(0, 10, (4,))}
    loss_dict = model(images, targets)
    assert "loss_cls" in loss_dict
    assert loss_dict["loss_cls"].ndim == 0   # scalar


def test_classification_model_no_nan():
    model = _resnet18_cls(num_classes=10)
    images = torch.randn(2, 3, 32, 32)
    targets = {"labels": torch.tensor([0, 1])}
    loss_dict = model(images, targets)
    assert not torch.isnan(loss_dict["loss_cls"])


def test_freeze_backbone():
    model = _resnet18_cls()
    model.freeze_backbone()
    for param in model.backbone.parameters():
        assert not param.requires_grad
    model.unfreeze_backbone()
    for param in model.backbone.parameters():
        assert param.requires_grad


def test_num_parameters():
    model = _resnet18_cls()
    assert model.num_parameters() > 0
    assert model.num_parameters(trainable_only=True) == model.num_parameters()
    model.freeze_backbone()
    assert model.num_parameters(trainable_only=True) < model.num_parameters()


def test_classification_task_train_step():
    from fc_vision.tasks.classification import ClassificationTask
    task = ClassificationTask(
        model={
            "type": "ClassificationModel",
            "backbone": {"type": "ResNet", "depth": 18, "pretrained": False},
            "num_classes": 10,
        }
    )
    images = torch.randn(4, 3, 32, 32)
    targets = {"labels": torch.randint(0, 10, (4,))}
    loss_dict = task.train_step((images, targets))
    assert "loss_cls" in loss_dict
    assert loss_dict["loss_cls"].requires_grad


def test_classification_task_eval_step():
    from fc_vision.tasks.classification import ClassificationTask
    task = ClassificationTask(
        model={
            "type": "ClassificationModel",
            "backbone": {"type": "ResNet", "depth": 18, "pretrained": False},
            "num_classes": 10,
        }
    )
    task.eval()
    images = torch.randn(3, 3, 32, 32)
    targets = {"labels": torch.randint(0, 10, (3,))}
    preds = task.eval_step((images, targets))
    assert len(preds) == 3
    assert "logits" in preds[0]


def test_resnet_depths():
    for depth in [18, 34, 50]:
        model = ClassificationModel(
            backbone={"type": "ResNet", "depth": depth, "pretrained": False},
            num_classes=5,
        )
        model.eval()
        with torch.no_grad():
            x = torch.randn(1, 3, 32, 32)
            preds = model(x)
        assert preds[0]["logits"].shape == (5,)


def test_invalid_resnet_depth():
    from fc_vision.models.backbones.resnet import ResNet
    with pytest.raises(ValueError, match="Unsupported"):
        ResNet(depth=999)
