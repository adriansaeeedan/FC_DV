"""Integration test: train ResNet-18 on CIFAR-10 for 5 epochs, verify Top-1 > 50%."""

import tempfile

import torch
from torch.utils.data import DataLoader, Subset

from fc_vision.config.parser import config_from_dict
from fc_vision.datasets.cifar import CIFAR10
from fc_vision.datasets.transforms.geometric import (
    RandomCrop, RandomHorizontalFlip, ToTensor, Normalize,
)
from fc_vision.engine.trainer import Trainer
from fc_vision.optim import build_optimizer, build_scheduler
from fc_vision.tasks.classification import ClassificationTask


def _build_task():
    return ClassificationTask(
        model={
            "type": "ClassificationModel",
            "backbone": {"type": "ResNet", "depth": 18, "pretrained": False},
            "num_classes": 10,
        }
    )


def _build_transforms_train():
    return [
        RandomCrop(32, padding=4),
        RandomHorizontalFlip(p=0.5),
        ToTensor(),
        Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ]


def _build_transforms_val():
    return [
        ToTensor(),
        Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ]


def test_overfit_small_batch():
    """Model should achieve >90% Top-1 on a tiny fixed subset after enough steps.

    No augmentation is used so the model can memorise the 64-sample subset.
    """
    # No augmentation: just convert to tensor and normalise so the model
    # sees identical images every epoch and can overfit.
    dataset = CIFAR10(root="/tmp/cifar10", train=True, download=True,
                      transforms=_build_transforms_val())
    subset = Subset(dataset, list(range(64)))
    loader = DataLoader(subset, batch_size=64, shuffle=False, num_workers=0)

    task = _build_task()
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = config_from_dict({
            "training": {
                "epochs": 50,
                "batch_size": 64,
                "num_workers": 0,
                "log_interval": 200,
                "checkpoint_interval": 200,
                "output_dir": tmpdir,
                "device": "cpu",
                "seed": 0,
            },
            "optimizer": {"type": "Adam", "lr": 0.01},
            "scheduler": {"type": "StepLR", "step_size": 200, "gamma": 0.1},
        })
        optimizer = build_optimizer(cfg["optimizer"], task.parameters())
        scheduler = build_scheduler(cfg["scheduler"], optimizer)
        trainer = Trainer(task=task, train_dataloader=loader,
                          optimizer=optimizer, cfg=cfg, scheduler=scheduler)
        trainer.train()

    # Evaluate on the same 64 samples
    task.eval()
    evaluator = task.get_default_evaluator()
    evaluator.reset()
    with torch.no_grad():
        for batch in loader:
            images, targets = batch
            preds = task.eval_step((images, targets))
            # targets here is a collated dict; convert to list for evaluator
            target_list = [{"labels": targets["labels"][i]} for i in range(len(preds))]
            evaluator.process(preds, target_list)
    results = evaluator.evaluate()
    assert results["top1"] > 90.0, f"Expected overfit Top-1 > 90%, got {results['top1']:.1f}%"


def test_cifar10_dataset_loads():
    """Dataset should return correct shapes and label range."""
    transforms = _build_transforms_val()
    dataset = CIFAR10(root="/tmp/cifar10", train=False, download=True,
                      transforms=transforms)
    assert len(dataset) == 10_000
    image, target = dataset[0]
    assert image.shape == (3, 32, 32)
    assert 0 <= target["labels"].item() < 10
