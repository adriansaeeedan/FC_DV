<div align="center">
  <img src="assets/logo.svg" width="200" alt="Fortune Cookie Deep Vision logo"/>

  # Fortune Cookie Deep Vision

  **A modular PyTorch framework for computer vision research.**

  *Every model predicts something. Ours sees it coming.*

  [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
  [![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
  [![License MIT](https://img.shields.io/badge/license-MIT-green.svg)](#license)
  [![Tests](https://img.shields.io/badge/tests-150%20passing-brightgreen.svg)](#testing)

</div>

---

## What is fc-vision?

**Fortune Cookie Deep Vision** (fc-vision) is a clean, extensible PyTorch
framework for computer vision research. It is designed to grow with you: start
with the built-in backbones and tasks, then slot in your own algorithms and
datasets without touching the existing code.

Think of it as your research kitchen — the cabinets are already stocked
(ResNet, FPN, FasterRCNN, SORT, ...), the recipes are written (YAML configs),
and the oven runs on PyTorch. Bring your own secret ingredients.

**Supported tasks out of the box:**

| Task | Model(s) | Evaluator |
|------|----------|-----------|
| Image Classification | `ClassificationModel` (ResNet + head) | Top-1 / Top-5 accuracy |
| Object Detection | `FasterRCNN` (R50-FPN, MobileNet) | COCO mAP |
| Semantic Segmentation | `SemanticFPN` | Mean IoU |
| Panoptic Segmentation | `PanopticFPN` | PQ / SQ / RQ |
| Multi-Object Tracking | `TrackingModel` + SORT | MOTA / MOTP |

---

## Installation

### Prerequisites

- Python ≥ 3.10
- PyTorch ≥ 2.0 ([install guide](https://pytorch.org/get-started/locally/))

### Option 1 — from source (recommended for research)

```bash
git clone https://github.com/your-org/fc-vision.git
cd fc-vision
pip install -e .
```

This gives you a live-editable install: any change you make to `fc_vision/`
is immediately reflected without reinstalling.

### Option 2 — with optional extras

Install only what you need:

```bash
# Object detection evaluation (COCO API)
pip install -e ".[detection]"

# Tracking metrics (motmetrics)
pip install -e ".[tracking]"

# Experiment logging (TensorBoard + W&B)
pip install -e ".[logging]"

# Everything at once (including dev tools)
pip install -e ".[detection,tracking,logging,dev]"
```

### Option 3 — Docker

No local Python setup needed:

```bash
# CPU image (good for most experiments)
docker build --target cpu -t fc-vision:cpu .
docker run --rm -v $(pwd):/workspace fc-vision:cpu python -m pytest tests/ -q

# GPU image (CUDA 12.1 + cuDNN 8)
docker build --target gpu -t fc-vision:gpu .
docker run --rm --gpus all -v $(pwd):/workspace fc-vision:gpu \
    python -m fc_vision.tools.train --config fc_vision/configs/detection/faster_rcnn_r50_coco.yaml
```

With Docker Compose (mounts source, data, and outputs as volumes):

```bash
docker compose run --rm test           # run the full test suite
docker compose run --rm train-cpu      # train on CPU
docker compose run --rm train-gpu      # train on GPU
docker compose run --rm shell          # drop into an interactive shell
```

---

## Quick Start

```python
import fc_vision
fc_vision.autodiscover()   # register all built-in components

from fc_vision.tasks.registry import TASK_REGISTRY

# Build a semantic segmentation task from a config dict
task = TASK_REGISTRY.build({
    "type": "SemanticSegmentationTask",
    "model": {
        "type": "SemanticFPN",
        "num_classes": 80,
        "pretrained_backbone": True,
    },
    "num_classes": 80,
})

# Train for one step
import torch
images  = torch.rand(2, 3, 512, 512)
targets = [{"semantic_seg": torch.randint(0, 80, (512, 512))} for _ in range(2)]

task.train()
losses = task.train_step((images, targets))
print(losses)   # {"loss_semantic": tensor(4.38, grad_fn=...)}
```

---

## Training

fc-vision uses YAML config files. Every hyperparameter lives in the config;
nothing is hardcoded.

### With the CLI tool

```bash
python -m fc_vision.tools.train \
    --config fc_vision/configs/detection/faster_rcnn_r50_coco.yaml

# Override any config key inline
python -m fc_vision.tools.train \
    --config fc_vision/configs/classification/resnet50_imagenet.yaml \
    training.epochs=50 \
    optimizer.lr=0.002 \
    training.device=cuda
```

### Resuming from a checkpoint

```bash
python -m fc_vision.tools.train \
    --config fc_vision/configs/detection/faster_rcnn_r50_coco.yaml \
    --resume outputs/faster_rcnn/checkpoint_epoch_0010.pth
```

### Available configs

| Path | Task | Dataset |
|------|------|---------|
| `fc_vision/configs/classification/resnet18_cifar10.yaml` | Classification | CIFAR-10 |
| `fc_vision/configs/classification/resnet50_imagenet.yaml` | Classification | ImageNet |
| `fc_vision/configs/detection/faster_rcnn_r50_coco.yaml` | Detection | COCO |
| `fc_vision/configs/segmentation/panoptic_fpn_r50_coco.yaml` | Panoptic Seg | COCO |
| `fc_vision/configs/tracking/sort_mot17.yaml` | Tracking | MOT17 |

### Distributed training (multi-GPU)

```bash
torchrun --nproc_per_node=4 -m fc_vision.tools.train \
    --config fc_vision/configs/detection/faster_rcnn_r50_coco.yaml \
    training.device=cuda
```

`DDPTrainer` is used automatically when `WORLD_SIZE > 1`. Checkpointing and
logging are performed on rank 0 only.

---

## Evaluation & Benchmarking

### Evaluate a single checkpoint

```bash
python -m fc_vision.tools.test \
    --config  fc_vision/configs/detection/faster_rcnn_r50_coco.yaml \
    --checkpoint outputs/faster_rcnn/checkpoint_epoch_0012.pth
```

Results are printed to stdout and saved to `outputs/results.json`.

### Compare multiple models at once

```bash
python -m fc_vision.tools.benchmark \
    --configs     fc_vision/configs/detection/faster_rcnn_r50_coco.yaml \
                  fc_vision/configs/segmentation/panoptic_fpn_r50_coco.yaml \
    --checkpoints outputs/det/ckpt.pth \
                  outputs/seg/ckpt.pth \
    --output-dir  outputs/benchmark
```

A formatted leaderboard table is logged and a `benchmark_results.json` file is
written so you can diff runs across commits.

---

## Testing

```bash
# Run the full test suite
pytest

# Run a specific group
pytest tests/test_panoptic_integration.py -v
pytest tests/test_sort_tracker.py -v

# With coverage report
pytest --cov=fc_vision --cov-report=term-missing
```

The suite currently has **150 tests** covering every component: registries,
configs, backbones, necks, heads, losses, evaluators, tasks, and training
loops — including multi-step overfitting checks to catch silent regressions.

---

## Project Structure

```
fc-vision/
├── fc_vision/
│   ├── auto_discover.py         # one-call registry population
│   ├── config/                  # YAML loading, deep merge, CLI overrides
│   ├── configs/                 # ready-made experiment configs
│   ├── datasets/                # BaseDataset, COCO, MOT, transforms
│   ├── engine/                  # Trainer, DDPTrainer, hooks, checkpointer
│   ├── evaluation/              # BaseEvaluator, COCO, Panoptic, MOT evaluators
│   ├── losses/                  # CrossEntropy, FocalLoss, DiceLoss
│   ├── models/
│   │   ├── backbones/           # ResNet (18/34/50/101/152)
│   │   ├── necks/               # FPN
│   │   ├── heads/               # ClassificationHead, SemanticFPNHead, ReIDHead
│   │   ├── classification_model.py
│   │   ├── detection_model.py   # FasterRCNN wrapper
│   │   ├── panoptic_model.py    # SemanticFPN, PanopticFPN
│   │   └── tracking_model.py
│   ├── optim/                   # optimizer & scheduler builders
│   ├── tasks/                   # BaseTask + one file per task
│   ├── tools/                   # train.py, test.py, benchmark.py
│   ├── tracking/                # KalmanBoxTracker, SORT
│   └── utils/                   # logging, I/O, visualization
├── tests/                       # 150 pytest tests
├── assets/                      # logo and other static assets
├── Dockerfile                   # cpu + gpu build targets
├── docker-compose.yml
└── pyproject.toml
```

---

## Adding Your Own Components

This is where it gets fun. The registry pattern means you can add a new
backbone, loss, or task with **zero changes** to existing files.

### Example: custom backbone

```python
# my_project/my_backbone.py
from fc_vision.models.backbones.registry import BACKBONE_REGISTRY
from fc_vision.models.base import BaseModel
import torch.nn as nn

@BACKBONE_REGISTRY.register
class MyTinyNet(nn.Module):
    out_channels = (64, 128, 256)
    out_indices   = (0, 1, 2)

    def __init__(self, pretrained: bool = False):
        super().__init__()
        ...

    def forward(self, x):
        ...
        return features   # list of tensors
```

Then in your config:

```yaml
model:
  type: ClassificationModel
  backbone:
    type: MyTinyNet
    pretrained: false
  num_classes: 10
```

The same pattern works for losses (`LOSS_REGISTRY`), evaluators
(`EVALUATOR_REGISTRY`), datasets (`DATASET_REGISTRY`), and tasks
(`TASK_REGISTRY`).

To auto-discover your own modules at startup:

```python
import fc_vision
fc_vision.autodiscover(extra_modules=["my_project.my_backbone"])
```

---

## Visualization

```python
from fc_vision.utils import draw_boxes, draw_segmentation_mask, draw_tracks
import numpy as np

# Draw detection results
canvas = draw_boxes(image, boxes, labels=labels, scores=scores,
                    class_names={0: "person", 1: "car"})

# Overlay a segmentation mask
canvas = draw_segmentation_mask(image, mask, alpha=0.5)

# Draw tracking results (boxes + IDs)
canvas = draw_tracks(image, tracks)   # tracks: (N, 5) [x1,y1,x2,y2,id]
```

All functions accept both NumPy arrays and PyTorch tensors. `draw_boxes` and
`draw_tracks` require `opencv-python`; `draw_segmentation_mask` is NumPy-only.

---

## Contributing

Contributions are very welcome — new algorithms, datasets, bug fixes, or
documentation improvements. Here's the short version:

1. **Fork** the repo and create a branch: `git checkout -b feat/my-awesome-backbone`
2. **Write tests first.** Every new component should have unit tests; the bar
   is 80% coverage. Smoke tests that verify a forward pass and a loss-decreases
   check are a solid minimum.
3. **Follow the registry pattern.** New models, tasks, losses, and evaluators
   should register themselves with the appropriate `@REGISTRY.register` decorator.
4. **Keep configs for new models.** Add a YAML file under
   `fc_vision/configs/<task>/` so others can reproduce your results.
5. **Open a pull request.** Describe what you added, link any relevant papers,
   and include example output or a benchmark number if you have one.

If you're unsure whether something fits, open an issue first — it's always
better to discuss before spending time coding.

---

## License

MIT — see [`LICENSE`](LICENSE) for details.

---

<div align="center">
  <sub>Built with PyTorch · Designed to grow · Named after a snack that predicts the future</sub>
</div>
