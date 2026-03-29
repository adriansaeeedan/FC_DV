"""Unit tests for COCOEvaluator using mock data (no real COCO files needed)."""

import json
import tempfile
from pathlib import Path

import pytest
import torch

pycocotools = pytest.importorskip("pycocotools", reason="pycocotools not installed")

from pycocotools.coco import COCO  # noqa: E402
from fc_vision.evaluation.coco_evaluator import COCOEvaluator  # noqa: E402


def _make_coco_gt(num_images: int = 3, boxes_per_image: int = 2) -> COCO:
    """Build an in-memory COCO ground-truth object with synthetic annotations."""
    images, annotations = [], []
    ann_id = 1
    for img_id in range(1, num_images + 1):
        images.append({"id": img_id, "width": 640, "height": 480,
                        "file_name": f"{img_id:012d}.jpg"})
        for _ in range(boxes_per_image):
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [10, 10, 100, 80],   # xywh
                "area": 8000.0,
                "iscrowd": 0,
            })
            ann_id += 1

    dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "object", "supercategory": "none"}],
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(dataset, f)
        ann_path = f.name

    import io
    from contextlib import redirect_stdout
    with redirect_stdout(io.StringIO()):
        coco = COCO(ann_path)
    return coco


def _make_predictions(coco_gt: COCO, score: float = 0.9) -> list[dict]:
    """Generate perfect predictions for every GT annotation."""
    preds = []
    for img_id, img_anns in coco_gt.imgToAnns.items():
        boxes, labels, scores = [], [], []
        for ann in img_anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])   # xywh → xyxy
            labels.append(ann["category_id"])
            scores.append(score)
        preds.append({
            "image_id": img_id,
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "scores": torch.tensor(scores, dtype=torch.float32),
        })
    return preds


def test_perfect_predictions_high_map():
    coco_gt = _make_coco_gt()
    ev = COCOEvaluator(coco_gt=coco_gt)
    ev.reset()
    preds = _make_predictions(coco_gt)
    ev.process(preds, [])
    results = ev.evaluate()
    assert results["mAP"] > 50.0, f"Expected high mAP for perfect predictions, got {results['mAP']:.1f}"
    assert results["mAP_50"] > 90.0


def test_no_predictions_returns_zeros():
    coco_gt = _make_coco_gt()
    ev = COCOEvaluator(coco_gt=coco_gt)
    ev.reset()
    # process predictions with no boxes
    ev.process([{"image_id": 1, "boxes": torch.zeros(0, 4),
                  "labels": torch.zeros(0, dtype=torch.int64),
                  "scores": torch.zeros(0)}], [])
    results = ev.evaluate()
    assert results["mAP"] == pytest.approx(0.0)


def test_reset_clears_predictions():
    coco_gt = _make_coco_gt()
    ev = COCOEvaluator(coco_gt=coco_gt)
    preds = _make_predictions(coco_gt)
    ev.process(preds, [])
    ev.reset()
    assert ev._predictions == []


def test_evaluator_without_gt_raises():
    ev = COCOEvaluator(coco_gt=None)
    ev._predictions = [{"image_id": 1, "category_id": 1,
                         "bbox": [0, 0, 10, 10], "score": 0.9}]
    with pytest.raises(RuntimeError, match="COCO ground-truth"):
        ev.evaluate()


def test_result_keys():
    coco_gt = _make_coco_gt()
    ev = COCOEvaluator(coco_gt=coco_gt)
    ev.reset()
    ev.process(_make_predictions(coco_gt), [])
    results = ev.evaluate()
    expected_keys = {"mAP", "mAP_50", "mAP_75", "mAP_s", "mAP_m", "mAP_l"}
    assert expected_keys.issubset(results.keys())
