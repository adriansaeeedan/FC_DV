"""Tracking task — wires detector + SORT tracker + MOT evaluator."""

from __future__ import annotations

from typing import Any

import torch

from fc_vision.evaluation.mot_evaluator import MOTEvaluator
from fc_vision.models.tracking_model import TrackingModel
from fc_vision.tasks.base import BaseTask
from fc_vision.tasks.registry import TASK_REGISTRY
from fc_vision.tracking.sort import SORT


def _to_numpy(boxes: Any, scores: Any | None = None) -> "np.ndarray":  # noqa: F821
    import numpy as np
    b = boxes.detach().cpu().numpy() if hasattr(boxes, "detach") else boxes
    if scores is None:
        return b
    s = scores.detach().cpu().numpy() if hasattr(scores, "detach") else scores
    return np.concatenate([b, s[:, None]], axis=1)


@TASK_REGISTRY.register
class TrackingTask(BaseTask):
    """Online multi-object tracking task using SORT.

    Train mode:  runs per-frame detection and returns detection losses.
    Eval mode:   runs SORT tracker across a full sequence, returns per-frame
                 tracking results and accumulates MOT metrics.

    Args:
        model: ``dict`` with ``type`` and constructor kwargs for the tracking
               model, or a pre-built ``TrackingModel`` instance.
        sort_max_age: SORT ``max_age`` parameter.
        sort_min_hits: SORT ``min_hits`` parameter.
        sort_iou_threshold: SORT IoU matching threshold.
        det_score_threshold: Minimum detection score sent to SORT.
    """

    def __init__(
        self,
        model: dict[str, Any] | TrackingModel,
        sort_max_age: int = 1,
        sort_min_hits: int = 3,
        sort_iou_threshold: float = 0.3,
        det_score_threshold: float = 0.5,
    ) -> None:
        if isinstance(model, dict):
            from fc_vision.models.registry import MODEL_REGISTRY
            cfg = dict(model)
            model_type = cfg.pop("type", "TrackingModel")
            model = MODEL_REGISTRY.build({"type": model_type, **cfg})
        super().__init__(model=model)

        self._tracker = SORT(
            max_age=sort_max_age,
            min_hits=sort_min_hits,
            iou_threshold=sort_iou_threshold,
        )
        self.det_score_threshold = det_score_threshold

    # ------------------------------------------------------------------

    def train_step(self, batch: Any) -> dict[str, torch.Tensor]:
        """Per-frame detection training step.

        ``batch`` is a tuple ``(images, targets)`` where ``images`` is a
        ``(B, C, H, W)`` tensor and ``targets`` is a list of dicts with
        ``boxes`` and ``labels`` keys (standard detection format).
        """
        images, targets = batch
        return self.model(images, targets)

    def eval_step(self, batch: Any) -> list[dict[str, Any]]:
        """Run SORT tracker over a single sequence.

        ``batch`` is a tuple ``(frames, targets)`` where:
        * ``frames`` – list of ``(C, H, W)`` tensors (one full sequence).
        * ``targets`` – list of per-frame target dicts (for GT passing through).

        Resets the tracker at the start of each call.

        Returns list of per-frame tracking dicts with keys:
        ``boxes``, ``track_ids``, ``scores``, ``frame_id``.
        """
        import numpy as np

        frames, targets = batch
        self._tracker.reset()
        results: list[dict[str, Any]] = []

        with torch.no_grad():
            for frame_idx, frame in enumerate(frames):
                # Add batch dimension for the model
                img_tensor = frame.unsqueeze(0)
                dets = self.model(img_tensor)   # list of 1 pred dict
                det = dets[0]

                boxes = det["boxes"].cpu()
                scores = det["scores"].cpu()
                labels = det["labels"].cpu()

                # Filter by score
                keep = scores >= self.det_score_threshold
                boxes = boxes[keep]
                scores = scores[keep]
                labels = labels[keep]

                # SORT expects numpy [x1,y1,x2,y2,score]
                if len(boxes) > 0:
                    det_np = _to_numpy(boxes, scores)
                else:
                    det_np = np.empty((0, 5), dtype=np.float64)

                tracks = self._tracker.update(det_np)   # (K, 5): x1,y1,x2,y2,id

                tgt = targets[frame_idx] if targets else {}
                results.append({
                    "boxes": torch.tensor(tracks[:, :4], dtype=torch.float32) if len(tracks) else torch.zeros(0, 4),
                    "track_ids": torch.tensor(tracks[:, 4], dtype=torch.long) if len(tracks) else torch.zeros(0, dtype=torch.long),
                    "scores": scores,
                    "frame_id": tgt.get("frame_id", frame_idx + 1),
                })

        return results

    def get_default_evaluator(self) -> MOTEvaluator:
        return MOTEvaluator()
