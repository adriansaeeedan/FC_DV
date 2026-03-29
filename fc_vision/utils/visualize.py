"""Visualization utilities for detections, segmentation masks, and tracks."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


# Palette for automatic colour assignment
_PALETTE = [
    (220,  20,  60), (119,  11,  32), (  0,   0, 142), (  0,   0, 230),
    (106,   0, 228), (  0,  60, 100), (  0,  80, 100), (  0,   0,  70),
    (  0,   0, 192), (250, 170,  30), (100, 170,  30), (220, 220,   0),
    (175, 116, 175), (250,   0,  30), (165,  42,  42), (255,  77, 255),
    (  0, 226, 252), (182, 182, 255), (  0,  82,   0), (120, 166, 157),
]


def _get_color(idx: int) -> tuple[int, int, int]:
    return _PALETTE[idx % len(_PALETTE)]


def _to_numpy_uint8(image: "np.ndarray | torch.Tensor") -> np.ndarray:
    """Convert a (C,H,W) or (H,W,C) image to uint8 HWC numpy array."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] in (1, 3, 4):
        image = image.transpose(1, 2, 0)   # CHW → HWC
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).clip(0, 255)
        image = image.astype(np.uint8)
    return np.ascontiguousarray(image)


def draw_boxes(
    image: "np.ndarray | torch.Tensor",
    boxes: "np.ndarray | torch.Tensor | list",
    labels: "Sequence[int] | None" = None,
    scores: "Sequence[float] | None" = None,
    class_names: "dict[int, str] | list[str] | None" = None,
    thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes on an image.

    Args:
        image: (C,H,W) tensor or (H,W,C) uint8/float numpy array.
        boxes: (N, 4) array of xyxy boxes.
        labels: (N,) integer class indices.
        scores: (N,) confidence scores (printed next to labels).
        class_names: Mapping from class index to string name.
        thickness: Line thickness in pixels.

    Returns:
        (H, W, 3) uint8 numpy array with boxes drawn.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("draw_boxes requires opencv-python: pip install opencv-python") from exc

    canvas = _to_numpy_uint8(image).copy()
    if canvas.shape[2] == 1:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    if isinstance(boxes, torch.Tensor):
        boxes = boxes.detach().cpu().numpy()
    boxes = np.asarray(boxes).reshape(-1, 4)

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        label_idx = int(labels[i]) if labels is not None else i
        color = _get_color(label_idx)
        bgr = (color[2], color[1], color[0])

        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, thickness)

        text_parts: list[str] = []
        if class_names is not None:
            if isinstance(class_names, dict):
                text_parts.append(class_names.get(label_idx, str(label_idx)))
            else:
                idx = label_idx
                text_parts.append(class_names[idx] if idx < len(class_names) else str(idx))
        elif labels is not None:
            text_parts.append(str(label_idx))
        if scores is not None:
            text_parts.append(f"{float(scores[i]):.2f}")

        if text_parts:
            text = " ".join(text_parts)
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(canvas, (x1, y1 - th - baseline - 4), (x1 + tw, y1), bgr, -1)
            cv2.putText(
                canvas, text, (x1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
            )

    return canvas


def draw_segmentation_mask(
    image: "np.ndarray | torch.Tensor",
    mask: "np.ndarray | torch.Tensor",
    class_colors: "dict[int, tuple[int, int, int]] | None" = None,
    alpha: float = 0.5,
    ignore_index: int = 255,
) -> np.ndarray:
    """Overlay a semantic segmentation mask on an image.

    Args:
        image: (C,H,W) tensor or (H,W,C) uint8/float array.
        mask: (H,W) long integer array of class indices.
        class_colors: Optional mapping {class_id: (R,G,B)}.  Auto-assigned if None.
        alpha: Blend factor for the mask overlay (0 = no overlay, 1 = mask only).
        ignore_index: Pixels with this index are left unchanged.

    Returns:
        (H, W, 3) uint8 numpy array with mask blended in.
    """
    canvas = _to_numpy_uint8(image).copy()
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask, dtype=np.int64)

    color_layer = np.zeros_like(canvas)
    unique_classes = np.unique(mask)
    for cls in unique_classes:
        if cls == ignore_index:
            continue
        color = (
            class_colors[int(cls)]
            if class_colors and int(cls) in class_colors
            else _get_color(int(cls))
        )
        color_layer[mask == cls] = color

    valid = (mask != ignore_index)[..., None]
    blended = np.where(valid, (canvas * (1 - alpha) + color_layer * alpha).astype(np.uint8), canvas)
    return blended.astype(np.uint8)


def draw_tracks(
    image: "np.ndarray | torch.Tensor",
    tracks: "np.ndarray | torch.Tensor",
    track_id_to_color: "dict[int, tuple[int, int, int]] | None" = None,
    thickness: int = 2,
) -> np.ndarray:
    """Draw tracking results (boxes + IDs) on an image.

    Args:
        image: (C,H,W) tensor or (H,W,C) uint8/float array.
        tracks: (N, 5) array of [x1, y1, x2, y2, track_id].
        track_id_to_color: Optional fixed colour per track ID.
        thickness: Line thickness in pixels.

    Returns:
        (H, W, 3) uint8 numpy array with tracks drawn.
    """
    if isinstance(tracks, torch.Tensor):
        tracks = tracks.detach().cpu().numpy()
    tracks = np.asarray(tracks).reshape(-1, 5)

    boxes = tracks[:, :4]
    ids = tracks[:, 4].astype(int)
    label_names = {tid: f"ID:{tid}" for tid in np.unique(ids)}
    colors = track_id_to_color or {tid: _get_color(tid) for tid in np.unique(ids)}

    try:
        import cv2
    except ImportError as exc:
        raise ImportError("draw_tracks requires opencv-python: pip install opencv-python") from exc

    canvas = _to_numpy_uint8(image).copy()
    for box, tid in zip(boxes, ids):
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        color = colors.get(tid, _get_color(int(tid)))
        bgr = (color[2], color[1], color[0])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, thickness)
        text = label_names.get(tid, str(tid))
        cv2.putText(canvas, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1, cv2.LINE_AA)
    return canvas


def make_segmentation_legend(
    class_names: "dict[int, str]",
    class_colors: "dict[int, tuple[int, int, int]] | None" = None,
    swatch_size: int = 20,
) -> np.ndarray:
    """Render a colour legend for segmentation class labels.

    Args:
        class_names: Mapping {class_id: name}.
        class_colors: Optional fixed colour per class.
        swatch_size: Height/width of the colour swatch in pixels.

    Returns:
        (H, W, 3) uint8 numpy array containing the legend image.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("make_segmentation_legend requires opencv-python") from exc

    rows = []
    for cls_id in sorted(class_names):
        color = (
            class_colors[cls_id]
            if class_colors and cls_id in class_colors
            else _get_color(cls_id)
        )
        swatch = np.full((swatch_size, swatch_size, 3), color, dtype=np.uint8)
        text_img = np.full((swatch_size, 200, 3), 255, dtype=np.uint8)
        cv2.putText(
            text_img, f"{cls_id}: {class_names[cls_id]}", (4, swatch_size - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA,
        )
        rows.append(np.hstack([swatch, text_img]))

    return np.vstack(rows) if rows else np.zeros((1, 220, 3), dtype=np.uint8)
