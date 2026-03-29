"""Custom collate functions for fc-vision DataLoaders.

Detection datasets return variable-length targets (different numbers of boxes
per image), so the default PyTorch collate cannot stack them. Use
:func:`detection_collate` as the ``collate_fn`` argument to DataLoader.
"""

from __future__ import annotations

from typing import Any

import torch


def detection_collate(
    batch: list[tuple[torch.Tensor, dict[str, Any]]]
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Collate a batch from a detection dataset.

    Args:
        batch: List of ``(image_tensor, target_dict)`` pairs.

    Returns:
        ``(images, targets)`` where ``images`` is a batched ``(N, C, H, W)``
        tensor and ``targets`` is a plain Python list of dicts (not stacked).
    """
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets
