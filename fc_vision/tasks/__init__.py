from fc_vision.tasks.base import BaseTask
from fc_vision.tasks.registry import TASK_REGISTRY
import fc_vision.tasks.toy            # noqa: F401
import fc_vision.tasks.classification # noqa: F401
import fc_vision.tasks.detection              # noqa: F401
import fc_vision.tasks.panoptic_segmentation  # noqa: F401

__all__ = ["BaseTask", "TASK_REGISTRY"]
