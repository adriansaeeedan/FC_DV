from fc_vision.models.heads.registry import HEAD_REGISTRY
import fc_vision.models.heads.classification_head   # noqa: F401
import fc_vision.models.heads.segmentation_head     # noqa: F401

__all__ = ["HEAD_REGISTRY"]
