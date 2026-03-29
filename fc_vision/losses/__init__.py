from fc_vision.losses.base import BaseLoss
from fc_vision.losses.registry import LOSS_REGISTRY
import fc_vision.losses.cross_entropy  # noqa: F401
import fc_vision.losses.focal_loss     # noqa: F401
import fc_vision.losses.dice_loss      # noqa: F401

__all__ = ["BaseLoss", "LOSS_REGISTRY"]
