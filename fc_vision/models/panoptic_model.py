"""Panoptic segmentation models for fc-vision.

``SemanticFPN`` is a standalone semantic segmentation model.
``PanopticFPN`` combines instance segmentation (via torchvision MaskRCNN
internals) with semantic segmentation sharing the same backbone+FPN.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.detection as tv_det
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights

from fc_vision.models.base import BaseModel
from fc_vision.models.classification_model import MODEL_REGISTRY
from fc_vision.models.heads.segmentation_head import SemanticFPNHead


@MODEL_REGISTRY.register
class SemanticFPN(BaseModel):
    """Semantic segmentation model: ResNet50-FPN backbone + SemanticFPNHead.

    Wraps torchvision's ResNet+FPN backbone (same used in MaskRCNN) and adds
    a SemanticFPNHead on top.

    Args:
        num_classes: Number of semantic classes.
        pretrained_backbone: Load ImageNet-pretrained backbone weights.
        hidden_channels: Hidden channels in the semantic head.
        num_convs: Conv layers in the semantic head.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = True,
        hidden_channels: int = 128,
        num_convs: int = 4,
    ) -> None:
        super().__init__()
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

        self.backbone = resnet_fpn_backbone(
            backbone_name="resnet50",
            weights="IMAGENET1K_V1" if pretrained_backbone else None,
            trainable_layers=3,
        )
        fpn_channels = self.backbone.out_channels  # 256 for default FPN

        self.semantic_head = SemanticFPNHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
            hidden_channels=hidden_channels,
            num_convs=num_convs,
        )
        self._num_classes = num_classes

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | torch.Tensor:
        """
        Args:
            images: Float tensor ``(N, 3, H, W)`` in ``[0, 1]``.
            targets: List of per-image dicts with ``"semantic_seg"``
                     (LongTensor[H, W]) during training.

        Returns:
            Training: ``{"loss_semantic": scalar}``.
            Inference: Logit tensor ``(N, num_classes, H, W)``.
        """
        image_list = [images[i] for i in range(images.shape[0])]
        # The torchvision backbone expects [0,1] tensors; it handles normalisation
        feat_dict = self.backbone(images)
        # feat_dict keys: '0'(P2), '1'(P3), '2'(P4), '3'(P5), 'pool'(P6)
        feature_list = [feat_dict[k] for k in sorted(feat_dict.keys()) if k != "pool"]

        h, w = images.shape[-2:]
        logits = self.semantic_head(feature_list, target_size=(h, w))

        if targets is not None:
            sem_targets = torch.stack([t["semantic_seg"] for t in targets])  # (N, H, W)
            loss = F.cross_entropy(logits, sem_targets, ignore_index=255)
            return {"loss_semantic": loss}

        return logits


@MODEL_REGISTRY.register
class PanopticFPN(BaseModel):
    """Panoptic FPN: shared ResNet50-FPN backbone feeding both
    a MaskRCNN instance head (for "things") and a SemanticFPNHead (for "stuff").

    Args:
        num_thing_classes: Number of "things" categories (+ background = num_thing_classes+1).
        num_stuff_classes: Number of "stuff" categories.
        thing_class_ids: Set of category IDs considered "things" for panoptic fusion.
        pretrained: Load COCO-pretrained MaskRCNN weights.
        pretrained_backbone: Load ImageNet backbone weights (used when pretrained=False).
        semantic_hidden_channels: Hidden channels for the semantic head.
        instance_score_thresh: Minimum instance score kept during panoptic fusion.
        stuff_area_limit: Minimum area for a stuff segment to be kept.
    """

    def __init__(
        self,
        num_thing_classes: int = 80,
        num_stuff_classes: int = 53,
        thing_class_ids: set[int] | None = None,
        pretrained: bool = False,
        pretrained_backbone: bool = True,
        semantic_hidden_channels: int = 128,
        instance_score_thresh: float = 0.6,
        stuff_area_limit: int = 4096,
    ) -> None:
        super().__init__()
        self._thing_class_ids = set(thing_class_ids) if thing_class_ids else set()
        self._instance_score_thresh = instance_score_thresh
        self._stuff_area_limit = stuff_area_limit
        self._num_thing_classes = num_thing_classes
        self._num_stuff_classes = num_stuff_classes
        self._num_classes = num_thing_classes + num_stuff_classes + 1  # +1 for background

        # ------------------------------------------------------------------ Instance branch
        if pretrained:
            weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
            maskrcnn = tv_det.maskrcnn_resnet50_fpn(weights=weights)
        else:
            backbone_weights = "IMAGENET1K_V1" if pretrained_backbone else None
            maskrcnn = tv_det.maskrcnn_resnet50_fpn(
                weights=None,
                weights_backbone=backbone_weights,
                num_classes=num_thing_classes + 1,  # +1 background
            )

        # Extract and share the backbone/FPN and the transforms
        self.backbone = maskrcnn.backbone           # ResNet + FPN
        self.transform = maskrcnn.transform         # GeneralizedRCNNTransform
        self.rpn = maskrcnn.rpn                     # Region Proposal Network
        self.roi_heads = maskrcnn.roi_heads         # ROI pooling + Mask head

        # If pretrained on COCO-91 but we need different num_classes, swap predictor
        if pretrained and num_thing_classes != 80:
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
            in_features = self.roi_heads.box_predictor.cls_score.in_features
            self.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_thing_classes + 1)
            in_features_mask = self.roi_heads.mask_predictor.conv5_mask.in_channels
            self.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_thing_classes + 1)

        # ------------------------------------------------------------------ Semantic branch
        fpn_channels = self.backbone.out_channels
        self.semantic_head = SemanticFPNHead(
            in_channels=fpn_channels,
            num_classes=self._num_classes,
            hidden_channels=semantic_hidden_channels,
        )

    def forward(
        self,
        images: torch.Tensor,
        targets: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Training targets dict per image must have:
          - ``"boxes"``        FloatTensor[N,4] xyxy
          - ``"labels"``       Int64Tensor[N]
          - ``"masks"``        BoolTensor[N,H,W]
          - ``"semantic_seg"`` LongTensor[H,W]   (class IDs, 255 = ignore)

        Returns during training: dict of all losses.
        Returns during inference: list of per-image panoptic result dicts.
        """
        orig_sizes = [images[i].shape[-2:] for i in range(images.shape[0])]
        image_list = [images[i] for i in range(images.shape[0])]

        # Step 1: transform (normalize + resize to detection-friendly size)
        transformed_images, transformed_targets = self.transform(image_list, targets)

        # Step 2: shared backbone + FPN
        features = self.backbone(transformed_images.tensors)
        feature_list = [features[k] for k in sorted(features.keys()) if k != "pool"]

        if self.training:
            assert targets is not None

            # Instance branch losses
            proposals, rpn_losses = self.rpn(transformed_images, features, transformed_targets)
            _, instance_losses = self.roi_heads(
                features, proposals, transformed_images.image_sizes, transformed_targets
            )

            # Semantic branch loss
            semantic_logits = self.semantic_head(
                feature_list,
                target_size=transformed_images.tensors.shape[-2:],
            )
            sem_targets = torch.stack([t["semantic_seg"] for t in targets]).to(
                semantic_logits.device
            )
            # Resize semantic targets to match logit spatial size
            sem_h, sem_w = semantic_logits.shape[-2:]
            if sem_targets.shape[-2:] != (sem_h, sem_w):
                sem_targets = F.interpolate(
                    sem_targets.unsqueeze(1).float(), size=(sem_h, sem_w), mode="nearest"
                ).squeeze(1).long()
            loss_semantic = F.cross_entropy(semantic_logits, sem_targets, ignore_index=255)

            return {**rpn_losses, **instance_losses, "loss_semantic": loss_semantic}

        else:
            # Inference
            proposals, _ = self.rpn(transformed_images, features, None)
            instance_preds, _ = self.roi_heads(
                features, proposals, transformed_images.image_sizes, None
            )
            instance_preds = self.transform.postprocess(
                instance_preds, transformed_images.image_sizes, orig_sizes
            )

            semantic_logits = self.semantic_head(feature_list)

            results = []
            for i, inst in enumerate(instance_preds):
                orig_h, orig_w = orig_sizes[i]
                sem_logit = F.interpolate(
                    semantic_logits[i].unsqueeze(0),
                    size=(orig_h, orig_w),
                    mode="bilinear", align_corners=False,
                ).squeeze(0)
                pan_seg, segments_info = self._panoptic_fusion(inst, sem_logit)
                results.append({
                    "panoptic_seg": pan_seg,
                    "segments_info": segments_info,
                    "instance_preds": inst,
                })
            return results

    def _panoptic_fusion(
        self,
        instance_pred: dict[str, Any],
        semantic_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, list[dict]]:
        """Merge instance and semantic predictions into a panoptic segmentation.

        Returns:
            panoptic_seg: LongTensor (H, W) where each value is a unique segment ID
                         (0 = void).
            segments_info: List of dicts with ``id``, ``category_id``, ``isthing``.
        """
        h, w = semantic_logits.shape[-2:]
        panoptic_seg = torch.zeros(h, w, dtype=torch.long, device=semantic_logits.device)
        segments_info: list[dict] = []
        seg_id = 1

        # --- Things: use instance masks for "things" categories ---
        boxes = instance_pred.get("boxes", torch.zeros(0, 4))
        labels = instance_pred.get("labels", torch.zeros(0, dtype=torch.long))
        scores = instance_pred.get("scores", torch.zeros(0))
        masks = instance_pred.get("masks", torch.zeros(0, 1, h, w))

        for k in range(len(scores)):
            if scores[k] < self._instance_score_thresh:
                continue
            mask = masks[k, 0] > 0.5    # binary (H, W)
            # Only assign pixels not yet assigned
            mask = mask & (panoptic_seg == 0)
            if mask.sum() < 1:
                continue
            panoptic_seg[mask] = seg_id
            segments_info.append({
                "id": seg_id,
                "category_id": int(labels[k]),
                "isthing": True,
                "score": float(scores[k]),
            })
            seg_id += 1

        # --- Stuff: assign remaining pixels via semantic segmentation ---
        semantic_pred = semantic_logits.argmax(dim=0)   # (H, W)
        unassigned = panoptic_seg == 0

        for cat_id in semantic_pred[unassigned].unique().tolist():
            if cat_id == 0:   # background / void
                continue
            stuff_mask = unassigned & (semantic_pred == cat_id)
            if stuff_mask.sum() < self._stuff_area_limit:
                continue
            panoptic_seg[stuff_mask] = seg_id
            segments_info.append({
                "id": seg_id,
                "category_id": int(cat_id),
                "isthing": False,
            })
            seg_id += 1

        return panoptic_seg, segments_info
