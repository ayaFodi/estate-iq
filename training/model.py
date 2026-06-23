"""
EfficientNet-B0 multi-task model: room_type (8) + condition_score (5).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


class MultiTaskEfficientNet(nn.Module):
    def __init__(
        self,
        num_room_classes: int = 8,
        num_condition_classes: int = 5,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(p=0.2)
        self.room_head = nn.Linear(in_features, num_room_classes)
        self.condition_head = nn.Linear(in_features, num_condition_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        features = self.dropout(features)
        return self.room_head(features), self.condition_head(features)

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = True


def predict(
    image_tensor: torch.Tensor,
    model: MultiTaskEfficientNet,
    class_maps: dict[str, Any],
) -> dict[str, Any]:
    """Single-image inference helper (batch size 1)."""
    model.eval()
    not_real_estate_id = int(class_maps["not_real_estate_room_type_id"])
    room_types = class_maps["room_types"]
    condition_scores = class_maps["condition_scores"]

    with torch.no_grad():
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        room_logits, cond_logits = model(image_tensor)
        room_id = int(room_logits.argmax(dim=1).item())
        room_type = room_types[room_id]
        if room_id == not_real_estate_id:
            return {"room_type": room_type, "condition_score": None}
        cond_id = int(cond_logits.argmax(dim=1).item())
        return {
            "room_type": room_type,
            "condition_score": int(condition_scores[cond_id]),
        }
