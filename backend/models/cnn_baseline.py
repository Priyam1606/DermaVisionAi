"""Baseline CNN architecture for medical image classification."""

from __future__ import annotations

import warnings

import torch
from torch import nn
from torchvision import models


class BaselineCNN(nn.Module):
    """ResNet-50 based CNN baseline classifier."""

    def __init__(self, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        try:
            backbone = models.resnet50(weights=weights)
        except RuntimeError as exc:
            warnings.warn(
                f"Failed to load pretrained ResNet50 weights ({exc}). Falling back to random initialization.",
                RuntimeWarning,
            )
            backbone = models.resnet50(weights=None)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Run forward pass and return class logits."""
        features = self.backbone(image_tensor)
        return self.classifier(features)
