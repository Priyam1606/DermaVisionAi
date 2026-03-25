"""CNN + Transformer hybrid model for medical image classification."""

from __future__ import annotations

import warnings

import torch
from torch import nn
from torchvision import models


class CNNTransformerHybrid(nn.Module):
    """Hybrid architecture using ResNet feature map tokens with Transformer encoder."""

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        heads: int = 8,
        depth: int = 2,
        pretrained: bool = False,
    ) -> None:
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
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-2])

        self.proj = nn.Conv2d(2048, embed_dim, kernel_size=1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            batch_first=True,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Run hybrid forward pass and return class logits."""
        feat = self.feature_extractor(image_tensor)
        tokens = self.proj(feat)
        batch, channels, height, width = tokens.shape
        tokens = tokens.reshape(batch, channels, height * width).transpose(1, 2)

        encoded = self.transformer(tokens)
        pooled = self.norm(encoded.mean(dim=1))
        return self.classifier(pooled)
