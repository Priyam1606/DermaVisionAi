"""Model architectures for medical imaging classification."""

from .cnn_baseline import BaselineCNN
from .cnn_transformer import CNNTransformerHybrid

__all__ = ["BaselineCNN", "CNNTransformerHybrid"]
