"""Image preprocessing utilities for inference and training."""

from __future__ import annotations

from io import BytesIO
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_pil_image(image_bytes: bytes) -> Image.Image:
    """Load raw image bytes as an RGB PIL image."""
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def preprocess_for_torch(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    """Resize and normalize PIL image for PyTorch model inference."""
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transform(image).unsqueeze(0)


def preprocess_for_tf(image: Image.Image, image_size: int = 224) -> np.ndarray:
    """Resize and normalize PIL image for TensorFlow/Keras model inference."""
    resized = image.resize((image_size, image_size))
    image_array = np.asarray(resized).astype("float32") / 255.0
    return np.expand_dims(image_array, axis=0)


def get_original_array(image: Image.Image) -> np.ndarray:
    """Return image as uint8 RGB ndarray."""
    return np.asarray(image).astype(np.uint8)


def top_k_from_probs(probabilities: np.ndarray, class_names: list[str], k: int = 3) -> list[dict[str, float | str]]:
    """Return top-k class probabilities sorted descending."""
    indices = np.argsort(probabilities)[::-1][:k]
    return [
        {
            "label": class_names[index],
            "probability": float(probabilities[index]),
        }
        for index in indices
    ]


def resize_shape(image_array: np.ndarray, max_side: int = 512) -> Tuple[int, int]:
    """Compute resized shape preserving aspect ratio for visualization."""
    height, width = image_array.shape[:2]
    if max(height, width) <= max_side:
        return width, height

    if width >= height:
        scale = max_side / width
    else:
        scale = max_side / height

    return int(width * scale), int(height * scale)
