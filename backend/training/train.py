"""Training script for DermaMNIST with ResNet50 and CNN+Transformer hybrid."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import transforms

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from models import BaselineCNN, CNNTransformerHybrid


DERMAMNIST_CLASSES = [
    "Actinic keratoses (AKIEC)",
    "Basal cell carcinoma (BCC)",
    "Benign keratosis-like (BKL)",
    "Dermatofibroma (DF)",
    "Melanoma (MEL)",
    "Melanocytic nevi (NV)",
    "Vascular lesions (VASC)",
]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Train DermaMNIST medical imaging classifiers")
    parser.add_argument("--model", type=str, default="all", choices=["resnet50", "hybrid", "all"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default="weights")
    return parser.parse_args()


def build_model(name: str, num_classes: int) -> nn.Module:
    """Build model by name."""
    if name == "resnet50":
        return BaselineCNN(num_classes=num_classes, pretrained=True)
    return CNNTransformerHybrid(num_classes=num_classes, pretrained=True)


def _label_to_int(label: Any) -> int:
    if isinstance(label, torch.Tensor):
        return int(label.view(-1)[0].item())
    if hasattr(label, "item"):
        return int(label.item())
    if isinstance(label, (list, tuple)):
        return int(label[0])
    return int(label)


def get_dermamnist_loaders(batch_size: int, image_size: int, num_workers: int) -> tuple[DataLoader, DataLoader, list[str]]:
    """Build DermaMNIST train/val dataloaders with preprocessing transforms."""
    medmnist_module = importlib.import_module("medmnist")
    info = medmnist_module.INFO["dermamnist"]
    dataset_class = getattr(medmnist_module, info["python_class"])

    train_tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    val_tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    train_set = dataset_class(split="train", transform=train_tfms, target_transform=_label_to_int, download=True, as_rgb=True)
    val_set = dataset_class(split="val", transform=val_tfms, target_transform=_label_to_int, download=True, as_rgb=True)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, DERMAMNIST_CLASSES


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Compute validation loss and accuracy."""
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train_single_model(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_names: list[str],
    epochs: int,
    lr: float,
    image_size: int,
    output_dir: Path,
) -> None:
    """Train one model and save checkpoint with metadata."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\nTraining model: {model_name} on DermaMNIST")
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        seen = 0
        for batch_index, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            seen += batch_size

            if batch_index % 40 == 0:
                print(
                    f"[{model_name}] Epoch {epoch}/{epochs} - "
                    f"batch {batch_index}/{len(train_loader)} - "
                    f"loss: {loss.item():.4f}"
                )

        train_loss = running_loss / max(seen, 1)
        val_loss, val_acc = evaluate(model, val_loader, device)
        epoch_time = time.time() - epoch_start
        print(
            f"[{model_name}] Epoch {epoch}/{epochs} - "
            f"train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - "
            f"time: {epoch_time:.1f}s"
        )
        scheduler.step()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_name}_dermamnist.pt"
    checkpoint = {
        "state_dict": model.state_dict(),
        "model_name": model_name,
        "num_classes": len(class_names),
        "class_names": class_names,
        "image_size": image_size,
    }
    torch.save(checkpoint, str(output_path))
    print(f"Saved weights to: {output_path}")


def main() -> None:
    """Train selected DermaMNIST model(s) and save PyTorch weights."""
    args = parse_args()

    if not torch.cuda.is_available():
        if args.batch_size > 16:
            args.batch_size = 16
            print("CUDA unavailable. Using CPU-safe batch size: 16")
        if os.name == "nt" and args.num_workers > 0:
            args.num_workers = 0
            print("Windows CPU mode detected. Using num_workers=0 for stability.")

    train_loader, val_loader, class_names = get_dermamnist_loaders(
        batch_size=args.batch_size,
        image_size=args.img_size,
        num_workers=args.num_workers,
    )

    models_to_train = ["resnet50", "hybrid"] if args.model == "all" else [args.model]
    output_dir = Path(args.out_dir)

    for model_name in models_to_train:
        train_single_model(
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            class_names=class_names,
            epochs=args.epochs,
            lr=args.lr,
            image_size=args.img_size,
            output_dir=output_dir,
        )

    print(f"Class names: {class_names}")


if __name__ == "__main__":
    main()
