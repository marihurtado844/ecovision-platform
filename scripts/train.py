"""Fine-tune ResNet18 on an image dataset organised in folders.

Expected layout (one folder per class, any class names):

    data/waste/train/cardboard/*.jpg
    data/waste/train/glass/*.jpg
    ...
    data/waste/val/cardboard/*.jpg
    ...

Example:
    python -m scripts.train --data-dir data/waste --epochs 10 --output models/waste_resnet18.pt

The script prints the training loss and validation accuracy of each epoch and
saves the checkpoint with the best validation accuracy, together with the class
names, so it can be loaded by the API and by scripts/predict.py.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18

from app.model import MODEL_ARCH, get_device

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet18 on a folder dataset.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with train/ and val/")
    parser.add_argument("--output", type=Path, default=Path("models/waste_resnet18.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Train only the final layer (faster, useful for small datasets)",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_dataloaders(data_dir: Path, batch_size: int, num_workers: int):
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=val_tf)
    if train_ds.classes != val_ds.classes:
        raise SystemExit("train/ and val/ must contain the same class folders.")

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_dl, val_dl, train_ds.classes


def build_model(num_classes: int, freeze_backbone: bool) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    total_loss, total = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
    return total_loss / total


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return correct / total


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device()

    train_dl, val_dl, classes = build_dataloaders(args.data_dir, args.batch_size, args.num_workers)
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Train images: {len(train_dl.dataset)} | Val images: {len(val_dl.dataset)}")
    print(f"Device: {device}")

    model = build_model(len(classes), args.freeze_backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    history, best_acc = [], -1.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_dl, criterion, optimizer, device)
        acc = evaluate(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": loss, "val_accuracy": acc})
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {loss:.4f} | val acc {acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(
                {"arch": MODEL_ARCH, "classes": classes, "model_state": model.state_dict()},
                args.output,
            )

    history_path = args.output.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2))
    print(f"Best val accuracy: {best_acc:.4f}")
    print(f"Checkpoint saved to {args.output}")
    print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()
