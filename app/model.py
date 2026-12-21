"""Image classification model: loading and inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

MODEL_ARCH = "resnet18"


def get_device() -> torch.device:
    """Return the best available device (Apple MPS, CUDA or CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def default_transforms() -> Callable[[Image.Image], torch.Tensor]:
    """Preprocessing used by the ImageNet ResNet18 weights (resize, crop, normalise)."""
    return ResNet18_Weights.DEFAULT.transforms()


def build_resnet18(num_classes: int) -> nn.Module:
    """ResNet18 with a new final layer for ``num_classes`` classes, no weights loaded."""
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@dataclass
class Prediction:
    """One class and its probability."""

    label: str
    confidence: float


class Classifier:
    """Wraps a model, its preprocessing and its class names."""

    def __init__(
        self,
        model: nn.Module,
        classes: list[str],
        transforms: Callable[[Image.Image], torch.Tensor],
        device: torch.device,
        model_name: str,
    ) -> None:
        self.model = model.to(device).eval()
        self.classes = classes
        self.transforms = transforms
        self.device = device
        self.model_name = model_name

    @classmethod
    def pretrained_imagenet(cls, device: torch.device | None = None) -> "Classifier":
        """Classifier with the 1000 ImageNet classes (not waste-specific)."""
        weights = ResNet18_Weights.DEFAULT
        return cls(
            model=resnet18(weights=weights),
            classes=list(weights.meta["categories"]),
            transforms=weights.transforms(),
            device=device or get_device(),
            model_name=f"{MODEL_ARCH}-imagenet",
        )

    @classmethod
    def from_checkpoint(cls, path: Path, device: torch.device | None = None) -> "Classifier":
        """Classifier from a checkpoint saved by ``scripts/train.py``."""
        device = device or get_device()
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint.get("arch") != MODEL_ARCH:
            raise ValueError(f"Unsupported architecture in checkpoint: {checkpoint.get('arch')}")
        classes = list(checkpoint["classes"])
        model = build_resnet18(len(classes))
        model.load_state_dict(checkpoint["model_state"])
        return cls(
            model=model,
            classes=classes,
            transforms=default_transforms(),
            device=device,
            model_name=f"{MODEL_ARCH}-{path.stem}",
        )

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> list[Prediction]:
        """Return the ``top_k`` most likely classes for an image."""
        tensor = self.transforms(image.convert("RGB")).unsqueeze(0).to(self.device)
        probabilities = torch.softmax(self.model(tensor)[0], dim=0)
        k = min(top_k, len(self.classes))
        values, indices = torch.topk(probabilities, k)
        return [
            Prediction(label=self.classes[i], confidence=float(v))
            for v, i in zip(values.tolist(), indices.tolist())
        ]


def load_classifier(checkpoint_path: Path | None = None) -> Classifier:
    """Load the fine-tuned checkpoint if given, otherwise the ImageNet model."""
    if checkpoint_path is not None:
        return Classifier.from_checkpoint(checkpoint_path)
    return Classifier.pretrained_imagenet()
