"""Shared test fixtures. Tests use a tiny fake model, so no weights are downloaded."""

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

import pytest

from app.model import Classifier

CLASSES = ["cardboard", "glass", "metal"]


class FixedModel(nn.Module):
    """Always returns the same logits, so the expected prediction is known."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(x.shape[0], -1)


@pytest.fixture
def fake_classifier() -> Classifier:
    return Classifier(
        model=FixedModel([0.1, 2.0, 0.5]),
        classes=CLASSES,
        transforms=transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()]),
        device=torch.device("cpu"),
        model_name="fake-model",
    )


@pytest.fixture
def sample_image() -> Image.Image:
    return Image.new("RGB", (64, 48), color=(120, 200, 80))
