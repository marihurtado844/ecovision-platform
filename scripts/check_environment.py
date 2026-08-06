import platform
import sys

import torch
import torchvision
from PIL import Image


def get_device() -> str:
    """Return the best available device."""
    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def main() -> None:
    """Print information about the development environment."""
    print(f"Python version: {sys.version.split()[0]}")
    print(f"macOS version: {platform.mac_ver()[0]}")
    print(f"Machine architecture: {platform.machine()}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Torchvision version: {torchvision.__version__}")
    print(f"Pillow imported correctly: {Image is not None}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"Selected device: {get_device()}")


if __name__ == "__main__":
    main()