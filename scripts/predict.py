"""Classify one image from the command line.

Examples:
    python -m scripts.predict sample_images/bottle.jpg
    python -m scripts.predict photo.jpg --checkpoint models/waste_resnet18.pt --top-k 5
"""

import argparse
from pathlib import Path

from PIL import Image

from app.model import load_classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify an image with EcoVision.")
    parser.add_argument("image", type=Path, help="Path to the image file")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Fine-tuned checkpoint from scripts/train.py (default: ImageNet model)",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of classes to show")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")

    classifier = load_classifier(args.checkpoint)
    predictions = classifier.predict(Image.open(args.image), top_k=args.top_k)

    print(f"Image:  {args.image.name}")
    print(f"Model:  {classifier.model_name}")
    print(f"Device: {classifier.device}")
    for rank, prediction in enumerate(predictions, start=1):
        print(f"{rank}. {prediction.label:<25} {prediction.confidence * 100:6.2f}%")


if __name__ == "__main__":
    main()
