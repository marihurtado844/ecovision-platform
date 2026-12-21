"""Runtime configuration read from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Settings for the EcoVision API and scripts."""

    database_path: Path
    checkpoint_path: Path | None
    top_k: int


def get_settings() -> Settings:
    """Build the settings from environment variables.

    - ``ECOVISION_DB_PATH``: SQLite file for the prediction history
      (default ``data/predictions.db``).
    - ``ECOVISION_CHECKPOINT``: optional fine-tuned checkpoint created by
      ``scripts/train.py``. Without it the ImageNet model is used.
    - ``ECOVISION_TOP_K``: number of classes returned per prediction (default 3).
    """
    checkpoint = os.getenv("ECOVISION_CHECKPOINT")
    return Settings(
        database_path=Path(os.getenv("ECOVISION_DB_PATH", "data/predictions.db")),
        checkpoint_path=Path(checkpoint) if checkpoint else None,
        top_k=int(os.getenv("ECOVISION_TOP_K", "3")),
    )
