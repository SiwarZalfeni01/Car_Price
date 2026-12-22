"""Singleton wrapper around src.inference.PricePredictor."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from src.inference import PricePredictor

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def get_predictor() -> PricePredictor:
    return PricePredictor(os.environ.get("MODELS_DIR", ROOT / "models"), os.environ.get("DEVICE", "auto"))
