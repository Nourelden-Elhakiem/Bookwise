"""Shared model and filesystem settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Dataset"
CACHE = ROOT / ".artifacts" / "index.zip"
REPORT = ROOT / "docs" / "evaluation.json"
ASSETS = ROOT / "assets"

SCHEMA = 2
POSITIVE = 7
MIN_LIKES = 2
MIN_READERS = 3
SHRINKAGE = 5
CF_WEIGHT = 0.80
MODES = ("Hybrid", "Collaborative", "Content", "Popularity")
