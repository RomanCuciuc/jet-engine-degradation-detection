"""Shared FD001 experiment configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Dataset" / "CMAPSSData"
RESULTS_DIR = ROOT / "results"
HORIZONS = (20, 30, 50)
WINDOW = 20
SEED = 42
TRAIN_ENGINES = 70
VALIDATION_ENGINES = 15
COLUMNS = ["engine_id", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [
    f"sensor_{i}" for i in range(1, 22)
]
FEATURES = ("mean", "std", "min", "max", "trend", "rate")
