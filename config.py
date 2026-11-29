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

# Starting parameters are selected using training and validation data only.
MODELS_DIR = ROOT / "models"
TRAINING_DEFAULTS = {
    "seed": 42, "threads": 2, "fpr_budget": 0.05, "patience": 10,
    "class_weight": "none",
}
XGBOOST_DEFAULTS = {"estimators": 300, "max_depth": 3, "learning_rate": 0.05}
LSTM_DEFAULTS = {
    "epochs": 50, "batch_size": 128, "hidden_size": 32,
    "learning_rate": 0.001, "min_delta": 0.0,
}
