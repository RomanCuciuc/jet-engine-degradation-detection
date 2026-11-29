#Model architecture and inference from saved, self-contained artifacts
from pathlib import Path

import numpy as np
import torch
from torch import nn
from xgboost import XGBClassifier

from preprocessing import window_features
from training_common import file_hash, read_json, validate_scores


class SensorLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, sequences):
        _, (hidden, _) = self.lstm(sequences)
        return self.output(hidden[-1]).squeeze(-1)


def lstm_scores(model, sequences, batch_size=128):
    if batch_size < 1 or len(sequences) == 0:
        raise ValueError("A positive batch size and nonempty inputs are required")
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = torch.as_tensor(sequences[start:start + batch_size], dtype=torch.float32)
            chunks.append(torch.sigmoid(model(batch)).cpu().numpy())
    return validate_scores(np.concatenate(chunks))


class SavedPredictor:
    #load weights, sensor representation and frozen thresholds together
    def __init__(self, artifact_dir):
        directory = Path(artifact_dir)
        self.metadata = read_json(directory / "metadata.json")

        if self.metadata["schema_version"] != 1:
            raise ValueError("Unsupported model artifact version")
        self.kind = self.metadata["model"]

        if self.kind not in ("xgboost", "lstm"):
            raise ValueError("Unknown model type")

        filename = "model.json" if self.kind == "xgboost" else "model.pt"
        if file_hash(directory / filename) != self.metadata["model_sha256"]:
            raise ValueError("Saved model checksum does not match metadata")

        self.preprocessing = self.metadata["provenance"]["preprocessing"]
        self.width = self.metadata["provenance"]["preparation"]["window"]

        if self.kind == "xgboost":
            self.model = XGBClassifier()
            self.model.load_model(directory / filename)
        else:
            self.model = SensorLSTM(**self.metadata["architecture"])
            state = torch.load(directory / filename, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval()

    def predict_inputs(self, inputs, batch_size=128):
        values = np.asarray(inputs, dtype=np.float32)
        sensors = len(self.preprocessing["sensors"])

        expected = (6 * sensors,) if self.kind == "xgboost" else (self.width, sensors)

        if values.ndim != len(expected) + 1 or values.shape[1:] != expected:
            raise ValueError(f"Expected model inputs with trailing shape {expected}")
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Expected nonempty finite model inputs")
        if self.kind == "xgboost":
            return validate_scores(self.model.predict_proba(values)[:, 1])
        return lstm_scores(self.model, values, batch_size)

    def predict_sensor_windows(self, readings, sensor_names, policy="baseline"):
        #Accept ordered retained sensor readings without target or engine metadata
        raw = np.asarray(readings, dtype=np.float64)

        if list(sensor_names) != self.preprocessing["sensors"]:
            raise ValueError("Sensor order must match the saved preprocessing metadata")
        if raw.ndim != 3 or raw.shape[1:] != (self.width, len(sensor_names)):
            raise ValueError("Expected sensor windows shaped [batch, window, sensors]")
        if not len(raw) or not np.isfinite(raw).all():
            raise ValueError("Sensor inputs must be nonempty and finite")

        if self.kind == "xgboost":
            inputs = window_features(raw)
        else:
            inputs = (raw - self.preprocessing["mean"]) / self.preprocessing["scale"]
        if policy not in self.metadata["thresholds"]:
            raise ValueError("Unknown saved threshold policy")

        scores = self.predict_inputs(inputs)
        threshold = self.metadata["thresholds"][policy]["threshold"]

        return {"scores": scores,
                "labels": (scores >= threshold).astype(np.int8),
                "threshold": threshold,
                "horizon": self.metadata["horizon"]}
