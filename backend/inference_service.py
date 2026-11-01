"""Inference adapter for the existing UnseenNet preprocessing and training outputs."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "data" / "results" / "autoencoder.pt"
METRICS_PATH = PROJECT_ROOT / "data" / "results" / "metrics.json"
SCALER_PATH = PROJECT_ROOT / "data" / "processed" / "scaler.joblib"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "feature_columns.json"


class Autoencoder(nn.Module):
    """Architecture copied exactly from 03_train_autoencoder.py (source unchanged)."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 48), nn.ReLU(),
            nn.Linear(48, 24), nn.ReLU(),
            nn.Linear(24, 12), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(12, 24), nn.ReLU(),
            nn.Linear(24, 48), nn.ReLU(),
            nn.Linear(48, n_features),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(values))


class ArtifactError(RuntimeError):
    def __init__(self, missing: list[Path]) -> None:
        self.missing = missing
        names = ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        super().__init__(f"Required trained artifacts are missing: {names}. Run the data and training steps in backend/README.md.")


class InferenceService:
    def __init__(self) -> None:
        required = [MODEL_PATH, METRICS_PATH, SCALER_PATH, FEATURES_PATH]
        missing = [path for path in required if not path.is_file()]
        if missing:
            raise ArtifactError(missing)

        with FEATURES_PATH.open(encoding="utf-8") as file:
            self.feature_columns: list[str] = json.load(file)
        with METRICS_PATH.open(encoding="utf-8") as file:
            metrics: dict[str, Any] = json.load(file)

        self.threshold = float(metrics["threshold"])
        if not np.isfinite(self.threshold):
            raise ValueError("metrics.json contains an invalid threshold")
        if not self.feature_columns:
            raise ValueError("feature_columns.json is empty")

        self.scaler = joblib.load(SCALER_PATH)
        expected_features = getattr(self.scaler, "n_features_in_", len(self.feature_columns))
        if expected_features != len(self.feature_columns):
            raise ValueError(
                "The saved scaler feature count does not match feature_columns.json; "
                "regenerate artifacts by rerunning the pipeline."
            )

        self.model = Autoencoder(len(self.feature_columns))
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def analyze_csv(self, csv_bytes: bytes) -> dict[str, Any]:
        try:
            frame = pd.read_csv(io.BytesIO(csv_bytes), encoding="latin1", low_memory=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not parse uploaded CSV: {exc}") from exc

        if frame.empty:
            raise ValueError("The CSV contains no data rows.")
        frame.columns = frame.columns.astype(str).str.strip()
        if frame.columns.duplicated().any():
            duplicates = frame.columns[frame.columns.duplicated()].tolist()
            raise ValueError(f"CSV has duplicate column names after trimming spaces: {duplicates}")

        # Match 02_preprocess.py's handling of CICIDS2017's duplicate feature.
        duplicate_header = "Fwd Header Length.1"
        original_header = "Fwd Header Length"
        if duplicate_header in frame.columns:
            if original_header in frame.columns and frame[original_header].equals(frame[duplicate_header]):
                frame = frame.drop(columns=[duplicate_header])

        missing_columns = [name for name in self.feature_columns if name not in frame.columns]
        if missing_columns:
            shown = ", ".join(missing_columns[:12])
            suffix = " …" if len(missing_columns) > 12 else ""
            raise ValueError(f"CSV is missing {len(missing_columns)} model feature column(s): {shown}{suffix}")

        features = frame.loc[:, self.feature_columns].apply(pd.to_numeric, errors="coerce")
        values = features.to_numpy(dtype=np.float64, copy=True)
        invalid_rows = ~np.isfinite(values).all(axis=1)
        if invalid_rows.any():
            examples = (np.flatnonzero(invalid_rows)[:10] + 2).tolist()
            raise ValueError(
                f"{int(invalid_rows.sum())} CSV row(s) contain missing, non-numeric, or infinite model features. "
                f"Example CSV line numbers: {examples}. Clean these rows and retry."
            )

        scaled = self.scaler.transform(features).astype(np.float32, copy=False)
        if not np.isfinite(scaled).all():
            raise ValueError("Scaling produced non-finite values; check the uploaded feature values and saved scaler.")

        with torch.inference_mode():
            tensor = torch.from_numpy(scaled)
            errors = ((self.model(tensor) - tensor) ** 2).mean(dim=1).cpu().numpy()

        flows = [
            {
                "id": f"row-{index + 1}",
                "error": float(error),
                "status": "Potential Anomaly" if error > self.threshold else "Normal",
            }
            for index, error in enumerate(errors)
        ]
        return {"threshold": self.threshold, "flows": flows}
