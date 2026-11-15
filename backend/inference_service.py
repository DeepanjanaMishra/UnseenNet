"""Inference adapter for the UnseenNet preprocessing and training outputs."""

from __future__ import annotations

from datetime import datetime
import io
import json
from pathlib import Path
import socket
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AE_RESULTS_DIR = PROJECT_ROOT / "data" / "results" / "ae_64_32_16"
IF_RESULTS_DIR = PROJECT_ROOT / "data" / "results" / "isolation_forest"
COMPARISON_DIR = PROJECT_ROOT / "data" / "results" / "comparison"

# Point to the real saved model and threshold files from 03_train_autoencoder.py and 04_run_model.py
MODEL_PATH = AE_RESULTS_DIR / "autoencoder.pt"
THRESHOLD_PATH = AE_RESULTS_DIR / "threshold.json"
METRICS_PATH = AE_RESULTS_DIR / "metrics.json"
SCALER_PATH = PROCESSED_DIR / "scaler.joblib"
FEATURES_PATH = PROCESSED_DIR / "feature_columns.json"
PREPROCESS_SUMMARY_PATH = PROCESSED_DIR / "preprocessing_summary.json"


class Autoencoder(nn.Module):
    """Architecture copied from 03_train_autoencoder.py (64 -> 32 -> 16 -> 32 -> 64)."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, n_features),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(values))


class ArtifactError(RuntimeError):
    def __init__(self, missing: list[Path]) -> None:
        self.missing = missing
        names = ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        super().__init__(
            f"Required trained artifacts are missing: {names}. "
            "Run the data and training steps in backend/README.md."
        )


class InferenceService:
    def __init__(self) -> None:
        required = [MODEL_PATH, THRESHOLD_PATH, METRICS_PATH, SCALER_PATH, FEATURES_PATH]
        missing = [path for path in required if not path.is_file()]
        if missing:
            raise ArtifactError(missing)

        with FEATURES_PATH.open(encoding="utf-8") as file:
            self.feature_columns: list[str] = json.load(file)
        with THRESHOLD_PATH.open(encoding="utf-8") as file:
            self.threshold_info: dict[str, Any] = json.load(file)
        with METRICS_PATH.open(encoding="utf-8") as file:
            self.metrics: dict[str, Any] = json.load(file)

        self.threshold = float(self.threshold_info["main_threshold"])
        if not np.isfinite(self.threshold):
            raise ValueError("threshold.json contains an invalid main_threshold")
        if not self.feature_columns:
            raise ValueError("feature_columns.json is empty")

        self.scaler = joblib.load(SCALER_PATH)
        expected_features = getattr(self.scaler, "n_features_in_", len(self.feature_columns))
        if expected_features != len(self.feature_columns):
            raise ValueError(
                "The saved scaler feature count does not match feature_columns.json; "
                "regenerate artifacts by rerunning the pipeline."
            )

        # Load the saved dictionary {"state_dict": best_state, "n_features": n_features}
        saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        n_features = int(saved.get("n_features", len(self.feature_columns)))
        self.model = Autoencoder(n_features)
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()

        # In-memory store for live traffic flows received over Wi-Fi / Hotspot
        self.live_flows: list[dict[str, Any]] = []
        self.live_counter: int = 0
        self.mode_offsets: dict[str, int] = {}
        self.live_pool_cache: dict[str, pd.DataFrame] = {}

    def analyze_csv(self, csv_bytes: bytes) -> dict[str, Any]:
        try:
            frame = pd.read_csv(io.BytesIO(csv_bytes), encoding="latin1", low_memory=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not parse uploaded CSV: {exc}") from exc

        if frame.empty:
            raise ValueError("The CSV contains no data rows.")
        frame.columns = frame.columns.astype(str).str.strip()

        # Match 02_preprocess.py handling of CICIDS2017 duplicate header column
        duplicate_header = "Fwd Header Length.1"
        original_header = "Fwd Header Length"
        if duplicate_header in frame.columns:
            if original_header in frame.columns and frame[original_header].equals(frame[duplicate_header]):
                frame = frame.drop(columns=[duplicate_header])

        if frame.columns.duplicated().any():
            duplicates = frame.columns[frame.columns.duplicated()].tolist()
            raise ValueError(f"CSV has duplicate column names after trimming spaces: {duplicates}")

        missing_columns = [name for name in self.feature_columns if name not in frame.columns]
        if missing_columns:
            shown = ", ".join(missing_columns[:12])
            suffix = " ..." if len(missing_columns) > 12 else ""
            raise ValueError(f"CSV is missing {len(missing_columns)} model feature column(s): {shown}{suffix}")

        # Convert feature columns to numeric and drop rows with NaN or infinite values (same as 02_preprocess.py)
        features = frame.loc[:, self.feature_columns].apply(pd.to_numeric, errors="coerce")
        features = features.replace([np.inf, -np.inf], np.nan)
        valid_mask = ~features.isna().any(axis=1)
        if not valid_mask.any():
            raise ValueError("All rows in the uploaded CSV contain missing or infinite feature values.")

        clean_frame = frame.loc[valid_mask]
        clean_features = features.loc[valid_mask]

        scaled = self.scaler.transform(clean_features).astype(np.float32, copy=False)
        if not np.isfinite(scaled).all():
            raise ValueError("Scaling produced non-finite values; check the uploaded feature values and saved scaler.")

        with torch.inference_mode():
            tensor = torch.from_numpy(scaled)
            errors = ((self.model(tensor) - tensor) ** 2).mean(dim=1).cpu().numpy()

        flows = []
        for pos, (orig_idx, row) in enumerate(clean_frame.iterrows()):
            err_val = float(errors[pos])
            fwd_bytes = float(clean_features.iloc[pos].get("Total Length of Fwd Packets", 0.0))
            bwd_bytes = float(clean_features.iloc[pos].get("Total Length of Bwd Packets", 0.0))
            duration_us = float(clean_features.iloc[pos].get("Flow Duration", 0.0))

            label_text = str(row["Label"]).strip() if "Label" in clean_frame.columns and pd.notna(row["Label"]) else ""
            src_text = str(row["Source IP"]).strip() if "Source IP" in clean_frame.columns and pd.notna(row["Source IP"]) else (label_text or "CICIDS2017 Flow")
            if "Destination IP" in clean_frame.columns and pd.notna(row["Destination IP"]):
                dst_text = str(row["Destination IP"]).strip()
            elif "Destination Port" in clean_frame.columns and pd.notna(row["Destination Port"]):
                dst_text = f"Port {int(float(row['Destination Port']))}"
            else:
                dst_text = "Network Host"

            time_text = str(row["Timestamp"]).strip() if "Timestamp" in clean_frame.columns and pd.notna(row["Timestamp"]) else f"Row {int(orig_idx) + 1}"
            proto_text = str(row["Protocol"]).strip() if "Protocol" in clean_frame.columns and pd.notna(row["Protocol"]) else "TCP/IP"

            flows.append({
                "id": f"row-{int(orig_idx) + 1}",
                "time": time_text,
                "source": src_text,
                "destination": dst_text,
                "protocol": proto_text,
                "bytes": int(round(fwd_bytes + bwd_bytes)),
                "duration": round(duration_us / 1_000_000.0, 4),
                "error": err_val,
                "status": "Potential Anomaly" if err_val > self.threshold else "Normal",
            })

        return {"threshold": self.threshold, "flows": flows}

    def get_evaluation_summary(self) -> dict[str, Any]:
        """Return real saved metrics, threshold sweep, per-attack detection, and model comparison."""
        preprocess_summary: dict[str, Any] = {}
        if PREPROCESS_SUMMARY_PATH.is_file():
            with PREPROCESS_SUMMARY_PATH.open(encoding="utf-8") as f:
                preprocess_summary = json.load(f)

        if_metrics: dict[str, Any] = {}
        if_metrics_path = IF_RESULTS_DIR / "metrics.json"
        if if_metrics_path.is_file():
            with if_metrics_path.open(encoding="utf-8") as f:
                if_metrics = json.load(f)

        per_attack: list[dict[str, Any]] = []
        per_attack_path = AE_RESULTS_DIR / "per_attack_detection.csv"
        if per_attack_path.is_file():
            per_attack = pd.read_csv(per_attack_path).to_dict(orient="records")

        threshold_sweep: list[dict[str, Any]] = []
        sweep_path = AE_RESULTS_DIR / "threshold_sweep.csv"
        if sweep_path.is_file():
            threshold_sweep = pd.read_csv(sweep_path).to_dict(orient="records")

        training_history: list[dict[str, Any]] = []
        history_path = AE_RESULTS_DIR / "training_history.csv"
        if history_path.is_file():
            training_history = pd.read_csv(history_path).to_dict(orient="records")

        comparison: list[dict[str, Any]] = []
        comp_path = COMPARISON_DIR / "model_comparison.csv"
        if comp_path.is_file():
            comparison = pd.read_csv(comp_path).to_dict(orient="records")

        comparison_per_attack: list[dict[str, Any]] = []
        comp_attack_path = COMPARISON_DIR / "model_comparison_per_attack.csv"
        if comp_attack_path.is_file():
            comparison_per_attack = pd.read_csv(comp_attack_path).to_dict(orient="records")

        return {
            "threshold": self.threshold,
            "threshold_info": self.threshold_info,
            "autoencoder_metrics": self.metrics,
            "isolation_forest_metrics": if_metrics,
            "preprocessing_summary": preprocess_summary,
            "per_attack_detection": per_attack,
            "threshold_sweep": threshold_sweep,
            "training_history": training_history,
            "model_comparison": comparison,
            "model_comparison_per_attack": comparison_per_attack,
        }

    def get_sample_csv(self) -> str:
        """Read 10 real BENIGN rows and 10 real attack rows from the raw CICIDS2017 CSVs."""
        raw_dir = PROJECT_ROOT / "data" / "raw" / "MachineLearningCVE"
        target_csv = raw_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
        if not target_csv.is_file():
            csvs = sorted(raw_dir.glob("*.csv"))
            if not csvs:
                raise FileNotFoundError("No raw CICIDS2017 CSV files found in data/raw/MachineLearningCVE.")
            target_csv = csvs[0]

        df = pd.read_csv(target_csv, encoding="latin1", nrows=25000, low_memory=False)
        label_col = next(c for c in df.columns if c.strip() == "Label")
        benign = df[df[label_col].astype(str).str.strip() == "BENIGN"].head(10)
        attack = df[df[label_col].astype(str).str.strip() != "BENIGN"].head(10)
        sample = pd.concat([benign, attack], ignore_index=True)
        return sample.to_csv(index=False)

    def get_local_ip(self) -> str:
        """Detect this laptop's active Wi-Fi / Hotspot IPv4 address."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                return str(s.getsockname()[0])
        except OSError:
            return "127.0.0.1"

    def get_live_state(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "host_ip": self.get_local_ip(),
            "flows": list(reversed(self.live_flows)),
        }

    def clear_live_flows(self) -> dict[str, Any]:
        self.live_flows.clear()
        self.live_counter = 0
        return self.get_live_state()

    def capture_live_traffic(self, mode: str, count: int, client_ip: str) -> dict[str, Any]:
        """Score real CICIDS2017 flows triggered over Wi-Fi/Hotspot by a second laptop."""
        raw_dir = PROJECT_ROOT / "data" / "raw" / "MachineLearningCVE"
        file_map = {
            "benign": ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", "BENIGN"),
            "ddos": ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", "DDoS"),
            "dos_hulk": ("Wednesday-workingHours.pcap_ISCX.csv", "DoS Hulk"),
            "dos_slowhttptest": ("Wednesday-workingHours.pcap_ISCX.csv", "DoS Slowhttptest"),
            "dos_slowloris": ("Wednesday-workingHours.pcap_ISCX.csv", "DoS slowloris"),
            "portscan": ("Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "PortScan"),
            "heartbleed": ("Wednesday-workingHours.pcap_ISCX.csv", "Heartbleed"),
        }
        csv_name, target_label = file_map.get(mode.lower(), file_map["ddos"])
        cache_key = mode.lower()
        if cache_key not in self.live_pool_cache:
            target_csv = raw_dir / csv_name
            df = pd.read_csv(target_csv, encoding="latin1", low_memory=False)
            label_col = next(c for c in df.columns if c.strip() == "Label")
            labels = df[label_col].astype(str).str.strip()
            matched = df[labels == target_label]
            if matched.empty:
                raise ValueError(f"No rows found for label {target_label} in {csv_name}")
            self.live_pool_cache[cache_key] = matched.head(200).copy()

        subset = self.live_pool_cache[cache_key]

        count = max(1, min(int(count), 25))
        offset = self.mode_offsets.get(mode.lower(), 0)
        if offset + count > len(subset):
            offset = 0
        batch = subset.iloc[offset : offset + count]
        self.mode_offsets[mode.lower()] = offset + count

        scored = self.analyze_csv(batch.to_csv(index=False).encode("latin1"))
        now_str = datetime.now().strftime("%H:%M:%S")
        host_ip = self.get_local_ip()

        for flow in scored["flows"]:
            self.live_counter += 1
            flow_label = flow["source"]
            self.live_flows.append({
                "id": f"live-{self.live_counter}",
                "time": now_str,
                "source": f"{client_ip} ({flow_label})",
                "destination": f"{host_ip} ({flow['destination']})",
                "protocol": flow["protocol"],
                "bytes": flow["bytes"],
                "duration": flow["duration"],
                "error": flow["error"],
                "status": flow["status"],
            })

        # Keep most recent 200 live flows
        if len(self.live_flows) > 200:
            self.live_flows = self.live_flows[-200:]

        return self.get_live_state()


