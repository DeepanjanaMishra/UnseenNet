#UnseenNet - Step 4: load the saved model and test it (no training)
# Safe to run as many times as you want, e.g. in front of the teacher.
 
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
 
 
# ---- Model: must be identical to the one in 03_train.py ----
class Autoencoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, n_features),  # linear output
        )
 
    def forward(self, x):
        return self.decoder(self.encoder(x))
 
 
def reconstruction_error(model, X, device):
    # MSE per row
    model.eval()
    errors = []
    loader = DataLoader(torch.from_numpy(X), batch_size=4096)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            errors.append(((model(batch) - batch) ** 2).mean(dim=1).cpu().numpy())
    return np.concatenate(errors)
 
 
# ---- Settings ----
DATA_FOLDER = os.path.join("data", "processed")
RESULTS = os.path.join("data", "results", "ae_64_32_16")
MODEL_FILE = os.path.join(RESULTS, "autoencoder.pt")
THRESHOLD_FILE = os.path.join(RESULTS, "threshold.json")
 
if not os.path.exists(MODEL_FILE) or not os.path.exists(THRESHOLD_FILE):
    raise FileNotFoundError("Trained model not found. Run 03_train.py first.")
 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
 
 
def compute_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fp / (fp + tn)),
    }
 
 
# ---- Load saved model and threshold ----
saved = torch.load(MODEL_FILE, map_location=device)
model = Autoencoder(saved["n_features"]).to(device)
model.load_state_dict(saved["state_dict"])
model.eval()
 
with open(THRESHOLD_FILE) as f:
    threshold_info = json.load(f)
main_threshold = threshold_info["main_threshold"]
print(f"Loaded model and threshold (p{threshold_info['main_percentile']}): {main_threshold:.6f}")
 
# ---- Load test data ----
X_test = np.load(os.path.join(DATA_FOLDER, "X_test.npy")).astype(np.float32)
test_labels = pd.read_csv(os.path.join(DATA_FOLDER, "test_labels.csv"))
assert len(test_labels) == len(X_test)
 
y_test = test_labels["Is_Attack"].values.astype(int)
label_test = test_labels["Label"].values
print("Test set:", X_test.shape)
 
# ---- Reconstruction errors on test set ----
test_err = reconstruction_error(model, X_test, device)
np.save(os.path.join(RESULTS, "test_errors.npy"), test_err)
 
# ---- Main result ----
y_pred = (test_err > main_threshold).astype(int)
metrics = compute_metrics(y_test, y_pred)
metrics["threshold_percentile"] = threshold_info["main_percentile"]
metrics["threshold"] = main_threshold
metrics["roc_auc"] = float(roc_auc_score(y_test, test_err))
 
print("\nMain result:")
print(json.dumps(metrics, indent=2))
with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
 
# ---- Per-attack detection ----
attack_names = test_labels[test_labels["Is_Attack"] == 1]["Label"].value_counts().index.tolist()
 
rows = []
for name in attack_names:
    mask = label_test == name
    detected = int((test_err[mask] > main_threshold).sum())
    total = int(mask.sum())
    rows.append({"label": name, "rows": total, "detected": detected,
                 "missed": total - detected, "detection_rate": detected / total})
per_attack = pd.DataFrame(rows)
print("\nPer-attack detection:")
print(per_attack.to_string(index=False))
per_attack.to_csv(os.path.join(RESULTS, "per_attack_detection.csv"), index=False)
 
# ---- Threshold sweep (analysis only, do not pick the best one on test) ----
sweep_rows = []
per_attack_sweep = pd.DataFrame({"label": attack_names})
 
for p, thr in threshold_info["sweep"].items():
    pred = (test_err > thr).astype(int)
    row = {"percentile": float(p), "threshold": thr}
    row.update(compute_metrics(y_test, pred))
    sweep_rows.append(row)
    per_attack_sweep[f"p{p}"] = [float((test_err[label_test == n] > thr).mean())
                                 for n in attack_names]
 
sweep = pd.DataFrame(sweep_rows)
print("\nThreshold sweep:")
print(sweep[["percentile", "recall", "precision", "fpr", "f1", "accuracy"]].to_string(index=False))
sweep.to_csv(os.path.join(RESULTS, "threshold_sweep.csv"), index=False)
per_attack_sweep.to_csv(os.path.join(RESULTS, "per_attack_threshold_sweep.csv"), index=False)
 
# ---- Plot: error per traffic type ----
groups = ["BENIGN"] + attack_names
data_to_plot = [np.clip(test_err[label_test == g], 1e-12, None) for g in groups]
 
plt.figure(figsize=(12, 6))
plt.boxplot(data_to_plot, whis=[1, 99], showfliers=False)
plt.xticks(range(1, len(groups) + 1), groups, rotation=60, ha="right")
plt.yscale("log")
plt.axhline(main_threshold, color="red", linestyle="--", label="Main threshold")
plt.ylabel("Reconstruction error (log scale)")
plt.title("Test reconstruction error by traffic type")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "error_by_label.png"), dpi=150)
plt.close()
 
# ---- Plot: ROC curve ----
fpr_curve, tpr_curve, _ = roc_curve(y_test, test_err)
plt.figure(figsize=(6, 6))
plt.plot(fpr_curve, tpr_curve, label=f"Autoencoder (AUC = {metrics['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "roc_curve.png"), dpi=150)
plt.close()
 
print("\nTesting done. Results saved to", RESULTS)
 