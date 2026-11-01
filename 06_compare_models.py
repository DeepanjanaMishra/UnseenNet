# UnseenNet - Step 6: compare the autoencoder with the Isolation Forest baseline
# Only reads saved results. Nothing is trained here.
# Run after 03_train.py, 04_test.py and 05_isolation_forest.py.

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

# ---- Settings ----
DATA_FOLDER = os.path.join("data", "processed")
AE_FOLDER = os.path.join("data", "results", "ae_64_32_16")
IF_FOLDER = os.path.join("data", "results", "isolation_forest")
RESULTS = os.path.join("data", "results", "comparison")

os.makedirs(RESULTS, exist_ok=True)

for path in [os.path.join(AE_FOLDER, "test_errors.npy"),
             os.path.join(IF_FOLDER, "test_scores.npy")]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run 04_test.py and 05_isolation_forest.py first.")

# ---- Load saved results ----
with open(os.path.join(AE_FOLDER, "metrics.json")) as f:
    ae_metrics = json.load(f)
with open(os.path.join(IF_FOLDER, "metrics.json")) as f:
    if_metrics = json.load(f)

ae_attack = pd.read_csv(os.path.join(AE_FOLDER, "per_attack_detection.csv"))
if_attack = pd.read_csv(os.path.join(IF_FOLDER, "per_attack_detection.csv"))

ae_scores = np.load(os.path.join(AE_FOLDER, "test_errors.npy"))
if_scores = np.load(os.path.join(IF_FOLDER, "test_scores.npy"))
y_test = pd.read_csv(os.path.join(DATA_FOLDER, "test_labels.csv"))["Is_Attack"].values

# ---- Overall comparison (both at p99 of benign validation) ----
columns = ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "TP", "FP", "FN", "TN"]
comparison = pd.DataFrame([
    {"model": "Autoencoder (64-32-16)", **{c: ae_metrics[c] for c in columns}},
    {"model": "Isolation Forest", **{c: if_metrics[c] for c in columns}},
])
print("Overall comparison (p99 threshold, full test set):")
print(comparison.to_string(index=False))
comparison.to_csv(os.path.join(RESULTS, "model_comparison.csv"), index=False)

# ---- Per-attack comparison ----
per_attack = pd.merge(
    ae_attack[["label", "rows", "detection_rate"]].rename(columns={"detection_rate": "autoencoder"}),
    if_attack[["label", "detection_rate"]].rename(columns={"detection_rate": "isolation_forest"}),
    on="label",
)
per_attack = per_attack.sort_values("rows", ascending=False)
print("\nDetection rate per attack type:")
print(per_attack.to_string(index=False))
per_attack.to_csv(os.path.join(RESULTS, "model_comparison_per_attack.csv"), index=False)

# ---- Plot: ROC curves of both models ----
plt.figure(figsize=(6, 6))
for name, scores, auc in [("Autoencoder", ae_scores, ae_metrics["roc_auc"]),
                          ("Isolation Forest", if_scores, if_metrics["roc_auc"])]:
    fpr, tpr, _ = roc_curve(y_test, scores)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC curve comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "roc_comparison.png"), dpi=150)
plt.close()

# ---- Plot: per-attack detection side by side ----
x = np.arange(len(per_attack))
plt.figure(figsize=(12, 6))
plt.bar(x - 0.2, per_attack["autoencoder"], width=0.4, label="Autoencoder")
plt.bar(x + 0.2, per_attack["isolation_forest"], width=0.4, label="Isolation Forest")
plt.xticks(x, per_attack["label"], rotation=60, ha="right")
plt.ylabel("Detection rate")
plt.ylim(0, 1)
plt.title("Detection rate per attack type (p99 threshold)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "per_attack_comparison.png"), dpi=150)
plt.close()

print("\nDone. Results saved to", RESULTS)
