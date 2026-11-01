import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score)

# ---- Settings ----
PROCESSED = os.path.join("data", "processed")
RESULTS = os.path.join("data", "results")
N_TREES = 100
SAMPLES_PER_TREE = 256
THRESHOLD_PERCENTILE = 99     # same as the autoencoder: about 1% of normal traffic flagged
SEED = 42

os.makedirs(RESULTS, exist_ok=True)

# ---- Load data ----
X_train = np.load(os.path.join(PROCESSED, "X_train.npy")).astype(np.float32)
X_val = np.load(os.path.join(PROCESSED, "X_val.npy")).astype(np.float32)
X_test = np.load(os.path.join(PROCESSED, "X_test.npy")).astype(np.float32)

test_labels = pd.read_csv(os.path.join(PROCESSED, "test_labels.csv"))
assert len(test_labels) == len(X_test), "test_labels and X_test have different row counts"

BINARY_COL = "Is_Attack"
LABEL_COL = "Label"
y_test = test_labels[BINARY_COL].values.astype(int)

print("Shapes:", X_train.shape, X_val.shape, X_test.shape)

# ---- Train on benign traffic only ----
print("Training Isolation Forest...")
model = IsolationForest(
    n_estimators=N_TREES,
    max_samples=SAMPLES_PER_TREE,
    random_state=SEED,
    n_jobs=-1,
)
model.fit(X_train)
joblib.dump(model, os.path.join(RESULTS, "isolation_forest.joblib"))

# score_samples gives higher values for normal rows.
# Flip the sign so that higher means more unusual.
val_score = -model.score_samples(X_val)
test_score = -model.score_samples(X_test)

# ---- Threshold from benign validation data only ----
threshold = float(np.percentile(val_score, THRESHOLD_PERCENTILE))
print(f"Threshold (p{THRESHOLD_PERCENTILE} of benign validation score): {threshold:.6f}")

y_pred = (test_score > threshold).astype(int)

metrics = {
    "threshold": threshold,
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1": float(f1_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, test_score)),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),  # [[TN, FP], [FN, TP]]
}
print(json.dumps(metrics, indent=2))

with open(os.path.join(RESULTS, "isolation_forest_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

# ---- Detection rate per attack type ----
per_row = pd.DataFrame({
    "label": test_labels[LABEL_COL].values,
    "detected": y_pred,
    "is_attack": y_test,
})
per_attack = (per_row[per_row["is_attack"] == 1]
              .groupby("label")["detected"]
              .agg(rows="count", detection_rate="mean")
              .sort_values("rows", ascending=False))
print("\nDetection rate per attack type:")
print(per_attack.to_string())
per_attack.to_csv(os.path.join(RESULTS, "isolation_forest_per_attack.csv"))

print("\nDone. Results saved to", RESULTS)