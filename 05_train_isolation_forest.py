import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, roc_auc_score
 
# ---- Settings ----
DATA_FOLDER = os.path.join("data", "processed")
RESULTS = os.path.join("data", "results", "isolation_forest")
 
N_TREES = 100                # standard default values for Isolation Forest
SAMPLES_PER_TREE = 256
MAIN_PERCENTILE = 99         # same as the autoencoder
SWEEP_PERCENTILES = [90, 95, 97, 98, 99, 99.5, 99.9]
SEED = 42
 
os.makedirs(RESULTS, exist_ok=True)
 
 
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
 
 
# ---- Load data ----
X_train = np.load(os.path.join(DATA_FOLDER, "X_train.npy")).astype(np.float32)
X_val = np.load(os.path.join(DATA_FOLDER, "X_val.npy")).astype(np.float32)
X_test = np.load(os.path.join(DATA_FOLDER, "X_test.npy")).astype(np.float32)
test_labels = pd.read_csv(os.path.join(DATA_FOLDER, "test_labels.csv"))
assert len(test_labels) == len(X_test)
 
y_test = test_labels["Is_Attack"].values.astype(int)
label_test = test_labels["Label"].values
 
# Same threshold half of validation as 03_train.py (same seed, same split)
rng = np.random.default_rng(SEED)
order = rng.permutation(len(X_val))
half = len(X_val) // 2
X_val_threshold = X_val[order[half:]]
 
print("Train:", X_train.shape, " Val-threshold:", X_val_threshold.shape, " Test:", X_test.shape)
 
# ---- Train on benign traffic only ----
print("Training Isolation Forest...")
model = IsolationForest(n_estimators=N_TREES, max_samples=SAMPLES_PER_TREE,
                        random_state=SEED, n_jobs=-1)
model.fit(X_train)
joblib.dump(model, os.path.join(RESULTS, "isolation_forest.joblib"))
 
# score_samples is higher for normal rows, so flip it: higher = more unusual
print("Scoring...")
val_score = -model.score_samples(X_val_threshold)
test_score = -model.score_samples(X_test)
np.save(os.path.join(RESULTS, "test_scores.npy"), test_score)
 
# ---- Main result at p99 ----
main_threshold = float(np.percentile(val_score, MAIN_PERCENTILE))
y_pred = (test_score > main_threshold).astype(int)
 
metrics = compute_metrics(y_test, y_pred)
metrics["threshold_percentile"] = MAIN_PERCENTILE
metrics["threshold"] = main_threshold
metrics["roc_auc"] = float(roc_auc_score(y_test, test_score))
 
print("\nMain result (p99):")
print(json.dumps(metrics, indent=2))
with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
 
# ---- Per-attack detection ----
attack_names = test_labels[test_labels["Is_Attack"] == 1]["Label"].value_counts().index.tolist()
 
rows = []
for name in attack_names:
    mask = label_test == name
    detected = int((test_score[mask] > main_threshold).sum())
    total = int(mask.sum())
    rows.append({"label": name, "rows": total, "detected": detected,
                 "missed": total - detected, "detection_rate": detected / total})
per_attack = pd.DataFrame(rows)
print("\nPer-attack detection (p99):")
print(per_attack.to_string(index=False))
per_attack.to_csv(os.path.join(RESULTS, "per_attack_detection.csv"), index=False)
 
# ---- Threshold sweep ----
sweep_rows = []
for p in SWEEP_PERCENTILES:
    thr = float(np.percentile(val_score, p))
    row = {"percentile": p, "threshold": thr}
    row.update(compute_metrics(y_test, (test_score > thr).astype(int)))
    sweep_rows.append(row)
 
sweep = pd.DataFrame(sweep_rows)
print("\nThreshold sweep:")
print(sweep[["percentile", "recall", "precision", "fpr", "f1", "accuracy"]].to_string(index=False))
sweep.to_csv(os.path.join(RESULTS, "threshold_sweep.csv"), index=False)
 
print("\nDone. Results saved to", RESULTS)