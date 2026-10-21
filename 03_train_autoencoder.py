import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score)

# ---- Settings ----
PROCESSED = os.path.join("data", "processed")
RESULTS = os.path.join("data", "results")
EPOCHS = 30
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
PATIENCE = 5                  # stop if validation loss does not improve for 5 epochs
THRESHOLD_PERCENTILE = 99     # 1% of benign validation traffic will be flagged
SEED = 42

os.makedirs(RESULTS, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---- Load data ----
X_train = np.load(os.path.join(PROCESSED, "X_train.npy")).astype(np.float32)
X_val = np.load(os.path.join(PROCESSED, "X_val.npy")).astype(np.float32)
X_test = np.load(os.path.join(PROCESSED, "X_test.npy")).astype(np.float32)

test_labels = pd.read_csv(os.path.join(PROCESSED, "test_labels.csv"))
print("test_labels.csv columns:", list(test_labels.columns))
print("Shapes:", X_train.shape, X_val.shape, X_test.shape)

assert len(test_labels) == len(X_test), "test_labels and X_test have different row counts"

# ---- Column names (confirmed from test_labels.csv) ----
BINARY_COL = "Is_Attack"
LABEL_COL = "Label"
y_test = test_labels[BINARY_COL].values.astype(int)


# ---- Model ----
class Autoencoder(nn.Module):
    def __init__(self, n_features):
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

    def forward(self, x):
        return self.decoder(self.encoder(x))


def reconstruction_error(model, X):
    """Mean squared error per row."""
    model.eval()
    errors = []
    loader = DataLoader(torch.from_numpy(X), batch_size=4096)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            err = ((model(batch) - batch) ** 2).mean(dim=1)
            errors.append(err.cpu().numpy())
    return np.concatenate(errors)


# ---- Train (benign traffic only) ----
model = Autoencoder(X_train.shape[1]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
loss_fn = nn.MSELoss()
train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train)),
                          batch_size=BATCH_SIZE, shuffle=True)

best_val_loss = float("inf")
best_state = None
bad_epochs = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    running = 0.0
    for (batch,) in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(batch), batch)
        loss.backward()
        optimizer.step()
        running += loss.item() * len(batch)
    train_loss = running / len(X_train)

    val_loss = float(reconstruction_error(model, X_val).mean())
    print(f"Epoch {epoch:2d}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

    if val_loss < best_val_loss - 1e-6:
        best_val_loss = val_loss
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("Early stopping: validation loss stopped improving.")
            break

model.load_state_dict(best_state)
torch.save(best_state, os.path.join(RESULTS, "autoencoder.pt"))

# ---- Choose threshold from benign validation data only ----
val_err = reconstruction_error(model, X_val)
threshold = float(np.percentile(val_err, THRESHOLD_PERCENTILE))
print(f"Threshold (p{THRESHOLD_PERCENTILE} of benign validation error): {threshold:.6f}")

# ---- Evaluate on test set ----
test_err = reconstruction_error(model, X_test)
y_pred = (test_err > threshold).astype(int)

metrics = {
    "threshold": threshold,
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1": float(f1_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, test_err)),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),  # [[TN, FP], [FN, TP]]
}
print(json.dumps(metrics, indent=2))

with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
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
per_attack.to_csv(os.path.join(RESULTS, "per_attack_detection.csv"))

print("\nDone. Results saved to", RESULTS)