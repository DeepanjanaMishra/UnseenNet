# import os
# import time
# import json
# import numpy as np
# import pandas as pd
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import torch
# import torch.nn as nn
# from torch.utils.data import TensorDataset, DataLoader
 
 
# # ---- Model: 64 -> 32 -> 16 (bottleneck) -> 32 -> 64 ----
# # Keep this identical to the copy in 04_test.py
# class Autoencoder(nn.Module):
#     def __init__(self, n_features):
#         super().__init__()
#         self.encoder = nn.Sequential(
#             nn.Linear(n_features, 64), nn.ReLU(),
#             nn.Linear(64, 32), nn.ReLU(),
#             nn.Linear(32, 16), nn.ReLU(),
#         )
#         self.decoder = nn.Sequential(
#             nn.Linear(16, 32), nn.ReLU(),
#             nn.Linear(32, 64), nn.ReLU(),
#             nn.Linear(64, n_features),  # linear output
#         )
 
#     def forward(self, x):
#         return self.decoder(self.encoder(x))
 
 
# def reconstruction_error(model, X, device):
#     # MSE per row
#     model.eval()
#     errors = []
#     loader = DataLoader(torch.from_numpy(X), batch_size=4096)
#     with torch.no_grad():
#         for batch in loader:
#             batch = batch.to(device)
#             errors.append(((model(batch) - batch) ** 2).mean(dim=1).cpu().numpy())
#     return np.concatenate(errors)
 
 
# # ---- Settings ----
# DATA_FOLDER = os.path.join("data", "processed")
# RESULTS = os.path.join("data", "results", "ae_64_32_16_v2")   # separate folder, old model is kept
 
# MAX_EPOCHS = 100
# BATCH_SIZE = 1024
# LEARNING_RATE = 1e-3
# EARLY_STOP_PATIENCE = 10
# MIN_IMPROVEMENT = 0.01       # val loss must drop by at least 1% to count as progress
# LR_PATIENCE = 3              # halve learning rate after 3 epochs without improvement
# MAIN_PERCENTILE = 99         # main threshold, fixed in advance
# SWEEP_PERCENTILES = [90, 95, 97, 98, 99, 99.5, 99.9]
# SEED = 42
 
# os.makedirs(RESULTS, exist_ok=True)
# torch.manual_seed(SEED)
# np.random.seed(SEED)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Using device:", device)
 
# # ---- Load benign data only (test set is not touched here) ----
# X_train = np.load(os.path.join(DATA_FOLDER, "X_train.npy")).astype(np.float32)
# X_val = np.load(os.path.join(DATA_FOLDER, "X_val.npy")).astype(np.float32)
 
# # Split benign validation: one half for early stopping, one half for the threshold
# rng = np.random.default_rng(SEED)
# order = rng.permutation(len(X_val))
# half = len(X_val) // 2
# X_val_stop = X_val[order[:half]]
# X_val_threshold = X_val[order[half:]]
 
# print("Train:", X_train.shape, " Val-stop:", X_val_stop.shape,
#       " Val-threshold:", X_val_threshold.shape)
# n_features = X_train.shape[1]
 
# # ---- Train ----
# model = Autoencoder(n_features).to(device)
# optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
# # Halve the learning rate after LR_PATIENCE epochs without a MIN_IMPROVEMENT (1%) drop,
# # so it uses the same meaning of "improvement" as early stopping
# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#     optimizer, factor=0.5, patience=LR_PATIENCE,
#     threshold=MIN_IMPROVEMENT, threshold_mode="rel")
# loss_fn = nn.MSELoss()
# train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train)),
#                           batch_size=BATCH_SIZE, shuffle=True)
 
# best_val_loss = float("inf")
# best_state = None
# best_epoch = 0
# loss_at_last_reset = float("inf")   # loss when the patience counter was last reset
# bad_epochs = 0
# stopped_early = False
# history = []
 
# for epoch in range(1, MAX_EPOCHS + 1):
#     start = time.time()
#     model.train()
#     running = 0.0
#     for (batch,) in train_loader:
#         batch = batch.to(device)
#         optimizer.zero_grad()
#         loss = loss_fn(model(batch), batch)
#         loss.backward()
#         optimizer.step()
#         running += loss.item() * len(batch)
#     train_loss = running / len(X_train)
 
#     val_loss = float(reconstruction_error(model, X_val_stop, device).mean())
#     lr = optimizer.param_groups[0]["lr"]
#     history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
#     scheduler.step(val_loss)
 
#     # 1) Always keep the best weights, even for a tiny improvement
#     if val_loss < best_val_loss:
#         best_val_loss = val_loss
#         best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
#         best_epoch = epoch
 
#     # 2) Reset patience only for a real improvement (at least MIN_IMPROVEMENT, e.g. 1%)
#     if val_loss < loss_at_last_reset * (1 - MIN_IMPROVEMENT):
#         loss_at_last_reset = val_loss
#         bad_epochs = 0
#     else:
#         bad_epochs += 1
 
#     print(f"Epoch {epoch:3d}  train={train_loss:.8f}  val={val_loss:.8f}  lr={lr:.1e}  "
#           f"no-improve={bad_epochs}/{EARLY_STOP_PATIENCE}  ({time.time() - start:.0f}s)")
 
#     if bad_epochs >= EARLY_STOP_PATIENCE:
#         stopped_early = True
#         break
 
# if stopped_early:
#     print(f"\nEarly stopping at epoch {epoch}. Best epoch: {best_epoch}")
# else:
#     print(f"\nWARNING: hit {MAX_EPOCHS} epochs without early stopping. Best epoch: {best_epoch}")
 
# # ---- Save model ----
# model.load_state_dict(best_state)
# torch.save({"state_dict": best_state, "n_features": n_features},
#            os.path.join(RESULTS, "autoencoder.pt"))
 
# # ---- Save training history + loss curve ----
# history_df = pd.DataFrame(history)
# history_df.to_csv(os.path.join(RESULTS, "training_history.csv"), index=False)
 
# plt.figure(figsize=(8, 5))
# plt.plot(history_df["epoch"], history_df["train_loss"], label="Train loss")
# plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation loss")
# plt.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
# plt.yscale("log")
# plt.xlabel("Epoch")
# plt.ylabel("MSE loss (log scale)")
# plt.title("Training curve")
# plt.legend()
# plt.tight_layout()
# plt.savefig(os.path.join(RESULTS, "loss_curve.png"), dpi=150)
# plt.close()
 
# # ---- Choose thresholds from benign validation errors and save them ----
# threshold_err = reconstruction_error(model, X_val_threshold, device)
# np.save(os.path.join(RESULTS, "val_threshold_errors.npy"), threshold_err)
 
# threshold_info = {
#     "main_percentile": MAIN_PERCENTILE,
#     "main_threshold": float(np.percentile(threshold_err, MAIN_PERCENTILE)),
#     "sweep": {str(p): float(np.percentile(threshold_err, p)) for p in SWEEP_PERCENTILES},
#     "best_epoch": best_epoch,
#     "epochs_run": len(history),
#     "stopped_early": stopped_early,
# }
# with open(os.path.join(RESULTS, "threshold.json"), "w") as f:
#     json.dump(threshold_info, f, indent=2)
 
# print(f"Main threshold (p{MAIN_PERCENTILE}): {threshold_info['main_threshold']:.6f}")
# print("\nTraining done. Saved to", RESULTS)

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
 
 
# ---- Model: 64 -> 32 -> 16 (bottleneck) -> 32 -> 64 ----
# Keep this identical to the copy in 04_test.py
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
 
MAX_EPOCHS = 100
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 10
LR_PATIENCE = 3              # halve learning rate after 3 epochs without improvement
MAIN_PERCENTILE = 99         # main threshold, fixed in advance
SWEEP_PERCENTILES = [90, 95, 97, 98, 99, 99.5, 99.9]
SEED = 42
 
os.makedirs(RESULTS, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
 
# ---- Load benign data only (test set is not touched here) ----
X_train = np.load(os.path.join(DATA_FOLDER, "X_train.npy")).astype(np.float32)
X_val = np.load(os.path.join(DATA_FOLDER, "X_val.npy")).astype(np.float32)
 
# Split benign validation: one half for early stopping, one half for the threshold
rng = np.random.default_rng(SEED)
order = rng.permutation(len(X_val))
half = len(X_val) // 2
X_val_stop = X_val[order[:half]]
X_val_threshold = X_val[order[half:]]
 
print("Train:", X_train.shape, " Val-stop:", X_val_stop.shape,
      " Val-threshold:", X_val_threshold.shape)
n_features = X_train.shape[1]
 
# ---- Train ----
model = Autoencoder(n_features).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=LR_PATIENCE)
loss_fn = nn.MSELoss()
train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train)),
                          batch_size=BATCH_SIZE, shuffle=True)
 
best_val_loss = float("inf")
best_state = None
best_epoch = 0
bad_epochs = 0
stopped_early = False
history = []
 
for epoch in range(1, MAX_EPOCHS + 1):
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
 
    val_loss = float(reconstruction_error(model, X_val_stop, device).mean())
    lr = optimizer.param_groups[0]["lr"]
    history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})
    print(f"Epoch {epoch:3d}  train={train_loss:.6f}  val={val_loss:.6f}  lr={lr:.1e}")
 
    scheduler.step(val_loss)
 
    if val_loss < best_val_loss - 1e-7:
        best_val_loss = val_loss
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = epoch
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= EARLY_STOP_PATIENCE:
            stopped_early = True
            break
 
if stopped_early:
    print(f"\nEarly stopping at epoch {epoch}. Best epoch: {best_epoch}")
else:
    print(f"\nWARNING: hit {MAX_EPOCHS} epochs without early stopping. Best epoch: {best_epoch}")
 
# ---- Save model ----
model.load_state_dict(best_state)
torch.save({"state_dict": best_state, "n_features": n_features},
           os.path.join(RESULTS, "autoencoder.pt"))
 
# ---- Save training history + loss curve ----
history_df = pd.DataFrame(history)
history_df.to_csv(os.path.join(RESULTS, "training_history.csv"), index=False)
 
plt.figure(figsize=(8, 5))
plt.plot(history_df["epoch"], history_df["train_loss"], label="Train loss")
plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation loss")
plt.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("MSE loss (log scale)")
plt.title("Training curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "loss_curve.png"), dpi=150)
plt.close()
 
# ---- Choose thresholds from benign validation errors and save them ----
threshold_err = reconstruction_error(model, X_val_threshold, device)
np.save(os.path.join(RESULTS, "val_threshold_errors.npy"), threshold_err)
 
threshold_info = {
    "main_percentile": MAIN_PERCENTILE,
    "main_threshold": float(np.percentile(threshold_err, MAIN_PERCENTILE)),
    "sweep": {str(p): float(np.percentile(threshold_err, p)) for p in SWEEP_PERCENTILES},
    "best_epoch": best_epoch,
    "epochs_run": len(history),
    "stopped_early": stopped_early,
}
with open(os.path.join(RESULTS, "threshold.json"), "w") as f:
    json.dump(threshold_info, f, indent=2)
 
print(f"Main threshold (p{MAIN_PERCENTILE}): {threshold_info['main_threshold']:.6f}")
print("\nTraining done. Saved to", RESULTS)