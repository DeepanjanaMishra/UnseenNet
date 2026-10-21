import os
import json
import numpy as np
import torch
import torch.nn as nn

MODEL_PATH = os.path.join("data", "results", "autoencoder.pt")
METRICS_PATH = os.path.join("data", "results", "metrics.json")
X_PATH = os.path.join("data", "processed", "X_test.npy")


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


# Load the trained weights (CPU is fine for this small model)
model = Autoencoder(68)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Load the threshold chosen during training
with open(METRICS_PATH) as f:
    threshold = json.load(f)["threshold"]

# Load preprocessed test data and score it
X = np.load(X_PATH).astype(np.float32)
X_t = torch.from_numpy(X)
with torch.no_grad():
    errors = ((model(X_t) - X_t) ** 2).mean(dim=1).numpy()

alerts = errors > threshold
print(f"Rows scored:       {len(X):,}")
print(f"Threshold:         {threshold:.6f}")
print(f"Flagged as attack: {alerts.sum():,} ({100 * alerts.mean():.2f}%)")