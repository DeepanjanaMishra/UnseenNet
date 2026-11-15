# UnseenNet — Run Guide (Windows PowerShell, CPU)

## 1. Environment Setup (One-Time)

From the repository root (`C:\Users\nisha\OneDrive\Desktop\UnseenNet`):

```powershell
# Allow script activation in the current PowerShell process if blocked
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Create and activate the Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install Python dependencies (CPU build of PyTorch)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Install frontend dependencies inside `frontend/`:

```powershell
Set-Location frontend
npm install
Copy-Item .env.example .env
Set-Location ..
```

---

## 2. Run the ML Pipeline (In Order)

Ensure the 8 raw CICIDS2017 CSV files are placed in `data\raw\MachineLearningCVE\`.
Run from the repository root with `.venv` activated:

```powershell
# Create logs folder
New-Item -ItemType Directory -Force -Path logs | Out-Null

# Step 1: Merge raw CICIDS2017 CSVs -> data/interim/merged.pkl
python 01_merge_data.py | Tee-Object -FilePath logs\01_merge_data.log

# Step 2: Preprocess & scale features -> data/processed/
python 02_preprocess.py | Tee-Object -FilePath logs\02_preprocess.log

# Step 3: Train 64-32-16 Autoencoder & select p99 validation threshold -> data/results/ae_64_32_16/
python 03_train_autoencoder.py | Tee-Object -FilePath logs\03_train_autoencoder.log

# Step 4: Evaluate Autoencoder on held-out test set -> data/results/ae_64_32_16/
python 04_run_model.py | Tee-Object -FilePath logs\04_run_model.log

# Step 5: Train & evaluate Isolation Forest baseline -> data/results/isolation_forest/
python 05_train_isolation_forest.py | Tee-Object -FilePath logs\05_train_isolation_forest.log

# Step 6: Compare Autoencoder vs. Isolation Forest -> data/results/comparison/
python 06_compare_models.py | Tee-Object -FilePath logs\06_compare_models.log
```

---

## 3. Run the Full Application End-to-End

### Terminal 1 — Start the FastAPI Backend (from repository root)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m uvicorn main:app --app-dir backend --host 0.0.0.0 --port 8000
```

- Health check: `http://127.0.0.1:8000/health`
- Evaluation metrics: `http://127.0.0.1:8000/metrics`
- CSV inference endpoint: `POST http://127.0.0.1:8000/analyze`
- Remote Wi-Fi / Hotspot Sender Console (for Laptop 2): `http://<Laptop1-Wi-Fi-IP>:8000/remote` (e.g. `http://10.12.21.83:8000/remote`)

### Terminal 2 — Start the React + Vite Frontend

```powershell
Set-Location frontend
npm run dev
```

- Open the application in your browser at: `http://localhost:5173`

---

## 4. Two-Laptop Live Attack Demonstration (Over Wi-Fi / Mobile Hotspot)

1. Connect **Laptop 1** (running UnseenNet) and **Laptop 2** to the same Wi-Fi network or Windows Mobile Hotspot.
2. On **Laptop 1**, open `http://localhost:5173/analyze` (**Traffic Analysis**). Ensure **"Live Monitor: ON"** is enabled at the top.
3. On **Laptop 2**, choose either option:
   - **Option A (Browser — Zero setup on Laptop 2)**: Open `http://10.12.21.83:8000/remote` (replace `10.12.21.83` with Laptop 1's current Wi-Fi IP shown in the UI) and click **Send Benign Traffic**, **Send DDoS Attack Burst**, **Send DoS Slowloris Burst**, **Send PortScan Burst**, or **Send Infiltration Burst**.
   - **Option B (Terminal on Laptop 2)**: Copy `07_live_traffic_sender.py` to Laptop 2 and run:
     ```powershell
     python 07_live_traffic_sender.py http://10.12.21.83:8000
     ```
4. Watch **Laptop 1's** UI update automatically every 1.5 seconds with Laptop 2's IP address, real reconstruction errors (`MSE`), and `Normal` / `Potential Anomaly` classifications against the `0.000210 MSE` validation threshold.

