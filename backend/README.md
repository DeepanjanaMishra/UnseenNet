# UnseenNet FastAPI inference wrapper

This API is an adapter around the existing training artifacts. It does not change or retrain the model. The four root-level ML scripts remain the source of preprocessing, training, architecture, and threshold behavior.

## Generate the real model artifacts

Place the original CICIDS2017 CSV files in `MachineLearningCSV/MachineLearningCVE/`. From the repository root, run these commands in order:

```powershell
python -m pip install -r backend/requirements.txt
python 01_merge_data.py
python 02_preprocess.py
python 03_train_autoencoder.py
```

The scripts should produce:

- `data/processed/scaler.joblib`
- `data/processed/feature_columns.json`
- `data/processed/X_train.npy`, `X_val.npy`, and `X_test.npy`
- `data/results/autoencoder.pt`
- `data/results/metrics.json` (including the validation-derived threshold)

`04_run_model.py` only evaluates the saved model against `X_test.npy`; it is not needed by the API. It can be run after training if you want its test-set summary:

```powershell
python 04_run_model.py
```

## Start the API

From the repository root, after installing dependencies and generating artifacts:

```powershell
python -m uvicorn main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

The API allows the Vite origins `http://localhost:5173` and `http://127.0.0.1:5173`. `GET /health` reports whether artifacts are ready. `POST /analyze` accepts multipart field `file` and returns the threshold and per-row real reconstruction errors. If artifacts are absent, it returns HTTP 503 and lists their expected paths. Invalid CSVs or feature rows return HTTP 4xx with an actionable detail message.

### Example request

```powershell
curl.exe -X POST http://127.0.0.1:8000/analyze -F "file=@sample.csv"
```

Example response shape (the values below illustrate the schema; actual values come from the trained model and uploaded rows):

```json
{
  "threshold": 0.0184,
  "flows": [
    {"id": "row-1", "error": 0.024, "status": "Potential Anomaly"}
  ]
}
```

For the frontend, set `VITE_API_BASE_URL=http://127.0.0.1:8000` in the root `.env` and start Vite with `npm run dev`.
