# UnseenNet

UnseenNet contains a React/Vite frontend, four unchanged Python data preparation and ML scripts, and a separate FastAPI inference wrapper in `backend/`.

## Run locally

Generate trained artifacts first; the API will not produce predictions until the model, scaler, feature metadata, and threshold exist. See [backend/README.md](backend/README.md) for data placement and pipeline commands.

Start the API from the repository root:

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

In a second terminal, start the frontend:

```powershell
npm install
Copy-Item .env.example .env
npm run dev
```

The frontend posts CSV uploads to `POST {VITE_API_BASE_URL}/analyze`. The API uses the saved model and returns the actual validation-derived threshold and per-row reconstruction errors. Missing artifacts are reported as HTTP 503; no predictions are fabricated. Local CORS is configured for `http://localhost:5173` and `http://127.0.0.1:5173`.
