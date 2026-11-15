from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from inference_service import ArtifactError, InferenceService


app = FastAPI(title="UnseenNet Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+):(5173|8000)$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    return InferenceService()


@app.get("/health")
def health() -> dict[str, str]:
    try:
        get_inference_service()
    except ArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts could not be loaded: {exc}") from exc
    return {"status": "ready"}


@app.get("/metrics")
def metrics() -> dict:
    """Return real saved evaluation metrics, threshold sweep, and model comparison."""
    try:
        service = get_inference_service()
        return service.get_evaluation_summary()
    except ArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts could not be loaded: {exc}") from exc


@app.get("/sample-csv")
def sample_csv() -> dict[str, str]:
    """Return a real 20-row sample (10 benign, 10 attack) from the local CICIDS2017 CSV dataset."""
    try:
        service = get_inference_service()
        return {"filename": "cicids2017_real_test_sample.csv", "csv": service.get_sample_csv()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not load sample CSV: {exc}") from exc


@app.get("/live/flows")
def get_live_flows() -> dict:
    """Return all live network flows captured over Wi-Fi / Hotspot."""
    service = get_inference_service()
    return service.get_live_state()


@app.post("/live/clear")
def clear_live_flows() -> dict:
    """Clear the live flow buffer."""
    service = get_inference_service()
    return service.clear_live_flows()


@app.post("/live/send")
def send_live_traffic(
    request: Request,
    mode: str = Query("ddos", description="Traffic pattern: benign, ddos, dos_hulk, dos_slowhttptest, dos_slowloris, portscan, heartbleed"),
    count: int = Query(5, ge=1, le=25),
) -> dict:
    """Receive a live traffic trigger from a second laptop over Wi-Fi/Hotspot and score with the trained Autoencoder."""
    service = get_inference_service()
    client_ip = request.client.host if request.client else "remote-laptop"
    return service.capture_live_traffic(mode=mode, count=count, client_ip=client_ip)


@app.get("/remote", response_class=HTMLResponse)
def remote_sender_page() -> str:
    """Browser console for Laptop 2 to send live normal or attack traffic over Wi-Fi/Hotspot."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>UnseenNet — Remote Wi-Fi Traffic Sender (Laptop 2)</title>
  <style>
    body { font-family: Arial, sans-serif; background: #07111f; color: #dceafa; margin: 0; padding: 28px; }
    .card { max-width: 720px; margin: 0 auto; background: #0d192c; border: 1px solid #21344f; border-radius: 12px; padding: 24px; }
    h1 { font-size: 20px; margin: 0 0 8px; color: #4ce0d2; }
    p { font-size: 13px; color: #9ab0ca; line-height: 1.6; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 20px 0; }
    button { padding: 13px 16px; border-radius: 8px; border: 1px solid #25cfc2; background: #123c52; color: #e9f6ff; font-weight: 700; cursor: pointer; font-size: 13px; }
    button:hover { background: #25cfc2; color: #04212a; }
    button.attack { border-color: #fb6376; background: #3c202d; color: #ffb3be; }
    button.attack:hover { background: #fb6376; color: #1f050a; }
    pre { background: #091222; border: 1px solid #1d2b44; padding: 14px; border-radius: 8px; font-size: 12px; overflow: auto; max-height: 320px; color: #a7e9e5; }
  </style>
</head>
<body>
  <div class="card">
    <h1>UnseenNet — Remote Wi-Fi / Hotspot Traffic Sender</h1>
    <p>Use this page on <b>Laptop 2</b> (connected to the same Wi-Fi or Hotspot) to send live benign or previously unseen attack patterns to the UnseenNet detector on Laptop 1.</p>
    <div class="grid">
      <button onclick="sendBurst('benign', 5)">Send Benign Traffic (5 Flows)</button>
      <button class="attack" onclick="sendBurst('ddos', 5)">Send DDoS Attack Burst (5 Flows)</button>
      <button class="attack" onclick="sendBurst('dos_hulk', 5)">Send DoS Hulk Burst (5 Flows)</button>
      <button class="attack" onclick="sendBurst('dos_slowhttptest', 5)">Send DoS Slowhttptest Burst (5 Flows)</button>
      <button class="attack" onclick="sendBurst('dos_slowloris', 5)">Send DoS Slowloris Burst (5 Flows)</button>
      <button class="attack" onclick="sendBurst('portscan', 5)">Send PortScan Burst (5 Flows)</button>
      <button class="attack" onclick="sendBurst('heartbleed', 5)">Send Heartbleed Burst (5 Flows)</button>
    </div>
    <pre id="log">Ready. Click any button above to transmit flows to Laptop 1...</pre>
  </div>
  <script>
    async function sendBurst(mode, count) {
      const log = document.getElementById('log');
      log.textContent = 'Sending ' + count + ' ' + mode + ' flow(s) over Wi-Fi...';
      try {
        const res = await fetch('/live/send?mode=' + encodeURIComponent(mode) + '&count=' + count, { method: 'POST' });
        const data = await res.json();
        const latest = data.flows.slice(0, count);
        log.textContent = 'Threshold: ' + data.threshold.toFixed(6) + ' MSE\\n\\nLatest Scored Flows on Laptop 1:\\n' +
          latest.map(f => f.id + ' | ' + f.source + ' -> ' + f.destination + ' | Error: ' + f.error.toFixed(6) + ' | ' + f.status).join('\\n');
      } catch (e) {
        log.textContent = 'Error: ' + e;
      }
    }
  </script>
</body>
</html>"""


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a .csv file using the 'file' form field.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded CSV is empty.")
    if len(contents) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="The uploaded CSV exceeds the 100 MiB limit.")

    try:
        service = get_inference_service()
    except ArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (OSError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts could not be loaded or used: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"Model artifacts could not be loaded or used: {exc}") from exc

    try:
        return service.analyze_csv(contents)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
