from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from inference_service import ArtifactError, InferenceService


app = FastAPI(title="UnseenNet Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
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
