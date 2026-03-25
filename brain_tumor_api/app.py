"""
app.py — FastAPI Brain Tumor Classifier API

Endpoints
---------
GET  /         → health check
POST /predict  → classification: { prediction, confidence, probabilities }
POST /gradcam  → Grad-CAM:       { class, confidence, heatmap, overlay }

Run
---
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from predict import predict_bytes, CHECKPOINT_PATH
from model import load_model
from gradcam import generate_gradcam

ALLOWED_TYPES = {
    "image/jpeg", "image/png", "image/bmp",
    "image/tiff", "image/webp", "image/x-tiff",
}


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_model(CHECKPOINT_PATH)
        print(f"[startup] Model loaded: {CHECKPOINT_PATH}")
    except FileNotFoundError as exc:
        print(f"[startup] WARNING — {exc}")
    yield


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Brain Tumor Classifier API",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    prediction:    str
    confidence:    float
    probabilities: dict

class GradCAMResponse(BaseModel):
    cls:        str   = None   # predicted class
    confidence: float = None
    heatmap:    str   = None   # base64 PNG — pure colormap
    overlay:    str   = None   # base64 PNG — blended with original

    class Config:
        # allow 'class' key from gradcam.py dict (reserved word workaround)
        populate_by_name = True


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _read_validated(file: UploadFile) -> bytes:
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported type '{file.content_type}'. Accepted: jpeg, png, bmp, tiff, webp."
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return raw


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", summary="Health check")
def root():
    return {"status": "ok", "message": "Brain Tumor Classifier API is running."}


@app.post("/predict", response_model=PredictionResponse, summary="Classify MRI")
async def predict(file: UploadFile = File(...)):
    raw = await _read_validated(file)
    try:
        return predict_bytes(raw)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")


@app.post("/gradcam", summary="Generate Grad-CAM heatmap")
async def gradcam(file: UploadFile = File(...)):
    """
    Returns JSON:
    {
        "class":      "glioma",
        "confidence": 0.94,
        "heatmap":    "<base64 PNG>",   ← pure JET colormap
        "overlay":    "<base64 PNG>"    ← blended with original MRI
    }
    """
    raw = await _read_validated(file)
    try:
        model  = load_model(CHECKPOINT_PATH)
        result = generate_gradcam(raw, model)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Grad-CAM error: {exc}")
