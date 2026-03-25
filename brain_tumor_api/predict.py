"""
predict.py — Inference pipeline.

Public API
----------
predict_image(image_path)  → dict with 'prediction', 'confidence', 'probabilities'
predict_bytes(raw_bytes)   → same dict (used by the FastAPI endpoint)
"""

import os
import numpy as np

from model import CLASS_NAMES, load_model
from utils import load_image_bytes, preprocess_image, preprocess_from_path

# Default checkpoint location (override via CHECKPOINT_PATH env var)
DEFAULT_CHECKPOINT = os.path.join(
    os.path.dirname(__file__), "..", "checkpoints", "brain_tumor_clf_v2.h5"
)
CHECKPOINT_PATH = os.environ.get("CHECKPOINT_PATH", DEFAULT_CHECKPOINT)


def _get_model():
    """Return the singleton model, loading it on first call."""
    return load_model(CHECKPOINT_PATH)


def _build_result(probs: np.ndarray) -> dict:
    """Convert a probability vector into the standard result dict."""
    idx        = int(np.argmax(probs))
    prediction = CLASS_NAMES[idx]
    confidence = float(probs[idx])
    all_probs  = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}
    return {
        "prediction":   prediction,
        "confidence":   round(confidence, 4),
        "probabilities": {k: round(v, 4) for k, v in all_probs.items()},
    }


def predict_image(image_path: str) -> dict:
    """
    Run inference on an image file.

    Parameters
    ----------
    image_path : str
        Absolute or relative path to the image.

    Returns
    -------
    dict
        {
          "prediction":    str,   # e.g. "glioma"
          "confidence":    float, # e.g. 0.9731
          "probabilities": {      # all four class scores
              "glioma":      float,
              "meningioma":  float,
              "notumor":     float,
              "pituitary":   float,
          }
        }

    Raises
    ------
    FileNotFoundError  – image or checkpoint missing
    ValueError         – file cannot be decoded as an image
    """
    arr   = preprocess_from_path(image_path)
    model = _get_model()
    probs = model.predict(arr, verbose=0)[0]
    return _build_result(probs)


def predict_bytes(raw_bytes: bytes) -> dict:
    """
    Run inference on raw image bytes (e.g. from an HTTP upload).

    Parameters
    ----------
    raw_bytes : bytes

    Returns
    -------
    dict  — same structure as predict_image()

    Raises
    ------
    ValueError  – bytes cannot be decoded as an image
    """
    img   = load_image_bytes(raw_bytes)
    arr   = preprocess_image(img)
    model = _get_model()
    probs = model.predict(arr, verbose=0)[0]
    return _build_result(probs)
