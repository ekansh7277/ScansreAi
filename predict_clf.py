"""
predict_clf.py — Brain Tumor Classifier Inference (TensorFlow)
==============================================================
Preprocessing EXACTLY matches train_clf.py:
  - Resize to 224×224
  - Convert to RGB
  - Divide by 255  (matches rescale=1./255 in ImageDataGenerator)
  - Shape: (1, 224, 224, 3), dtype float32

Usage
-----
    py -3.13 predict_clf.py --image path/to/mri.jpg
    py -3.13 predict_clf.py --image path/to/mri.jpg --model checkpoints/brain_tumor_clf.h5
"""

import os
import argparse
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
from PIL import Image
import tensorflow as tf

# ── Config ────────────────────────────────────────────────────────────────
DEFAULT_MODEL = os.path.join("checkpoints", "brain_tumor_clf.h5")
IMG_SIZE      = (224, 224)

# Alphabetical order of Training/ subfolders — must match training exactly.
# Verified: sorted(os.listdir(Training/)) == ['glioma','meningioma','notumor','pituitary']
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# Singleton model cache
_model_cache = None


# ── Model loading ─────────────────────────────────────────────────────────
def load_model(model_path: str = DEFAULT_MODEL):
    """Load model once and cache it. Raises FileNotFoundError if missing."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. Run train_clf.py first."
        )

    _model_cache = tf.keras.models.load_model(model_path)
    return _model_cache


# ── Preprocessing ─────────────────────────────────────────────────────────
def preprocess(pil_image: Image.Image) -> np.ndarray:
    """
    Preprocess a PIL image for inference.

    Steps (must match ImageDataGenerator in train_clf.py):
      1. Convert to RGB  (handles grayscale / RGBA inputs)
      2. Resize to 224×224 with LANCZOS resampling
      3. Cast to float32
      4. Divide by 255   ← matches rescale=1./255 in training generator
      5. Add batch dim   → shape (1, 224, 224, 3)

    Returns
    -------
    np.ndarray  shape (1, 224, 224, 3), dtype float32, values in [0, 1]
    """
    img = pil_image.convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    arr = arr / 255.0                       # normalise to [0, 1]
    arr = np.expand_dims(arr, axis=0)       # (1, 224, 224, 3)

    # Debug assertions — remove in production if needed
    assert arr.shape == (1, 224, 224, 3), f"Unexpected shape: {arr.shape}"
    assert arr.dtype == np.float32,        f"Unexpected dtype: {arr.dtype}"
    assert arr.min() >= 0.0 and arr.max() <= 1.0, \
        f"Values out of [0,1]: min={arr.min():.3f} max={arr.max():.3f}"

    return arr


# ── Inference ─────────────────────────────────────────────────────────────
def predict(pil_image: Image.Image, model=None) -> tuple:
    """
    Run inference on a PIL image.

    Parameters
    ----------
    pil_image : PIL.Image.Image
    model     : loaded Keras model (optional — loads from disk if None)

    Returns
    -------
    (class_label: str, confidence: float, all_probs: np.ndarray)
    """
    if model is None:
        model = load_model()

    arr   = preprocess(pil_image)
    probs = model.predict(arr, verbose=0)[0]   # shape (4,)

    # Debug logs — confirm no collapse
    print(f"  [DEBUG] Prediction vector : {[round(float(p), 4) for p in probs]}")
    print(f"  [DEBUG] Class index       : {int(np.argmax(probs))}")
    print(f"  [DEBUG] Confidence        : {float(np.max(probs)):.4f}")

    idx        = int(np.argmax(probs))
    class_label = CLASS_NAMES[idx]
    confidence  = float(probs[idx])

    return class_label, confidence, probs


def predict_image(image_path: str, model=None) -> dict:
    """
    Convenience function: load image from path and predict.

    Parameters
    ----------
    image_path : str  — path to image file
    model      : loaded Keras model (optional)

    Returns
    -------
    {
        "prediction":    str,    # e.g. "glioma"
        "confidence":    float,  # e.g. 0.9731
        "probabilities": dict    # all four class scores
    }
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: '{image_path}'")

    img = Image.open(image_path)
    label, confidence, probs = predict(img, model)

    return {
        "prediction":    label,
        "confidence":    round(confidence, 4),
        "probabilities": {
            name: round(float(p), 4)
            for name, p in zip(CLASS_NAMES, probs)
        },
    }


# ── Medical summary ───────────────────────────────────────────────────────
def generate_summary(label: str, confidence: float) -> str:
    """Return a short clinical-style summary for the predicted class."""
    pct = confidence * 100
    summaries = {
        "notumor":    (f"The MRI scan appears normal. No tumor regions detected "
                       f"(confidence: {pct:.1f}%). Regular follow-up is still advised."),
        "glioma":     (f"The MRI scan indicates a suspected Glioma ({pct:.1f}% confidence). "
                       f"Gliomas arise from glial cells and can be malignant. "
                       f"Urgent clinical review is strongly recommended."),
        "meningioma": (f"The MRI scan indicates a suspected Meningioma ({pct:.1f}% confidence). "
                       f"Meningiomas are typically benign but require clinical evaluation."),
        "pituitary":  (f"The MRI scan indicates a suspected Pituitary tumor ({pct:.1f}% confidence). "
                       f"Pituitary tumors affect hormone regulation. Clinical review advised."),
    }
    return summaries.get(label, f"Tumor detected: {label} ({pct:.1f}% confidence).")


# ── CLI ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Brain Tumor Classifier — Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to MRI image")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Path to .h5 checkpoint")
    args = parser.parse_args()

    loaded_model = load_model(args.model)
    result       = predict_image(args.image, loaded_model)

    print(f"\n{'='*45}")
    print(f"  Prediction  : {result['prediction'].upper()}")
    print(f"  Confidence  : {result['confidence']*100:.1f}%")
    print(f"{'='*45}")
    print("  Class probabilities:")
    for name, prob in result["probabilities"].items():
        bar = "█" * int(prob * 30)
        print(f"    {name:12s} {bar:<30} {prob*100:.1f}%")
    print(f"\n  Summary:\n  {generate_summary(result['prediction'], result['confidence'])}")
    print(f"{'='*45}")
    print("  ⚠️  Not a medical device. Consult a physician.")
