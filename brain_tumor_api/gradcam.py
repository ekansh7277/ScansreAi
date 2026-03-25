"""
gradcam.py — Production Grad-CAM for nested EfficientNetB0 classifier.

Architecture:
    Input → EfficientNetPreprocess → efficientnetb0 (contains top_conv) → GlobalMaxPool
          → BatchNorm → Dense(256) → Dropout → Dense(4, softmax)

Key fix for nested models:
    tape.watch() must be called on the conv_outputs tensor explicitly,
    because GradientTape only auto-watches tf.Variables, not intermediate tensors.
"""

import io
import base64
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image, UnidentifiedImageError

from model import IMG_SIZE, CLASS_NAMES
from utils import load_image_bytes

LAST_CONV_LAYER = "top_conv"
ALLOWED_TYPES   = {"image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp", "image/x-tiff"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_b64(arr_uint8: np.ndarray) -> str:
    """Encode a uint8 RGB numpy array to a base64 PNG string."""
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _get_grad_model(model: tf.keras.Model) -> tf.keras.Model:
    # Find the EfficientNetB0 sub-model
    base = None
    for layer in model.layers:
        if hasattr(layer, "layers"):
            names = {l.name for l in layer.layers}
            if LAST_CONV_LAYER in names:
                base = layer
                break

    if base is None:
        raise ValueError(
            f"Could not find sub-model containing '{LAST_CONV_LAYER}'. "
            f"Top-level layers: {[l.name for l in model.layers]}"
        )

    # Build a sub-model that outputs [top_conv output, base output]
    conv_layer = base.get_layer(LAST_CONV_LAYER)
    base_grad  = tf.keras.Model(
        inputs=base.inputs,
        outputs=[conv_layer.output, base.output],
    )

    # Find the preprocessing layer (EfficientNetPreprocess)
    preprocess_layer = None
    for layer in model.layers:
        if 'preprocess' in layer.name.lower() or layer.__class__.__name__ == 'EfficientNetPreprocess':
            preprocess_layer = layer
            break

    # Build the full grad model using functional API
    inp          = model.inputs[0]
    preprocessed = preprocess_layer(inp) if preprocess_layer else inp
    conv_out, base_out = base_grad(preprocessed)

    # Continue through the remaining head layers (BN, Dense, Dropout, Dense)
    x = base_out
    for layer in model.layers:
        if layer.__class__.__name__ in ('InputLayer',) or layer is preprocess_layer or layer is base:
            continue
        x = layer(x)

    return tf.keras.Model(inputs=inp, outputs=[conv_out, x])


def _preprocess(raw_bytes: bytes):
    """
    Decode bytes → PIL → resize 224×224 → float32 array [0,255].
    Returns (img_batch (1,224,224,3), original_uint8 (224,224,3)).
    """
    try:
        pil = load_image_bytes(raw_bytes)
    except Exception as exc:
        raise ValueError(f"Cannot decode image: {exc}") from exc

    pil_rgb = pil.convert("RGB").resize(IMG_SIZE, Image.LANCZOS)
    arr     = np.array(pil_rgb, dtype=np.float32)
    return np.expand_dims(arr, 0), np.uint8(arr)


# ── Core Grad-CAM ─────────────────────────────────────────────────────────────

def compute_gradcam(grad_model: tf.keras.Model, img_batch: np.ndarray, pred_idx: int) -> np.ndarray:
    img_tensor = tf.cast(img_batch, tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor, training=False)
        tape.watch(conv_outputs)
        class_score = predictions[:, pred_idx]

    grads = tape.gradient(class_score, conv_outputs)

    if grads is None:
        raise RuntimeError("Gradients are None. Check grad model wiring.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out     = conv_outputs[0].numpy()
    pooled       = pooled_grads.numpy()
    heatmap      = np.einsum("hwc,c->hw", conv_out, pooled)

    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 1e-8:
        heatmap = heatmap / heatmap.max()

    return heatmap.astype(np.float32)


def _colorize_heatmap(heatmap: np.ndarray, size) -> np.ndarray:
    """Resize heatmap and apply JET colormap. Returns RGB uint8 (H, W, 3)."""
    resized   = cv2.resize(heatmap, size)
    uint8     = np.uint8(255 * resized)
    bgr_color = cv2.applyColorMap(uint8, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr_color, cv2.COLOR_BGR2RGB)


# ── Public API ────────────────────────────────────────────────────────────────

def generate_gradcam(raw_bytes: bytes, model: tf.keras.Model) -> dict:
    """
    Full Grad-CAM pipeline.

    Returns
    -------
    {
        "class":      str,    predicted class name
        "confidence": float,  0–1
        "heatmap":    str,    base64 PNG — pure JET colormap heatmap
        "overlay":    str,    base64 PNG — 60% original + 40% heatmap blend
    }
    """
    img_batch, original_uint8 = _preprocess(raw_bytes)

    preds      = model.predict(img_batch, verbose=0)[0]
    pred_idx   = int(np.argmax(preds))
    confidence = float(preds[pred_idx])

    grad_model  = _get_grad_model(model)
    heatmap     = compute_gradcam(grad_model, img_batch, pred_idx)
    heatmap_rgb = _colorize_heatmap(heatmap, IMG_SIZE)

    overlay = cv2.addWeighted(original_uint8, 0.60, heatmap_rgb, 0.40, 0)

    return {
        "class":      CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "heatmap":    _to_b64(heatmap_rgb),
        "overlay":    _to_b64(overlay),
    }
