"""
utils.py — Image preprocessing helpers.

All preprocessing mirrors exactly what the notebook used:
  • Resize to 224 × 224
  • Convert to RGB (3 channels)
  • Keep pixel values in [0, 255] — EfficientNetB0 rescales internally
  • Add batch dimension → shape (1, 224, 224, 3)
"""

import io
import numpy as np
from PIL import Image, UnidentifiedImageError

from model import IMG_SIZE

# Accepted MIME types / file extensions
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def load_image_bytes(raw_bytes: bytes) -> Image.Image:
    """
    Decode raw bytes into a PIL Image.

    Raises
    ------
    ValueError
        If the bytes cannot be decoded as an image.
    """
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()                        # detect truncated / corrupt files
        img = Image.open(io.BytesIO(raw_bytes))  # re-open after verify()
        return img
    except (UnidentifiedImageError, Exception) as exc:
        raise ValueError(f"Cannot decode image: {exc}") from exc


def preprocess_image(img: Image.Image) -> np.ndarray:
    """
    Resize, convert to RGB, normalise to [0,1], and add a batch dimension.

    Matches train_clf.py exactly:
      ImageDataGenerator(rescale=1./255) + target_size=(224,224)

    Parameters
    ----------
    img : PIL.Image.Image

    Returns
    -------
    np.ndarray  shape (1, 224, 224, 3), dtype float32, values in [0, 1]
    """
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)        # raw [0,255] — preprocess_input is baked into model
    arr = np.expand_dims(arr, axis=0)             # (1, 224, 224, 3)
    return arr


def preprocess_from_path(image_path: str) -> np.ndarray:
    """
    Convenience wrapper: load from file path and preprocess.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file cannot be decoded as an image.
    """
    import os
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: '{image_path}'")

    with open(image_path, "rb") as f:
        raw = f.read()

    img = load_image_bytes(raw)
    return preprocess_image(img)
