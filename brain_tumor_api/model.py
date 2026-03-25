"""
model.py — Brain Tumor Classifier: architecture definition and singleton loader.

Architecture  : EfficientNetB0 (ImageNet weights) + BatchNorm + Dense(256)
                + Dropout(0.45) + Softmax(4)
Classes       : glioma | meningioma | notumor | pituitary
Input shape   : (224, 224, 3)  — RGB, pixel values in [0, 255] (EfficientNet
                rescales internally)
"""

from __future__ import annotations
import os
from typing import Optional
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Layer
from tensorflow.keras.optimizers import Adamax


@tf.keras.utils.register_keras_serializable()
class EfficientNetPreprocess(Layer):
    """Bakes EfficientNetB0 preprocess_input into the model graph."""
    def call(self, x):
        return preprocess_input(x)

# ── Public constants ─────────────────────────────────────────────────────────
# Order MUST match ImageDataGenerator's alphabetical sort of the Training folders:
#   glioma=0  meningioma=1  notumor=2  pituitary=3
# Verified by: sorted(os.listdir(TRAIN_DIR)) == ['glioma','meningioma','notumor','pituitary']
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE    = (224, 224)          # (height, width)
IMG_SHAPE   = (224, 224, 3)       # used by the model's input layer

# ── Private singleton ────────────────────────────────────────────────────────
_model: Optional[Model] = None


def build_model(num_classes: int = 4) -> Model:
    """
    Build and compile the classifier from scratch.
    Useful for training; not required for inference.
    """
    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=IMG_SHAPE,
        pooling="max",
    )
    x = base.output
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.45)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)
    model.compile(
        optimizer=Adamax(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_model(checkpoint_path: str) -> Model:
    """
    Load the trained model from *checkpoint_path* exactly once (singleton).
    Subsequent calls return the already-loaded instance without re-reading disk.

    Parameters
    ----------
    checkpoint_path : str
        Path to the .h5 (or SavedModel directory) produced by train.py.

    Raises
    ------
    FileNotFoundError
        If the checkpoint does not exist on disk.
    """
    global _model
    if _model is not None:
        return _model

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Model checkpoint not found: '{checkpoint_path}'\n"
            "Run train.py first to generate the checkpoint."
        )

    _model = tf.keras.models.load_model(
        checkpoint_path,
        custom_objects={"EfficientNetPreprocess": EfficientNetPreprocess}
    )
    return _model
