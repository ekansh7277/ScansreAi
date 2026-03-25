"""
model_clf.py — Brain Tumor Classifier (TensorFlow / EfficientNetB0)
4-class: glioma, meningioma, notumor, pituitary
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.applications import EfficientNetB0


def build_model(num_classes=4, img_size=(224, 224), channels=3):
    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size[0], img_size[1], channels),
        pooling="max"
    )
    base.trainable = True

    model = Sequential([
        base,
        BatchNormalization(),
        Dense(256, activation="relu"),
        Dropout(0.45),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=Adamax(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
