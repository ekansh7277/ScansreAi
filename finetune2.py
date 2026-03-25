"""
finetune2.py — Correct EfficientNetB0 training with proper preprocessing.
Uses a registered custom layer for preprocess_input so the model is saveable.
"""
import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Layer
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image

CKPT      = r"checkpoints\brain_tumor_clf_v2.h5"
TRAIN_DIR = r"C:\Users\ekans\Desktop\archive\Training"
TEST_DIR  = r"C:\Users\ekans\Desktop\archive\Testing"
IMG_SIZE  = (224, 224)
BATCH     = 16


@tf.keras.utils.register_keras_serializable()
class EfficientNetPreprocess(Layer):
    """Bakes EfficientNetB0 preprocess_input into the model graph."""
    def call(self, x):
        return preprocess_input(x)


# ── Data — raw [0,255], no rescale ────────────────────────────────────────
def build_df(root):
    fps, labs = [], []
    for label in sorted(os.listdir(root)):
        folder = os.path.join(root, label)
        if not os.path.isdir(folder): continue
        for f in os.listdir(folder):
            fps.append(os.path.join(folder, f))
            labs.append(label)
    return pd.DataFrame({"filepaths": fps, "labels": labs})

train_df = build_df(TRAIN_DIR)
ts_df    = build_df(TEST_DIR)
valid_df, test_df = train_test_split(ts_df, train_size=0.5, shuffle=True, random_state=42)
print(f"Train: {len(train_df)}  Valid: {len(valid_df)}  Test: {len(test_df)}")

train_gen = ImageDataGenerator(
    horizontal_flip=True, rotation_range=15, zoom_range=0.15,
    width_shift_range=0.1, height_shift_range=0.1,
    brightness_range=[0.8, 1.2], fill_mode="nearest"
).flow_from_dataframe(train_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=True)

eval_gen = ImageDataGenerator()
valid_gen = eval_gen.flow_from_dataframe(valid_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=False)
test_gen = eval_gen.flow_from_dataframe(test_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=False)

print("Class indices:", train_gen.class_indices)

# ── Build model ───────────────────────────────────────────────────────────
base = EfficientNetB0(include_top=False, weights="imagenet",
                      input_shape=(224, 224, 3), pooling="max")
base.trainable = False

inputs = Input(shape=(224, 224, 3))
x = EfficientNetPreprocess()(inputs)
x = base(x, training=False)
x = BatchNormalization()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.45)(x)
outputs = Dense(4, activation="softmax")(x)
model = Model(inputs, outputs)

# ── Phase 1: head only ────────────────────────────────────────────────────
print("\n=== PHASE 1: Head only [5 epochs] ===")
model.compile(optimizer=Adamax(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_gen, epochs=5, validation_data=valid_gen, verbose=1,
          callbacks=[ModelCheckpoint(CKPT, monitor="val_accuracy", save_best_only=True, verbose=1),
                     EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])

# ── Phase 2: unfreeze top 50 layers ──────────────────────────────────────
print("\n=== PHASE 2: Fine-tune top 50 layers [up to 30 epochs] ===")
base.trainable = True
for layer in base.layers[:-50]:
    layer.trainable = False

model.compile(optimizer=Adamax(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_gen, epochs=30, validation_data=valid_gen, verbose=1,
          callbacks=[ModelCheckpoint(CKPT, monitor="val_accuracy", save_best_only=True, verbose=1),
                     EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
                     ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7, verbose=1)])

# ── Evaluate ──────────────────────────────────────────────────────────────
test_gen.reset()
loss, acc = model.evaluate(test_gen, verbose=0)
print(f"\nTest accuracy: {acc:.4f}  |  Test loss: {loss:.4f}")

# ── Sanity check ──────────────────────────────────────────────────────────
names = list(train_gen.class_indices.keys())
print("\nSANITY CHECK:")
for cls in names:
    folder = os.path.join(TRAIN_DIR, cls)
    img_path = os.path.join(folder, os.listdir(folder)[0])
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32), 0)
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    status = "OK   " if names[idx] == cls else "WRONG"
    print(f"  [{status}] True: {cls:12s} | Pred: {names[idx]:12s} | Conf: {preds[idx]*100:.1f}%")

print(f"\nModel saved → {CKPT}")
