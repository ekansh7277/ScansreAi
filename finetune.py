"""
finetune.py — Continue fine-tuning from existing checkpoint.
Loads brain_tumor_clf.h5 and runs more epochs with all layers unfrozen.
"""
import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image

CKPT      = r"checkpoints\brain_tumor_clf.h5"
TRAIN_DIR = r"C:\Users\ekans\Desktop\archive\Training"
TEST_DIR  = r"C:\Users\ekans\Desktop\archive\Testing"
IMG_SIZE  = (224, 224)
BATCH     = 16
EPOCHS    = 40

# ── Data ──────────────────────────────────────────────────────────────────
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

train_gen = ImageDataGenerator(
    rescale=1./255, horizontal_flip=True, rotation_range=15,
    zoom_range=0.15, width_shift_range=0.1, height_shift_range=0.1,
    brightness_range=[0.8, 1.2], fill_mode="nearest"
).flow_from_dataframe(train_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=True)

valid_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    valid_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=False)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
    test_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=False)

# ── Load & unfreeze all layers ────────────────────────────────────────────
print(f"Loading checkpoint: {CKPT}")
model = tf.keras.models.load_model(CKPT)
model.trainable = True

model.compile(
    optimizer=Adamax(learning_rate=5e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
print(f"Trainable params: {sum(tf.size(w).numpy() for w in model.trainable_weights):,}")

# ── Fine-tune ─────────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(CKPT, monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7, verbose=1),
]

model.fit(train_gen, epochs=EPOCHS, validation_data=valid_gen, callbacks=callbacks, verbose=1)

# ── Evaluate ──────────────────────────────────────────────────────────────
test_gen.reset()
loss, acc = model.evaluate(test_gen, verbose=0)
print(f"\nTest accuracy: {acc:.4f}  |  Test loss: {loss:.4f}")

# ── Sanity check ──────────────────────────────────────────────────────────
names = list(train_gen.class_indices.keys())
print("\nSANITY CHECK — one image per class:")
for cls in names:
    folder = os.path.join(TRAIN_DIR, cls)
    img_path = os.path.join(folder, os.listdir(folder)[0])
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, 0)
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    status = "✓" if names[idx] == cls else "✗"
    print(f"  {status} True: {cls:12s} | Pred: {names[idx]:12s} | Conf: {preds[idx]*100:.1f}%")

print(f"\nBest model saved → {CKPT}")
