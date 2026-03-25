"""
retrain.py — Proper two-phase training to fix the collapsed model.

ROOT CAUSE: The previous training used no augmentation and trained ALL
EfficientNetB0 weights from scratch with a high LR, causing the model
to collapse to the majority class (notumor).

FIX:
  Phase 1 — Freeze EfficientNetB0 base, train only the head (5 epochs).
             This lets the new Dense layers stabilise before touching
             the pretrained weights.
  Phase 2 — Unfreeze top 30 layers of the base, fine-tune with a very
             low LR (10 epochs).

Both phases use aggressive augmentation to prevent overfitting on CPU.
"""

import os, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (
    BatchNormalization, Dense, Dropout, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Config ────────────────────────────────────────────────────────────────
TRAIN_DIR  = r'C:\Users\ekans\Desktop\archive\Training'
TEST_DIR   = r'C:\Users\ekans\Desktop\archive\Testing'
CKPT_PATH  = r'c:\Users\ekans\Desktop\ScanSureAI-main\ScanSureAI-main\checkpoints\brain_tumor_clf.h5'
IMG_SIZE   = (224, 224)
BATCH      = 16
PHASE1_EP  = 5
PHASE2_EP  = 15

# ── Build dataframes ──────────────────────────────────────────────────────
def build_df(root):
    fps, labs = [], []
    for label in sorted(os.listdir(root)):
        folder = os.path.join(root, label)
        if not os.path.isdir(folder):
            continue
        for f in os.listdir(folder):
            fps.append(os.path.join(folder, f))
            labs.append(label)
    return pd.DataFrame({'filepaths': fps, 'labels': labs})

train_df = build_df(TRAIN_DIR)
ts_df    = build_df(TEST_DIR)
valid_df, test_df = train_test_split(ts_df, train_size=0.5, shuffle=True, random_state=42)

print(f"Train: {len(train_df)}  Valid: {len(valid_df)}  Test: {len(test_df)}")
print("Class distribution:\n", train_df['labels'].value_counts())

# ── Generators ────────────────────────────────────────────────────────────
# Training: heavy augmentation to prevent collapse
train_gen_aug = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.15,
    brightness_range=[0.8, 1.2],
)
val_gen_plain = ImageDataGenerator()

train_gen = train_gen_aug.flow_from_dataframe(
    train_df, x_col='filepaths', y_col='labels',
    target_size=IMG_SIZE, class_mode='categorical',
    color_mode='rgb', shuffle=True, batch_size=BATCH,
)
valid_gen = val_gen_plain.flow_from_dataframe(
    valid_df, x_col='filepaths', y_col='labels',
    target_size=IMG_SIZE, class_mode='categorical',
    color_mode='rgb', shuffle=False, batch_size=BATCH,
)
test_gen = val_gen_plain.flow_from_dataframe(
    test_df, x_col='filepaths', y_col='labels',
    target_size=IMG_SIZE, class_mode='categorical',
    color_mode='rgb', shuffle=False, batch_size=BATCH,
)

# Print the exact class→index mapping the model will use
print("\nClass indices (this is the ground truth order):", train_gen.class_indices)

# ── Build model ───────────────────────────────────────────────────────────
def build_model(num_classes=4):
    base = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(224, 224, 3),
        pooling='avg',          # GlobalAveragePooling built-in
    )
    base.trainable = False      # Phase 1: freeze entire base

    x = base.output
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.45)(x)
    out = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base.input, outputs=out)
    return model, base

model, base = build_model(num_classes=len(train_gen.class_indices))

# ── Phase 1: train head only ──────────────────────────────────────────────
print("\n" + "="*50)
print("PHASE 1 — Training head only (base frozen)")
print("="*50)

model.compile(
    optimizer=Adamax(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

cb_p1 = [
    ModelCheckpoint(CKPT_PATH, monitor='val_accuracy',
                    save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=3,
                  restore_best_weights=True, verbose=1),
]

h1 = model.fit(
    train_gen,
    epochs=PHASE1_EP,
    validation_data=valid_gen,
    callbacks=cb_p1,
)

# ── Phase 2: unfreeze top layers and fine-tune ────────────────────────────
print("\n" + "="*50)
print("PHASE 2 — Fine-tuning top 30 base layers")
print("="*50)

# Unfreeze top 30 layers of EfficientNetB0
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

# Recompile with much lower LR
model.compile(
    optimizer=Adamax(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

cb_p2 = [
    ModelCheckpoint(CKPT_PATH, monitor='val_accuracy',
                    save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=5,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                      patience=3, min_lr=1e-7, verbose=1),
]

h2 = model.fit(
    train_gen,
    epochs=PHASE2_EP,
    validation_data=valid_gen,
    callbacks=cb_p2,
)

# ── Evaluate ──────────────────────────────────────────────────────────────
loss, acc = model.evaluate(test_gen, verbose=0)
print(f"\nTest loss: {loss:.4f}  |  Test accuracy: {acc:.4f}")

# ── Save learning curves ──────────────────────────────────────────────────
all_acc  = h1.history['accuracy']     + h2.history['accuracy']
all_val  = h1.history['val_accuracy'] + h2.history['val_accuracy']
all_loss = h1.history['loss']         + h2.history['loss']
all_vloss= h1.history['val_loss']     + h2.history['val_loss']

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(all_acc,  label='train'); axes[0].plot(all_val,   label='val')
axes[0].axvline(PHASE1_EP - 1, color='gray', linestyle='--', label='phase boundary')
axes[0].set_title('Accuracy'); axes[0].legend()
axes[1].plot(all_loss, label='train'); axes[1].plot(all_vloss, label='val')
axes[1].axvline(PHASE1_EP - 1, color='gray', linestyle='--')
axes[1].set_title('Loss'); axes[1].legend()
plt.tight_layout()
curve_path = CKPT_PATH.replace('.h5', '_curves.png')
plt.savefig(curve_path)
print(f"Curves saved: {curve_path}")
print(f"Best model  : {CKPT_PATH}")
