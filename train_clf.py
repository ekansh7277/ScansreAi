"""
train_clf.py — Corrected Brain Tumor Classifier Training Script
================================================================
Root-cause fixes applied
------------------------
1. PREPROCESSING MISMATCH
   Old code used ImageDataGenerator() with NO rescale — raw [0,255] pixels
   fed into EfficientNetB0 which expects [0,255] internally (it rescales
   itself), BUT predict_clf.py was dividing by 255 → mismatch at inference.
   Fix: add rescale=1./255 to BOTH train and val/test generators so the
   model learns on [0,1] inputs, and predict_clf.py also divides by 255.

2. NO AUGMENTATION → MODEL COLLAPSE
   Training on raw pixels with no augmentation + all layers unfrozen from
   epoch 1 + Adamax(0.001) caused the model to overfit the majority class
   (notumor) immediately.
   Fix: two-phase training —
     Phase 1 (5 ep): freeze base, train head only with augmentation
     Phase 2 (20 ep): unfreeze top 30 layers, fine-tune with LR=1e-4

3. NO CALLBACKS
   No EarlyStopping or ModelCheckpoint → no best-model saving.
   Fix: added both, plus ReduceLROnPlateau.

4. SANITY CHECK MISSING
   No post-training validation that the model isn't collapsed.
   Fix: predict on 5 random test images and print results.

Usage
-----
    py -3.13 train_clf.py \
        --train_dir C:/path/to/Training \
        --test_dir  C:/path/to/Testing  \
        --epochs    20
"""

import os
import argparse
import random
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image


# ── Constants ─────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)
BATCH_SIZE = 16
# Class order is alphabetical (ImageDataGenerator sorts folder names):
#   glioma=0  meningioma=1  notumor=2  pituitary=3
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# ── CLI ───────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Train Brain Tumor Classifier")
    p.add_argument("--train_dir", required=True,  help="Path to Training/ folder")
    p.add_argument("--test_dir",  required=True,  help="Path to Testing/ folder")
    p.add_argument("--epochs",    type=int, default=30, help="Phase-2 max epochs")
    p.add_argument("--save_dir",  default="checkpoints")
    return p.parse_args()


# ── Data helpers ──────────────────────────────────────────────────────────
def build_dataframe(root_dir: str) -> pd.DataFrame:
    """Walk root_dir and return DataFrame[filepaths, labels]."""
    fps, labs = [], []
    for label in sorted(os.listdir(root_dir)):          # sorted → alphabetical
        folder = os.path.join(root_dir, label)
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            fps.append(os.path.join(folder, fname))
            labs.append(label)
    return pd.DataFrame({"filepaths": fps, "labels": labs})


def get_generators(train_dir: str, test_dir: str):
    """
    Build train / valid / test generators.

    KEY FIX: rescale=1./255 on ALL generators so the model trains on [0,1]
    and predict_clf.py (which also divides by 255) matches exactly.
    """
    train_df = build_dataframe(train_dir)
    ts_df    = build_dataframe(test_dir)
    valid_df, test_df = train_test_split(
        ts_df, train_size=0.5, shuffle=True, random_state=42
    )

    print(f"\nDataset split:")
    print(f"  Train : {len(train_df)}")
    print(f"  Valid : {len(valid_df)}")
    print(f"  Test  : {len(test_df)}")
    print(f"  Class distribution (train):\n{train_df['labels'].value_counts().to_string()}\n")

    # Training generator — augmentation + rescale
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        horizontal_flip=True,
        rotation_range=15,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )

    # Validation / test generator — ONLY rescale, no augmentation
    eval_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_dataframe(
        train_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=True, batch_size=BATCH_SIZE,
    )
    valid_gen = eval_datagen.flow_from_dataframe(
        valid_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=False, batch_size=BATCH_SIZE,
    )
    test_gen = eval_datagen.flow_from_dataframe(
        test_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=False, batch_size=BATCH_SIZE,
    )

    print("Class indices (ground truth order):", train_gen.class_indices)
    return train_gen, valid_gen, test_gen, test_df


# ── Model ─────────────────────────────────────────────────────────────────
def build_model(num_classes: int = 4):
    """
    EfficientNetB0 + custom head.
    Base starts FROZEN for Phase 1.
    """
    base = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        pooling="max",
    )
    base.trainable = False          # Phase 1: head only

    x = base.output
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.45)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)
    return model, base


# ── Training ──────────────────────────────────────────────────────────────
def train(args):
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, "brain_tumor_clf.h5")

    train_gen, valid_gen, test_gen, test_df = get_generators(
        args.train_dir, args.test_dir
    )
    num_classes = len(train_gen.class_indices)
    model, base = build_model(num_classes)

    # ── Phase 1: train head only ──────────────────────────────────────────
    print("=" * 55)
    print("PHASE 1 — Head only (EfficientNetB0 frozen)  [5 epochs]")
    print("=" * 55)

    model.compile(
        optimizer=Adamax(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    cb_phase1 = [
        ModelCheckpoint(ckpt_path, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=3,
                      restore_best_weights=True, verbose=1),
    ]

    h1 = model.fit(
        train_gen,
        epochs=5,
        validation_data=valid_gen,
        callbacks=cb_phase1,
        verbose=1,
    )

    # ── Phase 2: fine-tune top 30 base layers ─────────────────────────────
    print("\n" + "=" * 55)
    print("PHASE 2 — Fine-tune top 30 base layers  [up to %d epochs]" % args.epochs)
    print("=" * 55)

    base.trainable = True
    for layer in base.layers[:-50]:
        layer.trainable = False

    model.compile(
        optimizer=Adamax(learning_rate=1e-4),   # 10× lower LR
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    cb_phase2 = [
        ModelCheckpoint(ckpt_path, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=5,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                          patience=3, min_lr=1e-7, verbose=1),
    ]

    h2 = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=valid_gen,
        callbacks=cb_phase2,
        verbose=1,
    )

    # ── Evaluation ────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("EVALUATION on held-out test set")
    print("=" * 55)

    test_gen.reset()
    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"Test loss     : {loss:.4f}")
    print(f"Test accuracy : {acc:.4f}")

    test_gen.reset()
    preds  = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes
    names  = list(train_gen.class_indices.keys())

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=names))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    # ── Learning curves ───────────────────────────────────────────────────
    _plot_curves(h1, h2, args.save_dir)

    # ── Sanity check: predict 5 random test images ────────────────────────
    _sanity_check(model, test_df, names)

    print(f"\nBest model saved → {ckpt_path}")
    return model


def _plot_curves(h1, h2, save_dir: str):
    """Merge phase-1 and phase-2 histories and save curves."""
    acc   = h1.history["accuracy"]     + h2.history["accuracy"]
    val_a = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    loss  = h1.history["loss"]         + h2.history["loss"]
    val_l = h1.history["val_loss"]     + h2.history["val_loss"]
    boundary = len(h1.history["accuracy"]) - 1

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, train_v, val_v, title in [
        (axes[0], acc,  val_a, "Accuracy"),
        (axes[1], loss, val_l, "Loss"),
    ]:
        ax.plot(train_v, label="Train")
        ax.plot(val_v,   label="Val")
        ax.axvline(boundary, color="gray", linestyle="--", label="Phase boundary")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()

    plt.tight_layout()
    path = os.path.join(save_dir, "clf_training_curves.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"\nLearning curves saved → {path}")


def _sanity_check(model, test_df: pd.DataFrame, class_names: list):
    """
    Predict on 5 random test images.
    If the model is collapsed, all 5 will show the same class.
    A healthy model should show variety.
    """
    print("\n" + "=" * 55)
    print("SANITY CHECK — 5 random test images")
    print("=" * 55)

    samples = test_df.sample(n=min(5, len(test_df)), random_state=7)
    seen_classes = set()

    for _, row in samples.iterrows():
        img_path  = row["filepaths"]
        true_label = row["labels"]

        # Preprocess exactly as training: resize + rescale to [0,1]
        img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32) / 255.0   # ← matches rescale=1/255
        arr = np.expand_dims(arr, axis=0)                # (1,224,224,3)

        preds      = model.predict(arr, verbose=0)[0]
        pred_idx   = int(np.argmax(preds))
        pred_label = class_names[pred_idx]
        confidence = float(preds[pred_idx])

        seen_classes.add(pred_label)
        status = "✓" if pred_label == true_label else "✗"
        print(f"  {status} True: {true_label:12s} | Pred: {pred_label:12s} | "
              f"Conf: {confidence*100:.1f}% | "
              f"Vector: {[round(float(p),3) for p in preds]}")

    if len(seen_classes) == 1:
        print("\n⚠️  WARNING: Model is still collapsed — all predictions are the same class!")
        print("   Try running retrain.py for a two-phase training approach.")
    else:
        print(f"\n✅ Model is NOT collapsed — predicted {len(seen_classes)} distinct classes.")


# ── Entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    train(args)
