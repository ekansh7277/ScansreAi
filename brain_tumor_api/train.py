"""
train.py — Training script for the Brain Tumor Classifier.

Usage
-----
    py -3.13 train.py \\
        --train_dir  C:/path/to/Training \\
        --test_dir   C:/path/to/Testing  \\
        --epochs     20                  \\
        --batch_size 16                  \\
        --output     ../checkpoints/brain_tumor_clf.h5

Dataset layout expected
-----------------------
    Training/
        glioma/       *.jpg …
        meningioma/   *.jpg …
        notumor/      *.jpg …
        pituitary/    *.jpg …
    Testing/          (same structure)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")           # non-interactive backend — no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import IMG_SIZE, build_model


# ── Data helpers ─────────────────────────────────────────────────────────────

def _build_dataframe(root_dir: str) -> pd.DataFrame:
    """Walk *root_dir* and return a DataFrame with columns [filepaths, labels]."""
    filepaths, labels = [], []
    for label in os.listdir(root_dir):
        folder = os.path.join(root_dir, label)
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            filepaths.append(os.path.join(folder, fname))
            labels.append(label)
    return pd.DataFrame({"filepaths": filepaths, "labels": labels})


def get_generators(train_dir: str, test_dir: str, batch_size: int):
    """
    Build train / validation / test generators.

    The test split from *test_dir* is divided 50/50 into validation and test.
    No augmentation is applied (mirrors the original notebook).
    """
    train_df = _build_dataframe(train_dir)
    ts_df    = _build_dataframe(test_dir)
    valid_df, test_df = train_test_split(
        ts_df, train_size=0.5, shuffle=True, random_state=123
    )

    gen = ImageDataGenerator()

    train_gen = gen.flow_from_dataframe(
        train_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=True, batch_size=batch_size,
    )
    valid_gen = gen.flow_from_dataframe(
        valid_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=True, batch_size=batch_size,
    )
    test_gen = gen.flow_from_dataframe(
        test_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=False, batch_size=batch_size,
    )
    return train_gen, valid_gen, test_gen


# ── Training ─────────────────────────────────────────────────────────────────

def train(train_dir: str, test_dir: str, epochs: int, batch_size: int, output: str):
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)

    train_gen, valid_gen, test_gen = get_generators(train_dir, test_dir, batch_size)

    model = build_model(num_classes=len(train_gen.class_indices))

    callbacks = [
        ModelCheckpoint(
            output, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=valid_gen,
        callbacks=callbacks,
    )

    # ── Evaluation ───────────────────────────────────────────────────────────
    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"\nTest  loss: {loss:.4f}  |  Test accuracy: {acc:.4f}")

    # ── Learning curves ──────────────────────────────────────────────────────
    _plot_history(history, output)

    print(f"\nBest model saved to: {output}")


def _plot_history(history, checkpoint_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"],     label="train")
    axes[0].plot(history.history["val_accuracy"], label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"],     label="train")
    axes[1].plot(history.history["val_loss"], label="val")
    axes[1].set_title("Loss")
    axes[1].legend()

    plot_path = checkpoint_path.replace(".h5", "_curves.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    print(f"Learning curves saved to: {plot_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Brain Tumor Classifier")
    parser.add_argument("--train_dir",  required=True,  help="Path to Training folder")
    parser.add_argument("--test_dir",   required=True,  help="Path to Testing folder")
    parser.add_argument("--epochs",     type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--output",
        default=os.path.join("..", "checkpoints", "brain_tumor_clf.h5"),
        help="Where to save the best model (.h5)",
    )
    args = parser.parse_args()

    train(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output=args.output,
    )
