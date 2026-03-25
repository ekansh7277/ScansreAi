"""
data_loader_clf.py — Brain Tumor Classifier (TensorFlow)
Loads Brain Tumor MRI Dataset (4 classes: glioma, meningioma, pituitary, notumor)
from a folder structure:
    dataset/
    ├── Training/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── notumor/
    │   └── pituitary/
    └── Testing/
        ├── glioma/
        ...
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator


IMG_SIZE   = (224, 224)
BATCH_SIZE = 16
CHANNELS   = 3


def build_dataframe(data_dir):
    filepaths, labels = [], []
    for label in os.listdir(data_dir):
        folder = os.path.join(data_dir, label)
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            filepaths.append(os.path.join(folder, fname))
            labels.append(label)
    return pd.DataFrame({"filepaths": filepaths, "labels": labels})


def get_generators(train_data_dir, test_data_dir):
    train_df = build_dataframe(train_data_dir)
    ts_df    = build_dataframe(test_data_dir)
    valid_df, test_df = train_test_split(ts_df, train_size=0.5, shuffle=True, random_state=123)

    tr_gen = ImageDataGenerator()
    ts_gen = ImageDataGenerator()

    train_gen = tr_gen.flow_from_dataframe(
        train_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=True, batch_size=BATCH_SIZE
    )
    valid_gen = ts_gen.flow_from_dataframe(
        valid_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=True, batch_size=BATCH_SIZE
    )
    test_gen = ts_gen.flow_from_dataframe(
        test_df, x_col="filepaths", y_col="labels",
        target_size=IMG_SIZE, class_mode="categorical",
        color_mode="rgb", shuffle=False, batch_size=BATCH_SIZE
    )
    return train_gen, valid_gen, test_gen, train_df, valid_df, test_df
