"""
finetune3.py — Continue from v2 checkpoint, full unfreeze, very low LR.
Targets glioma/meningioma confusion by training longer with stronger augmentation.
"""
import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image

@tf.keras.utils.register_keras_serializable()
class EfficientNetPreprocess(Layer):
    def call(self, x):
        return preprocess_input(x)

CKPT      = r"checkpoints\brain_tumor_clf_v2.h5"
TRAIN_DIR = r"C:\Users\ekans\Desktop\archive\Training"
TEST_DIR  = r"C:\Users\ekans\Desktop\archive\Testing"
IMG_SIZE  = (224, 224)
BATCH     = 16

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

# Stronger augmentation to help with glioma/meningioma confusion
train_gen = ImageDataGenerator(
    horizontal_flip=True, vertical_flip=True,
    rotation_range=20, zoom_range=0.2,
    width_shift_range=0.15, height_shift_range=0.15,
    brightness_range=[0.7, 1.3], shear_range=0.1,
    fill_mode="nearest"
).flow_from_dataframe(train_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=True)

eval_gen = ImageDataGenerator()
valid_gen = eval_gen.flow_from_dataframe(valid_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=False)
test_gen = eval_gen.flow_from_dataframe(test_df, x_col="filepaths", y_col="labels",
    target_size=IMG_SIZE, class_mode="categorical", batch_size=BATCH, shuffle=False)

print("Class indices:", train_gen.class_indices)

# Load v2 and unfreeze everything
print(f"\nLoading: {CKPT}")
model = tf.keras.models.load_model(CKPT)
model.trainable = True

model.compile(optimizer=Adamax(2e-5), loss="categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    ModelCheckpoint(CKPT, monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-8, verbose=1),
]

model.fit(train_gen, epochs=40, validation_data=valid_gen, callbacks=callbacks, verbose=1)

# Evaluate
test_gen.reset()
loss, acc = model.evaluate(test_gen, verbose=0)
print(f"\nTest accuracy: {acc:.4f}  |  Test loss: {loss:.4f}")

# Sanity check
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
