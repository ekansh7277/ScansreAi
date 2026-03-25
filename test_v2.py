import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image

@tf.keras.utils.register_keras_serializable()
class EfficientNetPreprocess(Layer):
    def call(self, x):
        return preprocess_input(x)

CKPT      = r"checkpoints\brain_tumor_clf_v2.h5"
TRAIN_DIR = r"C:\Users\ekans\Desktop\archive\Training"
IMG_SIZE  = (224, 224)

model = tf.keras.models.load_model(CKPT)
names = sorted(os.listdir(TRAIN_DIR))
print("CLASS ORDER:", names, "\n")

for cls in names:
    folder   = os.path.join(TRAIN_DIR, cls)
    img_path = os.path.join(folder, os.listdir(folder)[0])
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32), 0)
    preds = model.predict(arr, verbose=0)[0]
    idx   = int(np.argmax(preds))
    status = "OK   " if names[idx] == cls else "WRONG"
    print(f"[{status}] True: {cls:12s} | Pred: {names[idx]:12s} | Conf: {preds[idx]*100:.1f}% | {[round(float(p),3) for p in preds]}")
