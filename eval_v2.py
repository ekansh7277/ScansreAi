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

CKPT     = r"checkpoints\brain_tumor_clf_v2.h5"
TEST_DIR = r"C:\Users\ekans\Desktop\archive\Testing"
IMG_SIZE = (224, 224)

model = tf.keras.models.load_model(CKPT)
names = sorted(os.listdir(TEST_DIR))

correct, total = 0, 0
per_class = {n: {"correct": 0, "total": 0} for n in names}

for cls in names:
    folder = os.path.join(TEST_DIR, cls)
    for fname in os.listdir(folder):
        img_path = os.path.join(folder, fname)
        try:
            img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
            arr = np.expand_dims(np.array(img, dtype=np.float32), 0)
            preds = model.predict(arr, verbose=0)[0]
            pred = names[int(np.argmax(preds))]
            per_class[cls]["total"] += 1
            total += 1
            if pred == cls:
                per_class[cls]["correct"] += 1
                correct += 1
        except Exception:
            pass

print(f"\nOverall accuracy: {correct}/{total} = {correct/total*100:.2f}%\n")
print(f"{'Class':<14} {'Correct':>8} {'Total':>7} {'Acc':>8}")
print("-" * 40)
for cls in names:
    c, t = per_class[cls]["correct"], per_class[cls]["total"]
    print(f"{cls:<14} {c:>8} {t:>7} {c/t*100:>7.1f}%")
