import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
import numpy as np
from PIL import Image

CKPT      = r'c:\Users\ekans\Desktop\ScanSureAI-main\ScanSureAI-main\checkpoints\brain_tumor_clf.h5'
TRAIN_DIR = r'C:\Users\ekans\Desktop\archive\Training'

m = tf.keras.models.load_model(CKPT)
folders = sorted(os.listdir(TRAIN_DIR))
print('CLASS ORDER:', folders)
print()

for cls in folders:
    folder   = os.path.join(TRAIN_DIR, cls)
    img_file = os.listdir(folder)[0]
    img_path = os.path.join(folder, img_file)

    img = Image.open(img_path).convert('RGB').resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = m.predict(arr, verbose=0)[0]
    idx   = int(np.argmax(preds))

    print(f'[TRUE: {cls}]')
    print(f'  raw preds : {[round(float(p),4) for p in preds]}')
    print(f'  predicted : {folders[idx]}  (conf={round(float(preds[idx]),4)})')
    print()
