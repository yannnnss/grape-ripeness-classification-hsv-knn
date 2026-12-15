import cv2
import numpy as np
import os
import joblib

DATASET_DIR = "dataset"
MODEL_PATH = "model_knn.pkl"
IMG_SIZE = (100, 100)

IMAGE_PATH = "dataset/3ripe/cluster03_week16_img04.JPG" 

def extract_features(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, IMG_SIZE)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean = cv2.mean(hsv)[:3]
    std = np.std(hsv.reshape(-1, 3), axis=0)
    return np.concatenate([mean, std])

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"File '{MODEL_PATH}' belum ada. Jalankan train.py dulu!")

model = joblib.load(MODEL_PATH)
categories = sorted([d for d in os.listdir(DATASET_DIR)
                     if os.path.isdir(os.path.join(DATASET_DIR, d))])

feat = extract_features(IMAGE_PATH)
if feat is None:
    raise ValueError(f"Gambar '{IMAGE_PATH}' gagal dibaca. Pastikan nama file benar.")

feat = np.array(feat).reshape(1, -1)
pred = model.predict(feat)[0]
proba = model.predict_proba(feat)[0]

print("=" * 40)
print(f"Gambar Uji : {IMAGE_PATH}")
print(f"Prediksi   : {categories[pred]}")
print("-" * 40)
for cat, p in sorted(zip(categories, proba), key=lambda x: -x[1]):
    print(f"  {cat:10s}: {p*100:.2f}%")
print("=" * 40)