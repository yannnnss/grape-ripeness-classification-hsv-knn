import cv2
import numpy as np
import os
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

DATASET_DIR = "dataset"
IMG_SIZE = (100, 100)
TEST_SIZE = 0.2
K_NEIGHBORS = 3
MODEL_PATH = "model_knn.pkl"

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, IMG_SIZE)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean = cv2.mean(hsv)[:3]
    std = np.std(hsv.reshape(-1, 3), axis=0)
    return np.concatenate([mean, std])  # 6 dimensi fitur

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError("Folder dataset tidak ditemukan.")

categories = sorted([d for d in os.listdir(DATASET_DIR)
                     if os.path.isdir(os.path.join(DATASET_DIR, d))])
print(f"Kategori ditemukan: {categories}")

X, y = [], []
for label, cat in enumerate(categories):
    folder = os.path.join(DATASET_DIR, cat)
    files = [f for f in os.listdir(folder)
             if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    print(f"  - {cat}: {len(files)} gambar")
    
    for f in files:
        feat = extract_features(os.path.join(folder, f))
        if feat is not None:
            X.append(feat)
            y.append(label)

X = np.array(X)
y = np.array(y)
print(f"Total gambar berhasil dimuat: {len(X)}")

if len(X) == 0:
    raise ValueError("Tidak ada gambar yang berhasil dibaca. Cek ekstensi file.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=42, stratify=y
)

print(f"\nData training: {len(X_train)} | Data testing: {len(X_test)}")

model = KNeighborsClassifier(n_neighbors=K_NEIGHBORS)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAkurasi Model: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=categories, zero_division=0))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
plt.title("Confusion Matrix - Kematangan Anggur")
plt.colorbar()
tick = np.arange(len(categories))
plt.xticks(tick, categories, rotation=45)
plt.yticks(tick, categories)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                 color="white" if cm[i, j] > cm.max()/2 else "black")
plt.ylabel("Aktual")
plt.xlabel("Prediksi")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("\nGrafik confusion matrix disimpan sebagai 'confusion_matrix.png'")

joblib.dump(model, MODEL_PATH)
print(f"Model disimpan sebagai '{MODEL_PATH}'")