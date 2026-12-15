# grape-ripeness-classification-hsv-knn
Klasifikasi kematangan buah anggur (muda, setengah matang, matang) menggunakan fitur warna HSV dan algoritma K-Nearest Neighbor (KNN), dilengkapi antarmuka web Streamlit. Tugas mata kuliah Pengolahan Citra Digital.

# 🍇 Grape Ripeness Classification (HSV + KNN)

Klasifikasi kematangan buah anggur — **muda (`1unripe`)**, **setengah matang (`2mid_ripe`)**, dan **matang (`3ripe`)** — menggunakan ekstraksi fitur warna HSV dan algoritma K-Nearest Neighbor (KNN), dilengkapi antarmuka web berbasis Streamlit.

> Tugas Mandiri Mata Kuliah Pengolahan Citra Digital (22TIF0262)  
> Program Studi Teknik Informatika S1 — Semester V

## 👤 Identitas
- **Nama:** Rovian Dia Usofa
- **NIM:** 241011401241
- **Dosen:** Patricia Octavia

## ✨ Fitur
- Ekstraksi fitur warna HSV (mean & standard deviation) — 6 dimensi fitur
- Klasifikasi dengan K-Nearest Neighbor (K = 3)
- Evaluasi model: akurasi, classification report, confusion matrix
- Prediksi gambar tunggal via CLI (`predict.py`)
- **Bonus:** Antarmuka web interaktif dengan Streamlit (`app.py`)

## 🗂️ Struktur Proyek
```text
.
├── dataset/
│   ├── 1unripe/       # 60 gambar anggur muda
│   ├── 2mid_ripe/     # 60 gambar anggur setengah matang
│   └── 3ripe/         # 60 gambar anggur matang
├── train.py           # Pelatihan & evaluasi model
├── predict.py         # Prediksi satu gambar
├── app.py             # Web interface (Streamlit)
├── requirements.txt
├── model_knn.pkl      # Model hasil pelatihan
├── confusion_matrix.png
└── README.md
