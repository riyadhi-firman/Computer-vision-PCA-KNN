# FruitVision — PCA + KNN

Aplikasi Streamlit untuk klasifikasi citra jeruk mandarin, jeruk nipis, dan stroberi. Implementasi mengikuti konteks penelitian Saputra & Ramadhanu (2025), dengan fitur warna, tekstur GLCM, bentuk eccentricity, PCA, dan KNN.

## Asumsi dataset

Folder dataset memakai struktur:

```text
dataset/
├── jeruk_mandarin/
├── jeruk_nipis/
└── stroberi/
```

Setiap folder berisi `.jpg`, `.jpeg`, `.png`, atau `.bmp`. Nama folder menjadi label kelas.

## Instalasi dan menjalankan

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Alur metode

1. Citra diubah ke ukuran 128 × 128.
2. Segmentasi memakai Otsu; HSV menjadi fallback jika mask terlalu luas.
3. Morfologi opening/closing dan connected component memilih objek terbesar.
4. Fitur: mean/std RGB, mean/std HSV, GLCM, dan eccentricity.
5. StandardScaler → PCA → KNN berbobot jarak.
6. Evaluasi: holdout stratified atau LOOCV.

## Catatan metodologis

- Holdout cocok untuk inspeksi cepat; LOOCV lebih relevan untuk dataset kecil.
- PCA `0.95` mempertahankan minimal 95% variansi, bukan jumlah komponen tetap.
- Hasil dapat berubah jika pencahayaan, latar, jumlah data, atau kualitas segmentasi berubah.
- Artikel acuan dan aplikasi ini tidak otomatis memiliki dataset atau parameter identik; perbandingan harus menyebutkan perbedaan tersebut.

## Struktur proyek

`app.py`, `src/data_loader.py`, `src/preprocessing.py`, `src/features.py`, `src/pca_knn.py`, `src/evaluate.py`, `requirements.txt`.
