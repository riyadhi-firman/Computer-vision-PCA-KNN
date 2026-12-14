# FruitVision — PCA + KNN

Aplikasi web Streamlit untuk klasifikasi citra buah menggunakan PCA dan K-Nearest Neighbor. Kelas yang digunakan:

- Jeruk mandarin
- Jeruk nipis
- Stroberi

Implementasi mengikuti konteks penelitian Saputra & Ramadhanu (2025), dengan fitur warna, tekstur GLCM, bentuk eccentricity, PCA, dan KNN.

## Demo dan repository

- Repository: https://github.com/riyadhi-firman/Computer-vision-PCA-KNN
- Jalankan lokal dengan Python 3.10–3.13.

## Fitur aplikasi

- Ringkasan akurasi, jumlah citra, jumlah kelas, dan komponen PCA.
- Eksplorasi citra asli, mask segmentasi, dan objek hasil segmentasi.
- Prediksi citra baru melalui unggah JPG, JPEG, atau PNG.
- Evaluasi precision, recall, F1-score, accuracy, dan confusion matrix.
- Pilihan evaluasi Holdout 20% atau LOOCV.
- Konfigurasi nilai K dan persentase variansi PCA melalui sidebar.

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

PowerShell Windows:

```powershell
cd C:\KULIAH\DM
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jika tidak ingin mengaktifkan environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka `http://localhost:8501` setelah server berjalan.

## Alur metode

1. Citra diubah ke ukuran 128 × 128.
2. Segmentasi memakai Otsu; HSV menjadi fallback jika mask terlalu luas.
3. Morfologi opening/closing dan connected component memilih objek terbesar.
4. Fitur: mean/std RGB, mean/std HSV, GLCM, dan eccentricity.
5. StandardScaler → PCA → KNN berbobot jarak.
6. Evaluasi: holdout stratified atau LOOCV.

## Cara penggunaan

1. Masukkan citra ke subfolder sesuai kelas.
2. Jalankan aplikasi.
3. Isi `Folder dataset` dengan `dataset`.
4. Pilih nilai `K` dan variansi PCA.
5. Pilih metode evaluasi.
6. Klik **Jalankan analisis**.
7. Periksa mask pada tab **Eksplorasi fitur**.
8. Uji citra baru pada tab **Prediksi citra**.

## Rekomendasi dataset

- Minimal 2 citra valid per kelas agar evaluasi dapat berjalan.
- Idealnya 10–30 citra per kelas.
- Gunakan variasi pencahayaan, ukuran, sudut, dan latar.
- Pastikan buah terlihat jelas dan file dapat dibaca.
- Untuk dataset kecil, gunakan LOOCV.
- Untuk dataset lebih besar, bandingkan Holdout dan LOOCV.

## Catatan metodologis

- Holdout cocok untuk inspeksi cepat; LOOCV lebih relevan untuk dataset kecil.
- PCA `0.95` mempertahankan minimal 95% variansi, bukan jumlah komponen tetap.
- Hasil dapat berubah jika pencahayaan, latar, jumlah data, atau kualitas segmentasi berubah.
- Confusion matrix menunjukkan pasangan kelas yang sering tertukar.
- Artikel acuan dan aplikasi ini tidak otomatis memiliki dataset atau parameter identik; perbandingan harus menyebutkan perbedaan tersebut.
- Jangan menyimpulkan performa umum hanya dari dataset kecil.

## Troubleshooting

### `streamlit` tidak dikenali

Gunakan:

```powershell
python -m streamlit run app.py
```

### Execution Policy memblokir aktivasi

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Kelas terlalu sedikit

Pastikan setiap folder kelas memiliki minimal 2 citra yang berhasil dibaca dan disegmentasi. Jika citra gagal diproses, periksa tab **Eksplorasi fitur**, format file, pencahayaan, dan latar.

### Holdout gagal karena jumlah data uji

Tambahkan citra hingga setiap kelas memiliki beberapa sampel. Gunakan LOOCV untuk dataset kecil.

## Struktur proyek

```text
.
├── app.py
├── README.md
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── dataset/
│   ├── jeruk_mandarin/
│   ├── jeruk_nipis/
│   └── stroberi/
└── src/
    ├── data_loader.py
    ├── evaluate.py
    ├── features.py
    ├── pca_knn.py
    └── preprocessing.py
```

## Teknologi

- Python 3.10+
- Streamlit
- OpenCV
- NumPy dan Pandas
- scikit-image
- scikit-learn
- Matplotlib dan Seaborn

## Referensi

Saputra, R., & Ramadhanu, A. (2025). Klasifikasi Citra Buah Jeruk Mandarin, Jeruk Nipis, dan Stroberi Menggunakan Algoritma PCA dan Metode K-Nearest Neighbor (KNN). *JPG: Jurnal Pendidikan Guru, 6*(1), 162–172.
