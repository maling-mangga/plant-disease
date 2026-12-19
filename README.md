# Rimba Sekar: Diagnosis Penyakit Tanaman

[![test](https://github.com/maling-mangga/plant-disease/actions/workflows/test.yml/badge.svg)](https://github.com/maling-mangga/plant-disease/actions/workflows/test.yml)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit)](https://penyakit-tanaman-v2.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)](https://www.python.org/)

Aplikasi web untuk mendiagnosis penyakit tanaman dari kondisi
lingkungan: suhu udara, kelembapan udara, curah hujan, dan pH tanah.
Dibuat sebagai tugas proyek akhir machine learning.

**Demo:** https://penyakit-tanaman-v2.streamlit.app/

**Penulis:** Dia Adinda | **NPM:** 202343500308 |
**Kampus:** Universitas Indraprasta PGRI

## Cara jalan cepat

```bash
pip install -r requirements.txt
streamlit run app.py
```

Lalu buka alamat lokal yang tampil di terminal (biasanya
http://localhost:8501). Model terlatih (`model_plant.joblib`)
sudah termasuk di repo sehingga aplikasi langsung jalan.

## Cara kembang (latih, test, makalah)

```bash
pip install -r requirements-dev.txt
python train.py            # latih ulang model + gambar evaluasi
pytest tests/ -q           # test aplikasi
python buat_makalah.py     # generate ulang makalah DOCX + PDF
```

## Isi folder

- `app.py` dan `app_pages/` berisi aplikasi Streamlit 4 halaman
  (Tentang, Diagnosis, Insight Model, Referensi) dengan navigasi
  adaptif: bar atas di desktop, laci samping di layar sempit.
- `DESIGN.md` berisi arah visual Rimba Sekar versi tenang: palet,
  tipografi, dan alasan tiap keputusan normalisasi.
- `lib.py` berisi fungsi bersama (muat model, metrik, footer).
  Tanpa CSS kustom dan tanpa efek visual.
- `gambar/logo_unindra.png` adalah logo kampus yang tampil di bar
  aplikasi dan halaman Tentang.
- `train.py` melatih dan mengevaluasi model, lalu menyimpan
  `model_plant.joblib`, `hasil_metrik.csv`,
  `hasil_perbandingan_cv.csv`, dan 5 gambar di `gambar/`.
- `plant_disease_dataset.csv` berisi 10.000 baris data (4 fitur
  numerik, target biner `disease_present`: 0 sehat, 1 sakit).
- `tests/test_app.py` berisi test otomatis aplikasi.
- `requirements-dev.txt` berisi dependensi latih, test, dan makalah.
- `.github/workflows/test.yml` menjalankan test otomatis tiap push.
- `LICENSE` berisi lisensi MIT proyek.

## Desain singkat

Identitas hutan yang tenang: latar krem lumut `#F6F1E3`, teks
rimba malam `#1C2E25`, daun hutan `#2F5D3A`, dan satu aksen
kunang tua `#6F5600`. Heading memakai Playfair Display, isi
memakai Inter. Tanpa CSS kustom, tanpa partikel, tanpa animasi.
Nuansa hutan hanya lewat warna tema, ikon Material, dan susunan
yang lega. Halaman Diagnosis memakai form plus tombol Prediksi,
halaman Insight menampilkan 5 plot runut ke bawah. Detail ada di `DESIGN.md`.

## Metode singkat

Data dibagi 80 persen latih dan 20 persen test secara stratified.
Pipeline memakai imputer median plus scaler, lalu 4 model
dibandingkan dengan F1 validasi silang 5 lipat: LogisticRegression,
RandomForest, GradientBoosting, dan KNN. Kelas minoritas hanya
24,1 persen sehingga dipakai `class_weight="balanced"`.
Tuning memakai GridSearchCV untuk LogisticRegression (alpha dan
l1_ratio gaya sklearn 1.10, dengan fallback C dan penalty untuk
sklearn lama) serta KNN, lalu RandomizedSearchCV 12 iterasi untuk
RandomForest dan GradientBoosting. Ambang keputusan dipilih dari
kurva presisi recall hasil validasi silang pada F1 maksimum.

## Hasil

Model terbaik adalah **RandomForest** (F1 validasi silang 0,687).
Pada data test dengan ambang 0,54: akurasi **0,869**, presisi
**0,749**, recall **0,683**, F1 **0,714**, ROC AUC **0,826**.
Cek kewarasan lolos: median kondisi sehat diprediksi sehat
(peluang sakit 0,291) dan median kondisi sakit diprediksi sakit
(peluang sakit 0,942).

Catatan jujur: ini model demo untuk belajar, bukan pengganti
diagnosis ahli pertanian.

## Disclaimer nilai dan hasil train

Keputusan saat ini: tetap memakai dataset lokal 10.000 baris,
tanpa merge data internet. Nilai prediksi dan skor metrik
(akurasi, presisi, recall, F1, ROC AUC) diukur pada split test
20 persen dengan seed 42 dan bisa berubah bila data, split,
atau seed berubah. Hasil train bukan jaminan nilai tugas akhir,
penilaian tetap wewenang dosen. Rencana upgrade dataset hanya
sebagai roadmap di `ROADMAP_DATASET.md`, tidak dieksekusi tanpa
persetujuan tertulis pemilik.
