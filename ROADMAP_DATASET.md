# Roadmap upgrade dataset (rencana saja, belum dieksekusi)

Status: TETAP DATASET LOKAL. Dokumen ini hanya rencana. Dilarang merge tanpa
persetujuan tertulis Dia Adinda, karena menyangkut data nilai tugas akhir.

Dataset aktif: `plant_disease_dataset.csv`, 10.000 baris, 4 fitur numerik
(temperature, humidity, rainfall, soil_pH) dan target biner disease_present
(0 sehat 7590, 1 sakit 2410). Model aktif: RandomForest, ambang PR 0.54,
akurasi test 0.869, F1 0.714, ROC AUC 0.826.

## Prinsip merge yang aman

1. Skema selaras dulu: nama fitur, satuan, dan rentang harus sama atau bisa
   dipetakan tanpa tebak-tebakan.
2. Label selaras: target harus biner sehat/sakit, atau bisa dibinerisasi
   dengan aturan tertulis (misal nama penyakit kosong = sehat).
3. Satuan harmonis: suhu derajat C, kelembapan persen, hujan mm, pH 0-14.
   Rentang di luar itu wajib audit, bukan langsung clip.
4. Dedup dan deteksi bocor: pastikan tidak ada baris ganda lintas sumber
   dan tidak ada bocor train/test saat split ulang.
5. Rekam versi: dataset gabungan disimpan sebagai berkas baru
   `plant_disease_dataset_v2.csv` plus catatan sumber, tanggal, dan skrip
   merge. Berkas v1 tidak ditimpa.
6. Ulangi train penuh dan revisi makalah bila metrik berubah.

## Kandidat level 1: skema paling selaras (layak diaudit)

1. Potato Leaf Disease Based on Weather Details (Kaggle, tamima1530)
   - Klaim: sekitar 4020 baris cuaca (temperature, humidity, wind speed,
     visibility, pressure) plus kolom penyakit.
   - Kecocokan: inti suhu dan kelembapan sama, perlu cek kolom hujan, pH,
     dan definisi label.
   - Tautan: https://www.kaggle.com/datasets/tamima1530/potato-leaf-disease-based-on-weather-details
   - Langkah audit: unduh CSV, cetak header dan describe, petakan ke 4 fitur.

2. Plant Disease Classification (Kaggle, turakut)
   - Klaim: prediksi penyakit tanaman dari faktor lingkungan (tabular).
   - Kecocokan: disebut tabular lingkungan, kemungkinan selaras. Skema
     pasti baru terlihat setelah unduh karena halaman Kaggle butuh login.
   - Tautan: https://www.kaggle.com/datasets/turakut/plant-disease-classification
   - Langkah audit: unduh, bandingkan header dengan v1, tolak bila beda
     modalitas (citra).

3. Maize dataset (GitHub, saun09)
   - Skema terkonfirmasi: Minimum/Maximum Temperature, Humidity, Rainfall,
     Soil Ph range, plus Disease Name dan Symptoms.
   - Kecocokan: bisa diagregasi jadi temperature = rerata min-max,
     begitu juga humidity dan rainfall, soil_pH = rerata range pH,
     label = 1 bila Disease Name terisi.
   - Risiko: data agregat per kondisi tanam, bukan observasi harian,
     sebaran bisa sempit dan bias ke jagung Dharwad.
   - Tautan: https://github.com/saun09/Crop-Disease-and-Prediction-Managment-System/blob/main/maize_dataset.csv

## Kandidat level 2: perlu rekayasa fitur (tidak direct merge)

4. Crop Recommendation (Kaggle, aksahaha)
   - Isi: N, P, K, temperature, humidity, pH, rainfall, label nama tanaman.
   - Nilai: sebaran iklim dan tanah bisa dipakai untuk cek kewajaran
     rentang v1, bukan untuk label sakit. Merge langsung dilarang karena
     target beda (nama tanaman vs sehat/sakit).
   - Tautan: https://www.kaggle.com/datasets/aksahaha/crop-recommendation

5. Grapevine Diseases, Plant Health Dataset, Papaya soil records (Kaggle)
   - Status: perlu audit header satu per satu. Papaya punya rekaman tanah
     plus citra daun (multimodal), hanya kolom tanah yang relevan.
   - Tautan awal:
     https://www.kaggle.com/datasets/saidkomilms/grapevine-diseases/data
     https://www.kaggle.com/datasets/manutrex78/plant-healt-dataset/data

## Tidak disarankan untuk merge langsung

- UCI Soybean Large/Small: 35 atribut kategorikal, 19 kelas penyakit
  kedelai. Beda skema total, hanya relevan bila proyek pindah ke
  multi-kelas kategorikal.
  http://archive.ics.uci.edu/dataset/90/soybean+large
- UCI Rice Leaf Diseases: 120 citra daun (3 kelas x 40). Beda modalitas,
  butuh CNN, bukan RandomForest tabular.
  https://archive.ics.uci.edu/dataset/486/rice+leaf+diseases
- PlantVillage dan sejenisnya: citra daun skala besar, sama tidak cocok
  untuk pipeline tabular saat ini.

## Rencana eksekusi bila disetujui (bertahap)

Tahap 0: persetujuan. Pemilik memilih 1 kandidat level 1 secara tertulis.
Tahap 1: audit. Unduh kandidat, simpan mentah di `data_mentah/`, cetak
shape, header, describe, value_counts label, dan persen null.
Tahap 2: harmonisasi. Tulis `merge_plan_<sumber>.md` berisi tabel mapping
kolom sumber ke 4 fitur v1 plus aturan binerisasi label dan konversi satuan.
Tahap 3: gabung. Buat `plant_disease_dataset_v2.csv` via skrip
`merge_dataset.py` yang bisa diulang: baca v1 + kandidat, mapping, dedup,
tulis v2 plus `merge_log.csv` (asal baris per sumber).
Tahap 4: train ulang. Salin `train.py` ke `train_v2.py` dengan DATA menunjuk
v2, jalankan, bandingkan metrik v1 vs v2 di tabel yang sama.
Tahap 5: revisi dokumen. Perbarui README Hasil, DESIGN bila perlu, makalah,
  dan presentasi. Sebutkan v2 sebagai dataset baru, bukan tambalan diam-diam.
Tahap 6: arsip. Simpan model v1 sebagai `model_plant_v1.joblib` sebelum
menimpa `model_plant.joblib`, agar nilai demo lama bisa direproduksi.

## Kriteria tolak merge

- Satuan tidak jelas atau label tidak bisa dibinerisasi tanpa asumsi liar.
- Kandidat menambah kurang dari 500 baris valid setelah cleaning.
- F1 CV turun lebih dari 0.05 tanpa penjelasan distribusi yang masuk akal.
- Sumber tidak mencantumkan lisensi atau melarang redistribusi.

## Jejak keputusan

- 2026-12-19: pemilik memilih tetap dataset lokal, tambah disclaimer,
  roadmap ditulis tanpa eksekusi merge.
