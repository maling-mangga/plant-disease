# DESIGN.md: Rimba Sekar (tenang, normal)

Arah visual aplikasi diagnosis penyakit tanaman milik Dia Adinda (NPM 202343500308).
Revisi normalisasi: semua efek visual dihapus, nuansa hutan hanya lewat tema
warna, ikon, dan susunan yang lega.

## Identitas

Rimba Sekar: pagi yang tenang di tepi hutan. Suasana dewasa dan jujur seperti
label herbarium. Nada bicara Indonesia yang lembut, tanpa buzzword dan tanpa
emoji. Tidak ada animasi, partikel, glow, atau CSS kustom.

## Keputusan normalisasi

1. Tanpa CSS kustom dan tanpa partikel. `lib.py` hanya berisi fungsi muat
   model dan metrik plus footer satu baris. Dulu ada kunang dua lapis dan
   daun jatuh murni CSS, sekarang dihapus total agar halaman ringan dan
   tidak bergerak.
2. Tema hanya lewat `.streamlit/config.toml`. Warna, font, radius, dan
   padding diatur di config, bukan lewat `st.html` atau `st.markdown` HTML.
3. Layout `centered` agar bacaan nyaman. Navigasi tetap `position="top"`
   bawaan Streamlit: bar atas di desktop, laci di mobile secara otomatis.
4. Diagnosis memakai `st.form` plus tombol `Prediksi kondisi tanaman`.
   Slider tidak langsung memprediksi, prediksi hanya jalan saat tombol
   ditekan. Hasil memakai `st.badge` bawaan, bukan HTML kustom.
5. Insight menampilkan 5 plot runut ke bawah agar mudah dibaca berurutan.
   Tabel metrik tetap di atas sebagai ringkasan.
6. Kartu memakai `st.container(border=True)` dan `st.metric(border=True)`
   bawaan. Tidak ada radius lengkung istimewa atau pembatas sulur.

## Palet (3 core + 1 aksen, lewat config)

Core:

1. Rimba Malam `#1C2E25`, teks dan heading.
2. Krem Lumut `#F6F1E3`, latar utama.
3. Daun Hutan `#2F5D3A`, tombol utama dan status sehat.

Aksen:

4. Kunang Tua `#6F5600`, tautan dan badge sakit.

Status memakai `st.badge` bawaan: hijau untuk SEHAT, oranye untuk SAKIT,
selalu ditemani ikon dan kata, bukan warna saja.

## Tipografi

Playfair Display untuk heading, Inter untuk isi dan angka. Alasan: Playfair
memberi suara editorial seperti judul katalog hutan, Inter menjaga angka
metrik, slider, dan tabel tetap jernih di ukuran kecil.

## Nuansa hutan tanpa efek

1. Warna hutan di tema: hijau rimba, krem kabut, emas tua.
2. Ikon Material yang relevan saja (forest, stethoscope, spa, sick,
   bar_chart, local_florist, eco, dataset, menu_book, download).
3. Logo UNINDRA di bar aplikasi dan halaman Tentang.
4. Salinan Indonesia yang manis dan menenangkan, tanpa klaim besar.

## Dials

ENERGY 1: tenang dan stabil, tidak ada yang bergerak.
RHYTHM 2: konsisten dengan jeda. Tentang ringkas, Diagnosis perkakas
berformulir, Insight padat data runut ke bawah, Referensi berupa daftar.
MOTION 0: tanpa animasi sama sekali.
