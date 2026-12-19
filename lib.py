"""Fungsi bersama aplikasi diagnosis penyakit tanaman."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model_plant.joblib"
LOGO = BASE / "gambar" / "logo_unindra.png"

LABEL_FITUR = {
    "temperature": "Suhu udara (derajat C)",
    "humidity": "Kelembapan udara (persen)",
    "rainfall": "Curah hujan (mm)",
    "soil_pH": "pH tanah",
}


@st.cache_resource
def muat_model():
    """Muat bundel model. Berhenti dengan pesan bila berkas hilang."""
    if not MODEL_PATH.exists():
        st.error("Model belum tersedia. Jalankan train.py terlebih dahulu ya.")
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def muat_metrik():
    return pd.read_csv(BASE / "hasil_metrik.csv")


def median_kelas(med, fitur, kelas):
    d = med[fitur]
    if kelas in d:
        return float(d[kelas])
    return float(d[str(kelas)])


DISCLAIMER = (
    "Aplikasi demo akademik. Nilai prediksi dan skor metrik berasal dari "
    "dataset lokal 10.000 baris dan bisa berubah bila data berubah. "
    "Hasil ini bukan vonis ahli pertanian dan bukan jaminan nilai tugas "
    "akhir, penilaian tetap wewenang dosen."
)


def disclaimer():
    """Tampilkan disclaimer nilai dan hasil train secara konsisten."""
    st.caption(DISCLAIMER)


def footer():
    """Kaki halaman yang tenang: satu baris kredit penulis."""
    st.caption(
        "Disusun oleh Dia Adinda (NPM 202343500308) untuk tugas proyek "
        "akhir machine learning, Universitas Indraprasta PGRI."
    )
