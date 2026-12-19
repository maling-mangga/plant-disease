"""Halaman Referensi: sumber data, tautan, dan unduhan berkas."""
import streamlit as st

from lib import BASE, footer, muat_model

st.header("Dari mana semua ini berasal?", icon=":material/local_florist:")
st.caption(
    "Sumber dataset, pustaka machine learning yang dipakai, dan unduhan "
    "berkas CSV serta model terlatih."
)

bundel = muat_model()

with st.container(border=True):
    st.subheader("Dataset", icon=":material/dataset:")
    st.markdown(
        "Berkas **plant_disease_dataset.csv** berisi 10.000 baris data: empat "
        "fitur numerik (suhu udara, kelembapan udara, curah hujan, pH tanah) "
        "dan target biner **disease_present** (0 sehat, 1 sakit). Data "
        "dibagi 80 persen latih dan 20 persen test secara stratified."
    )

st.subheader("Tautan pustaka", icon=":material/menu_book:")
st.markdown(
    "- [Dokumentasi scikit-learn](https://scikit-learn.org/stable/) untuk "
    "model klasifikasi dan validasi silang\n"
    "- [Dokumentasi Streamlit](https://docs.streamlit.io/) untuk aplikasi web\n"
    "- [Dokumentasi pandas](https://pandas.pydata.org/docs/) untuk olah data"
)

st.subheader("Unduhan berkas", icon=":material/download:")
tombol = [
    (
        "Unduh dataset (CSV)",
        "plant_disease_dataset.csv",
        "plant_disease_dataset.csv",
        "text/csv",
        "dl_data",
    ),
    ("Unduh metrik (CSV)", "hasil_metrik.csv", "hasil_metrik.csv", "text/csv", "dl_metrik"),
    (
        "Unduh detail CV (CSV)",
        "hasil_perbandingan_cv.csv",
        "hasil_perbandingan_cv.csv",
        "text/csv",
        "dl_cv",
    ),
    (
        f"Unduh model {bundel['model_name']} (joblib)",
        "model_plant.joblib",
        "model_plant.joblib",
        "application/octet-stream",
        "dl_model",
    ),
]
kiri, kanan = st.columns(2)
for i, (label, berkas, nama, mime, kunci) in enumerate(tombol):
    wadah = kiri if i % 2 == 0 else kanan
    wadah.download_button(
        label,
        (BASE / berkas).read_bytes(),
        file_name=nama,
        mime=mime,
        key=kunci,
        width="stretch",
    )

footer()
