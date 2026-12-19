"""Halaman Insight: tabel metrik dan plot evaluasi runut ke bawah."""
import streamlit as st

from lib import BASE, disclaimer, footer, muat_metrik, muat_model

st.header("Seberapa jujur model ini?", icon=":material/bar_chart:")
st.caption(
    "Evaluasi terbuka: metrik test, perbandingan F1 validasi silang, kurva "
    "ROC dan presisi recall, confusion matrix, dan feature importance."
)

bundel = muat_model()
metrik = muat_metrik()
baris = metrik[metrik["model"].str.startswith(bundel["model_name"])].iloc[-1]

st.subheader("Tabel metrik test")
st.dataframe(metrik.round(4), width="stretch")

st.info(
    f"Model terbaik adalah {bundel['model_name']} dengan F1 validasi silang "
    "tertinggi, lalu ambang keputusannya disetel dari kurva presisi recall. "
    f"Di data test, akurasinya {baris['akurasi']:.3f} dengan F1 "
    f"{baris['f1']:.3f} pada ambang {float(bundel['threshold']):.2f}.",
    icon=":material/eco:",
)

st.subheader("Plot evaluasi")
plot = [
    ("01_eda.png", "EDA: distribusi target, korelasi, sebaran fitur per kelas"),
    ("02_perbandingan.png", "Perbandingan F1 validasi silang 5 lipat"),
    ("03_roc_pr.png", "Kurva ROC dan presisi recall di data test"),
    ("04_confusion.png", "Confusion matrix pada ambang terpilih"),
    ("05_importance.png", "Feature importance model terbaik"),
]
for berkas, ket in plot:
    st.subheader(ket)
    st.image(str(BASE / "gambar" / berkas), caption=ket, alt=ket)

st.caption(
    "Skor di atas diukur pada split test 20 persen dari dataset lokal. "
    "Angka bisa bergeser bila seed, split, atau data berubah."
)
disclaimer()
footer()
