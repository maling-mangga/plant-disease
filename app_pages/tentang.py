"""Halaman Tentang: profil penulis dan ringkasan proyek."""
import streamlit as st

from lib import LOGO, disclaimer, footer, muat_metrik, muat_model

st.header("Rimba Sekar, pendamping diagnosis tanaman", icon=":material/forest:")
st.caption(
    "Tugas proyek akhir machine learning: menebak penyakit tanaman dari "
    "suhu, kelembapan, curah hujan, dan pH tanah."
)

bundel = muat_model()
metrik = muat_metrik()
baris = metrik[metrik["model"].str.startswith(bundel["model_name"])].iloc[-1]

with st.container(border=True, horizontal_alignment="center"):
    st.image(str(LOGO), width=140, alt="Logo Universitas Indraprasta PGRI")
    st.markdown(
        "**Dia Adinda** | NPM **202343500308**  \n"
        "Universitas Indraprasta PGRI"
    )
    st.markdown(
        "Halo, salam kenal dari rimba data. Aplikasi ini mendiagnosis "
        f"penyakit tanaman memakai model **{bundel['model_name']}** yang "
        "belajar dari 10.000 baris data lingkungan. Setiap tebakan datang "
        "bersama skor kepercayaannya, jadi kamu tahu kapan boleh tenang "
        "dan kapan perlu bertanya ke ahli."
    )

st.subheader("Ringkasan skor di data test")
kol = st.columns(4)
kol[0].metric("Akurasi test", f"{baris['akurasi']:.3f}", border=True)
kol[1].metric("Skor F1 test", f"{baris['f1']:.3f}", border=True)
kol[2].metric("ROC AUC test", f"{baris['roc_auc']:.3f}", border=True)
kol[3].metric("Ambang keputusan", f"{bundel['threshold']:.2f}", border=True)

st.info(
    "Catatan jujur: ini model demo untuk belajar. Keputusan perawatan "
    "tanaman sebaiknya tetap dikonsultasikan dengan ahli pertanian.",
    icon=":material/eco:",
)

disclaimer()
footer()
