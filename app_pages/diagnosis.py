"""Halaman Diagnosis: isi kondisi, tekan Prediksi, baca hasil."""
import pandas as pd
import streamlit as st

from lib import LABEL_FITUR, disclaimer, footer, median_kelas, muat_model

st.header("Bagaimana kabar tanamanmu hari ini?", icon=":material/stethoscope:")
st.caption(
    "Geser empat penanda lingkungan di bawah, atau mulai dari contoh siap "
    "pakai, lalu tekan Prediksi untuk membaca hasil dan skor kepercayaannya."
)

bundel = muat_model()
rentang = bundel["rentang"]
fitur = bundel["fitur"]
med = bundel["median_per_kelas"]
ambang = float(bundel["threshold"])

for f in fitur:
    kunci = f"sl_{f}"
    if kunci not in st.session_state:
        lo, hi = rentang[f]
        st.session_state[kunci] = round((lo + hi) / 2, 2)
if "hasil_prediksi" not in st.session_state:
    st.session_state["hasil_prediksi"] = None


def _isi_contoh(kelas):
    for f in fitur:
        st.session_state[f"sl_{f}"] = round(median_kelas(med, f, kelas), 2)
    st.session_state["hasil_prediksi"] = None


st.subheader("Mulai dari contoh")
c1, c2 = st.columns(2)
if c1.button(
    "Contoh kondisi sehat",
    icon=":material/spa:",
    key="btn_sehat",
    width="stretch",
):
    _isi_contoh(0)
if c2.button(
    "Contoh kondisi sakit",
    icon=":material/sick:",
    key="btn_sakit",
    width="stretch",
):
    _isi_contoh(1)

st.subheader("Kondisi lingkungan tanaman")
with st.form("form_diagnosis"):
    s1, s2 = st.columns(2)
    nilai = []
    for i, f in enumerate(fitur):
        lo, hi = float(rentang[f][0]), float(rentang[f][1])
        wadah = s1 if i % 2 == 0 else s2
        nilai.append(
            wadah.slider(
                LABEL_FITUR[f],
                min_value=round(lo, 2),
                max_value=round(hi, 2),
                key=f"sl_{f}",
            )
        )
    diprediksi = st.form_submit_button(
        "Prediksi kondisi tanaman",
        icon=":material/stethoscope:",
        type="primary",
        width="stretch",
        key="btn_prediksi",
    )

if diprediksi:
    masukan = pd.DataFrame([nilai], columns=fitur)
    prob = float(bundel["pipeline"].predict_proba(masukan)[0, 1])
    sakit = prob >= ambang
    yakin = prob if sakit else 1.0 - prob
    st.session_state["hasil_prediksi"] = {
        "prob": prob,
        "sakit": sakit,
        "yakin": yakin,
    }

st.subheader("Hasil diagnosis")
hasil = st.session_state.get("hasil_prediksi")
if hasil is None:
    st.caption(
        "Belum ada prediksi. Atur kondisi di atas lalu tekan Prediksi "
        "kondisi tanaman."
    )
else:
    prob = hasil["prob"]
    sakit = hasil["sakit"]
    yakin = hasil["yakin"]
    with st.container(border=True):
        if sakit:
            st.badge(
                "Tanaman diprediksi SAKIT",
                icon=":material/sick:",
                color="orange",
            )
            st.warning(
                f"Peluang sakit {prob:.1%}, melewati ambang {ambang:.2f}. "
                "Periksa daun, akar, dan media tanam, lalu ulangi pengamatan "
                "dalam beberapa hari."
            )
        else:
            st.badge(
                "Tanaman diprediksi SEHAT",
                icon=":material/spa:",
                color="green",
            )
            st.success(
                f"Kabar baik. Peluang sakit hanya {prob:.1%}, di bawah "
                f"ambang {ambang:.2f}. Pertahankan pola rawat yang sekarang."
            )
        st.progress(yakin, text=f"Tingkat kepercayaan model: {yakin:.1%}")

st.caption(
    "Model demo memakai ambang kurva presisi recall hasil validasi silang, "
    "bukan vonis ahli pertanian."
)

disclaimer()
footer()
