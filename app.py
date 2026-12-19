"""Rimba Sekar: diagnosis penyakit tanaman. Tenang, tanpa efek visual."""
import streamlit as st

from lib import LOGO

st.set_page_config(
    page_title="Rimba Sekar: Diagnosis Penyakit Tanaman",
    page_icon=":material/local_florist:",
    layout="centered",
)
st.logo(str(LOGO), link="https://unindra.ac.id")

pg = st.navigation(
    [
        st.Page(
            "app_pages/tentang.py",
            title="Tentang",
            url_path="tentang",
            icon=":material/forest:",
        ),
        st.Page(
            "app_pages/diagnosis.py",
            title="Diagnosis",
            url_path="diagnosis",
            icon=":material/stethoscope:",
        ),
        st.Page(
            "app_pages/insight.py",
            title="Insight Model",
            url_path="insight_model",
            icon=":material/bar_chart:",
        ),
        st.Page(
            "app_pages/referensi.py",
            title="Referensi",
            url_path="referensi",
            icon=":material/local_florist:",
        ),
    ],
    position="top",
)
pg.run()
