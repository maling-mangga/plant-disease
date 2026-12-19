"""Test aplikasi diagnosis penyakit tanaman memakai AppTest."""
from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
HALAMAN = [
    "app_pages/tentang.py",
    "app_pages/diagnosis.py",
    "app_pages/insight.py",
    "app_pages/referensi.py",
]
SLIDER = ["sl_temperature", "sl_humidity", "sl_rainfall", "sl_soil_pH"]


def _buka(halaman):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.switch_page(halaman).run()
    assert not at.exception
    return at


def _prediksi(at):
    at.button(key="btn_prediksi").click().run()
    assert not at.exception
    return at


def test_semua_halaman_load():
    for hal in HALAMAN:
        _buka(hal)


def test_diagnosis_awal_belum_ada_hasil():
    at = _buka("app_pages/diagnosis.py")
    assert not at.success
    assert not at.warning
    assert at.button(key="btn_prediksi")


def test_diagnosis_contoh_sehat():
    at = _buka("app_pages/diagnosis.py")
    at.button(key="btn_sehat").click().run()
    assert not at.exception
    _prediksi(at)
    assert at.success, "contoh sehat harus menampilkan badge sehat"


def test_diagnosis_contoh_sakit():
    at = _buka("app_pages/diagnosis.py")
    at.button(key="btn_sakit").click().run()
    assert not at.exception
    _prediksi(at)
    assert at.warning, "contoh sakit harus menampilkan peringatan sakit"


def test_diagnosis_slider_ekstrem():
    rentang = joblib.load(ROOT / "model_plant.joblib")["rentang"]
    at = _buka("app_pages/diagnosis.py")
    for kunci in SLIDER:
        lo = round(float(rentang[kunci[3:]][0]), 2)
        at.slider(key=kunci).set_value(lo)
    _prediksi(at)
    assert at.success or at.warning
    for kunci in SLIDER:
        hi = round(float(rentang[kunci[3:]][1]), 2)
        at.slider(key=kunci).set_value(hi)
    _prediksi(at)
    assert at.success or at.warning


def test_tentang_logo_dan_metrik():
    assert (ROOT / "gambar" / "logo_unindra.png").exists()
    at = _buka("app_pages/tentang.py")
    assert at.image, "halaman tentang harus menampilkan logo"
    assert len(at.metric) == 4, "ringkasan skor harus berisi 4 metrik"


def test_referensi_unduhan():
    at = _buka("app_pages/referensi.py")
    for kunci in ["dl_data", "dl_metrik", "dl_cv", "dl_model"]:
        assert at.download_button(key=kunci), f"tombol {kunci} hilang"


def test_gaya_tanpa_pill_dan_tanpa_partikel():
    teks = (ROOT / "lib.py").read_text(encoding="utf-8")
    assert "999" not in teks, "radius pill dilarang oleh DESIGN.md"
    assert "kunang" not in teks.lower(), "partikel harus sudah dihapus"
    assert "daun-rimba" not in teks.lower(), "efek daun harus sudah dihapus"
    assert "keyframes" not in teks.lower(), "animasi CSS harus sudah dihapus"


def test_tanpa_em_dash():
    for rel in ["app.py", "lib.py", *HALAMAN]:
        teks = (ROOT / rel).read_text(encoding="utf-8")
        assert "—" not in teks and "–" not in teks, rel
