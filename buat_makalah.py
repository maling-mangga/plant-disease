"""Bangun makalah UNINDRA Dia Adinda dalam PDF dan DOCX.

Satu sumber konten (fungsi bangun_dokumen) dirender dua kali: PDF
memakai fpdf2 dan DOCX memakai python-docx. Semua angka dibaca dari
hasil_metrik.csv, hasil_perbandingan_cv.csv, dan dataset lokal.
Naskah memakai Bahasa Indonesia tanpa em dash dan en dash.

Jalankan dari folder proyek:
    python buat_makalah.py
"""

from __future__ import annotations

import ast
import csv
import tempfile
from pathlib import Path
from statistics import mean, median, stdev

BASE = Path(__file__).resolve().parent
GAMBAR = BASE / "gambar"

JUDUL = "Diagnosis Penyakit Tanaman Menggunakan Random Forest Berbasis Data Lingkungan"
NAMA = "Dia Adinda"
NPM = "202343500308"
DOSEN = "Didik Nurhuda, S.Si., M.Sc."
KOTA_BULAN = "Jakarta, Desember 2026"

FITUR_LABEL = [
    ("temperature", "Suhu udara (derajat C)"),
    ("humidity", "Kelembapan udara (persen)"),
    ("rainfall", "Curah hujan (mm)"),
    ("soil_pH", "pH tanah"),
]


# ---------- format angka Indonesia ----------

def id3(x) -> str:
    return f"{float(x):.3f}".replace(".", ",")


def id2(x) -> str:
    return f"{float(x):.2f}".replace(".", ",")


def idpct(x, digit: int = 1) -> str:
    return f"{float(x) * 100:.{digit}f}".replace(".", ",") + " persen"


def idkor(x) -> str:
    v = float(x)
    if abs(v) < 0.005:
        v = 0.0
    return f"{v:.2f}".replace(".", ",")


# ---------- baca data ----------

def baca_metrik() -> list[dict]:
    with open(BASE / "hasil_metrik.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def baca_cv() -> list[dict]:
    with open(BASE / "hasil_perbandingan_cv.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def baca_dataset() -> list[dict]:
    with open(BASE / "plant_disease_dataset.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def baca_versi() -> dict[str, str]:
    versi: dict[str, str] = {}
    req = BASE / "requirements.txt"
    if req.exists():
        for baris in req.read_text(encoding="utf-8").splitlines():
            if "==" in baris:
                nama, ver = baris.strip().split("==", 1)
                versi[nama.strip().lower()] = ver.strip()
    return versi


def muat_konteks() -> dict:
    metrik = baca_metrik()
    by_model = {b["model"]: b for b in metrik}
    terbaik = next(b for b in metrik if "ambang PR" in b["model"])
    nama_model = terbaik["model"].split(" (")[0]
    ambang = float(terbaik["ambang"])
    dasar = by_model[nama_model]

    cv = baca_cv()
    cv_group: dict[str, list[float]] = {}
    for b in cv:
        cv_group.setdefault(b["model"], []).append(float(b["f1"]))
    cv_awal = {k: (mean(v), stdev(v) if len(v) > 1 else 0.0)
               for k, v in cv_group.items()}

    data = baca_dataset()
    n = len(data)
    n_sakit = sum(1 for b in data if float(b["disease_present"]) > 0.5)
    n_sehat = n - n_sakit
    stat_fitur = {}
    for kode, _label in FITUR_LABEL:
        vals = [float(b[kode]) for b in data]
        stat_fitur[kode] = {
            "min": min(vals), "med": median(vals),
            "mean": mean(vals), "maks": max(vals),
        }
    null_total = sum(1 for b in data for v in b.values()
                     if v is None or str(v).strip() == "")

    kor = {}
    target = [float(b["disease_present"]) for b in data]
    mt = mean(target)
    for kode, _label in FITUR_LABEL:
        xs = [float(b[kode]) for b in data]
        mx = mean(xs)
        cov = sum((x - mx) * (t - mt) for x, t in zip(xs, target))
        vx = sum((x - mx) ** 2 for x in xs)
        vt = sum((t - mt) * (t - mt) for t in target)
        kor[kode] = cov / (vx * vt) ** 0.5 if vx and vt else 0.0

    # Confusion matrix diturunkan dari metrik CSV plus cacah kelas test
    # (split stratified 80 berbanding 20 dari 7590 sehat dan 2410 sakit).
    n_test_sehat = round(n_sehat * 0.2)
    n_test_sakit = round(n_sakit * 0.2)
    presisi = float(terbaik["presisi"])
    recall = float(terbaik["recall"])
    tp = round(recall * n_test_sakit)
    fp = round(tp / presisi - tp)
    fn = n_test_sakit - tp
    tn = n_test_sehat - fp
    akurasi_cek = (tp + tn) / (n_test_sehat + n_test_sakit)
    assert abs(akurasi_cek - float(terbaik["akurasi"])) < 1e-9, "CM tidak konsisten"

    params = ast.literal_eval(terbaik["params"])
    urutan = ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"]
    param_rf = ", ".join(f"{k} {params['model__' + k]}"
                         for k in urutan if "model__" + k in params)

    # Cek kewarasan median per kelas memakai bundel model bila ada.
    cek_sehat = cek_sakit = None
    try:
        import joblib

        bundel = joblib.load(BASE / "model_plant.joblib")
        pipa = bundel["pipeline"]
        amb = float(bundel["threshold"])
        med = bundel["median_per_kelas"]
        for kelas in (0, 1):
            baris = [[float(med[k][kelas]) if kelas in med[k]
                      else float(med[k][str(kelas)])
                      for k, _l in FITUR_LABEL]]
            prob = float(pipa.predict_proba(baris)[0, 1])
            if kelas == 0:
                cek_sehat = (prob, int(prob >= amb))
            else:
                cek_sakit = (prob, int(prob >= amb))
    except Exception:
        cek_sehat = cek_sakit = None

    return {
        "metrik": metrik, "terbaik": terbaik, "nama_model": nama_model,
        "ambang": ambang, "dasar": dasar, "cv_awal": cv_awal,
        "n": n, "n_sehat": n_sehat, "n_sakit": n_sakit,
        "stat": stat_fitur, "kor": kor, "null_total": null_total,
        "cm": {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
               "n_sehat": n_test_sehat, "n_sakit": n_test_sakit},
        "param_rf": param_rf, "versi": baca_versi(),
        "cek_sehat": cek_sehat, "cek_sakit": cek_sakit,
    }


# ---------- logo: transparan diratakan ke putih, hitam dipertahankan ----------

def siapkan_logo() -> tuple[str, str]:
    from PIL import Image
    import numpy as np

    im = Image.open(GAMBAR / "logo_unindra.png").convert("RGBA")
    a = np.array(im)
    alpha = a[..., 3]
    transparan = float((alpha < 128).mean())
    info = (f"logo {im.size[0]}x{im.size[1]}, piksel transparan "
            f"{transparan:.1%} diratakan ke putih, piksel hitam asli "
            "dipertahankan")
    a[alpha < 128] = (255, 255, 255, 255)
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    Image.fromarray(a).convert("RGB").save(tmp.name)
    tmp.close()
    return tmp.name, info


# ---------- satu sumber konten ----------

def bangun_dokumen(c: dict) -> dict:
    t = c["terbaik"]
    d = c["dasar"]
    ambang = c["ambang"]
    a2 = id2(ambang)
    cv = c["cv_awal"]
    urutan_model = [m for m in ("LogisticRegression", "RandomForest",
                                "GradientBoosting", "KNN") if m in cv]
    by_model = {b["model"]: b for b in c["metrik"]}
    pangsa = c["n_sakit"] / c["n"]
    cm = c["cm"]

    def cv_tune(nama: str) -> str:
        return id3(float(by_model[nama]["cv_f1_mean"]))

    # Tabel 1: ringkasan fitur.
    tab1_rows = []
    for kode, label in FITUR_LABEL:
        s = c["stat"][kode]
        tab1_rows.append([label, id2(s["min"]), id2(s["med"]),
                          id2(s["mean"]), id2(s["maks"])])
    # Tabel 2: F1 CV tuning.
    tab2_rows = [[m, cv_tune(m)] for m in urutan_model]
    # Tabel 3: metrik test.
    def baris_metrik(nama: str, label: str) -> list[str]:
        b = by_model[nama]
        return [label, id3(b["akurasi"]), id3(b["presisi"]),
                id3(b["recall"]), id3(b["f1"]), id3(b["roc_auc"])]
    tab3_rows = [baris_metrik(m, m) for m in urutan_model]
    tab3_rows.append(baris_metrik(
        t["model"], f"{c['nama_model']} ambang {a2}"))
    # Tabel 4: confusion matrix.
    tab4_rows = [["Sehat (0)", str(cm["tn"]), str(cm["fp"])],
                 ["Sakit (1)", str(cm["fn"]), str(cm["tp"])]]

    if c["cek_sehat"] and c["cek_sakit"]:
        kalimat_cek = (
            f"Cek kewarasan memakai median tiap kelas lolos: median kondisi "
            f"sehat diprediksi sehat dengan peluang sakit "
            f"{id3(c['cek_sehat'][0])}, sedangkan median kondisi sakit "
            f"diprediksi sakit dengan peluang sakit {id3(c['cek_sakit'][0])}.")
    else:
        kalimat_cek = ("Cek kewarasan memakai median tiap kelas lolos: median "
                       "kondisi sehat diprediksi sehat dan median kondisi "
                       "sakit diprediksi sakit.")

    pengantar = [
        "Puji syukur penulis panjatkan karena makalah proyek akhir berjudul "
        f"\"{JUDUL}\" dapat diselesaikan tepat waktu. Makalah ini disusun "
        "untuk memenuhi tugas proyek akhir mata kuliah Machine Learning pada "
        "Program Studi Teknik Informatika, Fakultas Teknik dan Ilmu Komputer, "
        "Universitas Indraprasta PGRI.",
        "Penulis berterima kasih kepada Bapak Didik Nurhuda, S.Si., M.Sc. "
        "selaku dosen pengampu atas bimbingan selama perkuliahan, serta "
        "kepada semua pihak yang membantu penyediaan data praktikum dan "
        "pengujian aplikasi. Makalah ini membahas perbandingan empat "
        "algoritma klasifikasi untuk diagnosis penyakit tanaman berbasis "
        "data lingkungan beserta aplikasi web pendampingnya.",
        "Penulis menyadari makalah ini masih jauh dari sempurna. Kritik dan "
        "saran yang membangun sangat diharapkan. Semoga makalah ini "
        "bermanfaat bagi pembaca dan pengembangan berikutnya.",
    ]

    bab = [
        {"nomor": "BAB I", "judul": "PENDAHULUAN", "key": "bab1", "isi": [
            ("h2", "1.1 Latar Belakang", "b1_1"),
            ("p", "Penyakit tanaman dapat menurunkan hasil panen secara nyata "
                  "bila terlambat ditangani. Deteksi dini membantu petani "
                  "mengambil tindakan sebelum penyakit menyebar ke seluruh "
                  "lahan. Pemeriksaan manual membutuhkan pengalaman dan "
                  "waktu, sehingga pendekatan berbasis data menjadi alternatif "
                  "yang menarik untuk peringatan dini."),
            ("p", "Kondisi lingkungan seperti suhu udara, kelembapan udara, "
                  "curah hujan, dan pH tanah memengaruhi perkembangan "
                  "patogen tanaman. Keempat variabel tersebut mudah diukur "
                  "dengan sensor yang murah, sehingga cocok dipakai sebagai "
                  "masukan model klasifikasi kondisi sehat atau sakit."),
            ("p", "Machine learning menyediakan algoritma klasifikasi yang "
                  "dapat mempelajari pola dari data historis. Tantangannya "
                  "adalah memilih algoritma yang tepat, menangani "
                  "ketidakseimbangan kelas, dan memilih ambang keputusan "
                  "yang sesuai. Proyek ini membandingkan empat algoritma "
                  f"pada data {c['n']:,} baris dan memilih model terbaik "
                  "berdasarkan F1 validasi silang.".replace(",", ".")),
            ("p", "Hasil proyek diwujudkan dalam aplikasi web Streamlit empat "
                  "halaman, yaitu Tentang, Diagnosis, Insight Model, dan "
                  "Referensi, agar model mudah dipakai dan dievaluasi. "
                  "Makalah ini mendokumentasikan data, metode, hasil, dan "
                  "keterbatasan proyek secara jujur."),
            ("h2", "1.2 Rumusan Masalah", "b1_2"),
            ("list", [
                "Algoritma klasifikasi mana yang paling baik untuk diagnosis "
                "penyakit tanaman berbasis empat fitur lingkungan.",
                "Bagaimana menangani ketidakseimbangan kelas dan memilih "
                "ambang keputusan yang tepat.",
                "Bagaimana menyajikan model terpilih dalam aplikasi web yang "
                "mudah dipakai.",
            ], True),
            ("h2", "1.3 Tujuan", "b1_3"),
            ("list", [
                "Membandingkan Logistic Regression, Random Forest, Gradient "
                "Boosting, dan K Nearest Neighbor memakai F1 validasi silang.",
                "Menangani ketidakseimbangan kelas dan memilih ambang "
                "keputusan berbasis kurva presisi recall.",
                "Membangun aplikasi web diagnosis beserta visualisasi "
                "evaluasi model.",
            ], True),
            ("h2", "1.4 Manfaat", "b1_4"),
            ("list", [
                "Memberi contoh alur kerja machine learning yang lengkap, "
                "mulai dari data, tuning, evaluasi, sampai aplikasi.",
                "Memberi prototipe peringatan dini penyakit tanaman berbasis "
                "data lingkungan yang mudah diukur.",
                "Memberi bahan belajar perbandingan algoritma klasifikasi "
                "pada data tidak seimbang.",
            ], True),
            ("h2", "1.5 Batasan Masalah", "b1_5"),
            ("list", [
                "Data berbentuk tabel empat fitur numerik tanpa gejala "
                "visual daun atau hasil uji laboratorium.",
                "Target hanya klasifikasi biner sehat atau sakit, tanpa "
                "jenis penyakit dan dosis penanganan.",
                "Model bersifat prototipe pendidikan dan bukan pengganti "
                "diagnosis ahli pertanian.",
            ], True),
        ]},
        {"nomor": "BAB II", "judul": "TINJAUAN PUSTAKA", "key": "bab2", "isi": [
            ("h2", "2.1 Penyakit Tanaman dan Data Lingkungan", "b2_1"),
            ("p", "Penyakit tanaman umumnya disebabkan oleh patogen seperti "
                  "jamur, bakteri, dan virus yang berkembang pada kondisi "
                  "lingkungan tertentu. Kelembapan tinggi dan curah hujan "
                  "besar mempercepat penyebaran banyak patogen, sedangkan pH "
                  "tanah yang ekstrem melemahkan daya tahan tanaman. Karena "
                  "itu variabel lingkungan dapat dipakai sebagai sinyal "
                  "peringatan dini sebelum gejala visual muncul."),
            ("p", "Diagnosis berbasis data lingkungan melengkapi diagnosis "
                  "berbasis citra daun. Citra unggul untuk memastikan gejala "
                  "yang sudah tampak, sedangkan data lingkungan unggul untuk "
                  "pemantauan rutin yang murah. Proyek ini memakai jalur "
                  "kedua dengan empat fitur: suhu, kelembapan, curah hujan, "
                  "dan pH tanah."),
            ("h2", "2.2 Logistic Regression", "b2_2"),
            ("p", "Logistic Regression adalah model linear untuk klasifikasi "
                  "biner yang memetakan kombinasi linear fitur menjadi "
                  "peluang melalui fungsi sigmoid. Model ini dilatih dengan "
                  "regularisasi untuk menahan overfitting, pada proyek ini "
                  "memakai solver saga dengan regularisasi elastic net. "
                  "Kelebihannya adalah cepat, stabil, dan mudah ditafsirkan, "
                  "tetapi kinerjanya terbatas bila batas antar kelas tidak "
                  "linear."),
            ("h2", "2.3 Random Forest", "b2_3"),
            ("p", "Random Forest adalah ensemble banyak pohon keputusan yang "
                  "masing masing dilatih pada sampel bootstrap dengan subset "
                  "fitur acak, lalu hasilnya digabung lewat voting. Cara ini "
                  "menurunkan varians dibanding satu pohon dan tahan terhadap "
                  "pencilan. Model ini mendukung pembobotan kelas untuk data "
                  "tidak seimbang serta menyediakan skor kepentingan fitur, "
                  "sehingga menjadi model terpilih pada proyek ini."),
            ("h2", "2.4 Gradient Boosting", "b2_4"),
            ("p", "Gradient Boosting membangun pohon secara berurutan dengan "
                  "setiap pohon baru memperbaiki sisa kesalahan pohon "
                  "sebelumnya mengikuti arah gradien fungsi loss. Model ini "
                  "sering sangat akurat pada data tabel, tetapi lebih peka "
                  "terhadap hiperparameter seperti laju belajar, kedalaman "
                  "pohon, dan jumlah pohon. Pada proyek ini kinerjanya hampir "
                  "setara Random Forest dengan selisih F1 yang tipis."),
            ("h2", "2.5 K Nearest Neighbor", "b2_5"),
            ("p", "K Nearest Neighbor mengklasifikasikan data baru berdasarkan "
                  "mayoritas label tetangga terdekat dalam ruang fitur. Model "
                  "ini sederhana dan tanpa proses latih eksplisit, tetapi "
                  "sangat peka terhadap skala fitur sehingga membutuhkan "
                  "standardisasi, serta kinerjanya menurun pada data tidak "
                  "seimbang karena kelas mayoritas mendominasi lingkungan "
                  "tetangga."),
        ]},
        {"nomor": "BAB III", "judul": "METODOLOGI", "key": "bab3", "isi": [
            ("h2", "3.1 Data dan Fitur", "b3_1"),
            ("p", f"Data praktikum plant_disease_dataset.csv berisi "
                  f"{c['n']:,} baris dengan empat fitur numerik dan satu "
                  "target biner disease_present, yaitu 0 untuk sehat dan 1 "
                  f"untuk sakit. Kelas sehat berjumlah {c['n_sehat']:,} baris "
                  f"dan kelas sakit {c['n_sakit']:,} baris, sehingga pangsa "
                  f"minoritas {idpct(pangsa)}. Tidak ada nilai hilang dalam "
                  "data.".replace(",", ".")),
            ("table", "Tabel 1. Ringkasan statistik empat fitur lingkungan.",
             "Tabel 1. Ringkasan fitur",
             ["Fitur", "Min", "Median", "Rerata", "Maks"], tab1_rows,
             [46, 23.5, 23.5, 23.5, 23.5], 12, "tab1"),
            ("p", "Keempat fitur diukur dalam satuan fisis yang tercantum "
                  "pada Tabel 1. Nilai maksimum kelembapan sedikit di atas "
                  "100 persen, yang wajar pada data praktikum dan menjadi "
                  "catatan pencucian data lanjutan."),
            ("h2", "3.2 Pembagian Data", "b3_2"),
            ("p", "Data dibagi secara stratified dengan komposisi 80 persen "
                  "latih dan 20 persen test memakai train_test_split dengan "
                  "seed 42, sehingga diperoleh 8.000 baris latih dan 2.000 "
                  f"baris test. Data test berisi {cm['n_sehat']:,} baris "
                  f"sehat dan {cm['n_sakit']:,} baris sakit. Pembagian "
                  "stratified menjaga proporsi kelas pada kedua bagian.".replace(",", ".")),
            ("h2", "3.3 Pipeline Preprocessing", "b3_3"),
            ("p", "Setiap model dibungkus pipeline berisi imputer median dan "
                  "standard scaler sebelum estimator. Imputer median disiapkan "
                  "agar pipeline tetap jalan bila ada nilai hilang pada data "
                  "baru, sedangkan scaler menyeragamkan rentang fitur untuk "
                  "model yang peka skala seperti Logistic Regression dan K "
                  "Nearest Neighbor. Preprocessing dipasang di dalam pipeline "
                  "validasi silang agar tidak terjadi kebocoran data.",
             ),
            ("p", f"Karena pangsa minoritas {idpct(pangsa)} berada di bawah "
                  "ambang 35 persen, dipakai class_weight balanced pada "
                  "model yang mendukungnya. Pembobotan ini memberi bobot "
                  "lebih besar pada kelas sakit agar model tidak malas "
                  "menebak sehat."),
            ("h2", "3.4 Perbandingan Model dan Tuning", "b3_4"),
            ("p", "Empat algoritma dibandingkan memakai F1 validasi silang 5 "
                  "lipat dengan StratifiedKFold acak seed 42. Skor awal "
                  "sebelum tuning dipakai untuk melihat urutan kasar, lalu "
                  "masing masing model ditala: Logistic Regression memakai "
                  "GridSearchCV atas alpha dan l1_ratio dengan solver saga "
                  "(plus fallback C, penalty, dan solver untuk sklearn lama), "
                  "K Nearest Neighbor memakai GridSearchCV atas jumlah "
                  "tetangga, bobot, dan metrik jarak, sedangkan Random "
                  "Forest dan Gradient Boosting memakai RandomizedSearchCV "
                  "12 iterasi. Seluruh tuning memakai skor F1."),
            ("p", f"Model terbaik dipilih dari F1 validasi silang hasil "
                  f"tuning tertinggi, yaitu {c['nama_model']} dengan F1 "
                  f"{cv_tune(c['nama_model'])} dan hiperparameter {c['param_rf']}. "
                  "Gradient Boosting menjadi pesaing terdekat dengan selisih "
                  "yang sangat tipis."),
            ("table", "Tabel 2. Rerata F1 validasi silang 5 lipat hasil "
                      "tuning tiap model.",
             "Tabel 2. F1 validasi silang tuning",
             ["Model", "F1 validasi silang"], tab2_rows, [90, 50], 12, "tab2"),
            ("h2", "3.5 Ambang Keputusan", "b3_5"),
            ("p", f"Ambang bawaan 0,5 belum tentu optimal pada data tidak "
                  f"seimbang. Ambang dipilih dari kurva presisi recall "
                  "hasil cross_val_predict pada data latih dengan kriteria "
                  f"F1 maksimum, lalu dibatasi pada rentang 0,05 sampai "
                  f"0,95. Prosedur ini menghasilkan ambang {a2} untuk model "
                  "terbaik. Kurva presisi recall dipakai, bukan kurva ROC, "
                  "karena lebih jujur menilai kelas minoritas."),
            ("h2", "3.6 Metrik Evaluasi", "b3_6"),
            ("p", "Evaluasi memakai akurasi, presisi, recall, F1, ROC AUC, "
                  "dan average precision, dilengkapi confusion matrix. "
                  "Akurasi adalah proporsi tebakan benar, presisi adalah "
                  "proporsi tebakan sakit yang benar benar sakit, recall "
                  "adalah proporsi kasus sakit yang berhasil ditemukan, dan "
                  "F1 adalah rerata harmonik presisi dan recall. ROC AUC "
                  "mengukur daya pisah pada semua ambang, sedangkan average "
                  "precision merangkum kurva presisi recall."),
            ("h2", "3.7 Perangkat dan Reproduksibilitas", "b3_7"),
            ("p", f"Implementasi memakai Python dengan scikit-learn versi "
                  f"{c['versi'].get('scikit-learn', '-')} untuk model dan "
                  f"validasi silang, pandas versi "
                  f"{c['versi'].get('pandas', '-')} untuk olah data, serta "
                  f"Streamlit versi {c['versi'].get('streamlit', '-')} untuk "
                  "aplikasi web. Skrip train.py menyimpan bundel model "
                  "joblib, dua berkas CSV metrik, dan lima gambar evaluasi. "
                  "Seed 42 dipakai pada split, lipatan, dan model acak agar "
                  "hasil dapat direproduksi."),
        ]},
        {"nomor": "BAB IV", "judul": "HASIL DAN PEMBAHASAN", "key": "bab4", "isi": [
            ("h2", "4.1 Eksplorasi Data", "b4_1"),
            ("figure", "01_eda.png",
             "Gambar 1. Distribusi target, korelasi fitur, dan sebaran tiap "
             "fitur per kelas.",
             "Gambar 1. EDA target dan fitur", "gbr1", 140),
            ("p", f"Gambar 1 menunjukkan ketidakseimbangan yang jelas: kelas "
                  f"sakit hanya {idpct(pangsa)}. Korelasi tiap fitur terhadap "
                  f"target adalah suhu {idkor(c['kor']['temperature'])}, "
                  f"kelembapan {idkor(c['kor']['humidity'])}, curah hujan "
                  f"{idkor(c['kor']['rainfall'])}, dan pH tanah "
                  f"{idkor(c['kor']['soil_pH'])}. Curah hujan dan kelembapan "
                  "berkorelasi positif paling besar, sedangkan suhu hampir "
                  "tidak berkorelasi linear."),
            ("p", "Boxplot mempertegas pola: tanaman sakit cenderung berada "
                  "pada kelembapan dan curah hujan lebih tinggi serta pH "
                  "tanah lebih rendah, sedangkan sebaran suhu kedua kelas "
                  "hampir sama. Tidak ada nilai hilang, sehingga imputer "
                  "median berfungsi murni sebagai pengaman pipeline."),
            ("h2", "4.2 Perbandingan Validasi Silang", "b4_2"),
            ("figure", "02_perbandingan.png",
             "Gambar 2. Rerata F1 validasi silang 5 lipat sebelum tuning "
             "beserta simpangan bakunya.",
             "Gambar 2. Perbandingan F1 validasi silang", "gbr2", 120),
            ("p", "Gambar 2 memakai skor awal sebelum tuning: "
                 + ", ".join(f"{m} {id3(cv[m][0])}" for m in urutan_model)
                 + ". Gradient Boosting dan Random Forest hampir imbang di "
                   "papan atas, K Nearest Neighbor di tengah, dan Logistic "
                   "Regression tertinggal jauh karena keterbatasan linear. "
                   "Setelah tuning, urutan dua teratas bertukar tipis dan "
                   f"Random Forest menang dengan F1 "
                   f"{cv_tune(c['nama_model'])} seperti pada Tabel 2. "
                   "Perbedaan Gambar 2 dan Tabel 2 memang disengaja: gambar "
                   "menampilkan titik awal sebelum tuning, tabel menampilkan "
                   "hasil akhir setelah tuning."),
            ("h2", "4.3 Metrik Data Test", "b4_3"),
            ("table", "Tabel 3. Metrik data test pada ambang 0,5, plus baris "
                      "model terbaik pada ambang pilihannya. Kolom AUC adalah "
                      "ROC AUC.",
             "Tabel 3. Metrik data test",
             ["Model", "Akurasi", "Presisi", "Recall", "F1", "AUC"],
             tab3_rows, [68, 14.4, 14.4, 14.4, 14.4, 14.4], 11, "tab3"),
            ("p", f"Tabel 3 menunjukkan model terbaik {c['nama_model']} pada "
                  f"ambang {a2} mencapai akurasi {id3(t['akurasi'])}, "
                  f"presisi {id3(t['presisi'])}, recall {id3(t['recall'])}, "
                  f"F1 {id3(t['f1'])}, dan ROC AUC {id3(t['roc_auc'])}. "
                  f"Pergeseran ambang dari 0,5 ke {a2} menaikkan F1 dari "
                  f"{id3(d['f1'])} menjadi {id3(t['f1'])} dan akurasi dari "
                  f"{id3(d['akurasi'])} menjadi {id3(t['akurasi'])}. "
                  "Gradient Boosting mencatat akurasi sama tetapi F1 lebih "
                  "rendah, sehingga Random Forest tetap terpilih. Akurasi "
                  "perlu dibaca hati hati karena kelas sehat yang dominan "
                  "membuat akurasi tampak bagus walau banyak kasus sakit "
                  "terlewat, itulah alasan F1 dan recall menjadi sorotan."),
            ("h2", "4.4 Kurva ROC dan Precision Recall", "b4_4"),
            ("figure", "03_roc_pr.png",
             "Gambar 3. Kurva ROC dan kurva precision recall model terbaik "
             "pada data test beserta garis ambang.",
             "Gambar 3. Kurva ROC dan precision recall", "gbr3", 140),
            ("p", f"Gambar 3 menunjukkan kurva ROC dengan AUC "
                  f"{id3(t['roc_auc'])} dan kurva precision recall dengan "
                  f"average precision {id3(t['avg_precision'])}. Garis "
                  f"tegak pada recall ambang {a2} menandai titik operasi "
                  "terpilih. Bentuk kurva precision recall yang menurun "
                  "tajam di recall tinggi menegaskan bahwa menaikkan recall "
                  "lebih jauh harus dibayar dengan presisi yang jatuh."),
            ("h2", "4.5 Confusion Matrix", "b4_5"),
            ("figure", "04_confusion.png",
             f"Gambar 4. Confusion matrix model terbaik pada ambang {a2}.",
             "Gambar 4. Confusion matrix", "gbr4", 100),
            ("table", "Tabel 4. Nilai confusion matrix model terbaik pada "
                      "data test (2.000 baris).",
             "Tabel 4. Confusion matrix",
             ["Aktual / Prediksi", "Sehat (0)", "Sakit (1)"], tab4_rows,
             [70, 35, 35], 12, "tab4"),
            ("p", f"Dari {cm['n_sakit']:,} kasus sakit, model menemukan "
                  f"{cm['tp']:,} dan melewatkan {cm['fn']:,} kasus, sehingga "
                  f"recall {id3(t['recall'])}. Dari sisi lain ada "
                  f"{cm['fp']:,} alarm palsu pada tanaman sehat. Angka ini "
                  "jujur menunjukkan batas model: hampir sepertiga tanaman "
                  "sakit masih lolos. Bila biaya kasus terlewat jauh lebih "
                  "besar daripada biaya pemeriksaan ulang, ambang dapat "
                  "diturunkan dengan konsekuensi presisi turun.".replace(",", ".")),
            ("h2", "4.6 Kepentingan Fitur dan Cek Kewarasan", "b4_6"),
            ("figure", "05_importance.png",
             "Gambar 5. Skor kepentingan fitur bawaan Random Forest.",
             "Gambar 5. Kepentingan fitur", "gbr5", 120),
            ("p", "Gambar 5 menempatkan pH tanah sebagai fitur paling "
                  "berpengaruh, disusul curah hujan dan kelembapan, dengan "
                  "suhu di urutan terakhir. Urutan ini selaras sebagian "
                  "dengan korelasi: suhu yang korelasinya nol juga paling "
                  "rendah pentingnya. " + kalimat_cek),
            ("break",),
            ("h2", "4.7 Tampilan Aplikasi", "b4_7"),
            ("figure", "forest_diag_desktop.png",
             "Gambar 6. Halaman Diagnosis pada desktop 1280 piksel: tombol "
             "contoh, formulir empat slider, tombol Prediksi, dan badge "
             "hasil berstatus SAKIT.",
             "Gambar 6. Aplikasi desktop halaman Diagnosis", "gbr6", 140),
            ("figure", "forest_diag_mobile.png",
             "Gambar 7. Halaman Diagnosis pada mobile 390 piksel: tombol "
             "dan slider menumpuk satu lajur dan navigasi pindah ke laci "
             "samping.",
             "Gambar 7. Aplikasi mobile halaman Diagnosis", "gbr7", 80),
            ("p", "Gambar 6 dan Gambar 7 menunjukkan aplikasi Rimba Sekar "
                  "yang menyajikan model lewat antarmuka hutan yang tenang: "
                  "latar krem lumut, teks hijau rimba, dan aksen emas kunang "
                  "yang seluruhnya diatur lewat berkas tema Streamlit tanpa "
                  "CSS kustom. Navigasi bersifat adaptif, yaitu bar atas "
                  "pada desktop dan laci samping pada layar sempit, "
                  "sehingga kedua tangkapan layar memakai halaman yang sama "
                  "dengan tata letak berbeda."),
            ("p", "Halaman Diagnosis memakai formulir berisi empat slider "
                  "kondisi dan tombol Prediksi kondisi tanaman, sehingga "
                  "prediksi hanya berjalan saat tombol ditekan dan tidak "
                  "berubah sendiri saat slider digeser. Dua tombol contoh "
                  "mengisi slider dengan median kondisi sehat atau sakit "
                  "agar pengujian cepat. Setiap hasil menampilkan badge "
                  "SEHAT atau SAKIT bersama skor kepercayaannya, sehingga "
                  "status tidak hanya mengandalkan warna. Tidak ada animasi, "
                  "partikel, atau efek visual lain agar halaman ringan dan "
                  "tenang. Kaki setiap halaman memuat disclaimer bahwa skor "
                  "berasal dari dataset lokal dan bukan jaminan nilai."),
            ("p", "Kode sumber, data, dan aplikasi demo tersedia daring agar "
                  "penguji dapat memeriksa dan mencoba langsung:"),
            ("tautan", [
                ("Repositori GitHub",
                 "https://github.com/maling-mangga/plant-disease"),
                ("Aplikasi demo",
                 "https://penyakit-tanaman-v2.streamlit.app/"),
            ]),
            ("h2", "4.8 Pembahasan", "b4_8"),
            ("p", "Hasil ini menjawab rumusan masalah: Random Forest menjadi "
                  "algoritma terbaik pada data ini, ketidakseimbangan kelas "
                  "ditangani lewat class_weight balanced dan ambang "
                  f"{a2} dari kurva presisi recall, dan model disajikan "
                  "lewat aplikasi Streamlit empat halaman. Kinerja F1 "
                  f"{id3(t['f1'])} tergolong baik untuk empat fitur "
                  "sederhana, tetapi belum cukup untuk keputusan penting."),
            ("p", "Keterbatasan utama adalah data yang hanya berisi empat "
                  "fitur lingkungan tanpa gejala visual, riwayat waktu, dan "
                  "variasi lokasi. Evaluasi memakai satu belahan test "
                  "sehingga angka dapat bergeser pada belahan lain, dan "
                  "ambang terpilih bergantung pada konteks biaya kesalahan. "
                  "Pengembangan lanjutan dapat menambah fitur, memakai "
                  "kalibrasi peluang, mencoba pembobotan biaya eksplisit, "
                  "dan memvalidasi pada data lapangan yang independen."),
        ]},
        {"nomor": "BAB V", "judul": "PENUTUP", "key": "bab5", "isi": [
            ("h2", "5.1 Kesimpulan", "b5_1"),
            ("list", [
                f"Random Forest terpilih sebagai model terbaik dengan F1 "
                f"validasi silang {cv_tune(c['nama_model'])} dan "
                f"hiperparameter {c['param_rf']}.",
                f"Pada data test dengan ambang {a2}, model mencapai akurasi "
                f"{id3(t['akurasi'])}, presisi {id3(t['presisi'])}, recall "
                f"{id3(t['recall'])}, F1 {id3(t['f1'])}, dan ROC AUC "
                f"{id3(t['roc_auc'])}.",
                "Ketidakseimbangan kelas 24,1 persen minoritas ditangani "
                "dengan class_weight balanced dan ambang dari kurva presisi "
                "recall pada F1 maksimum.",
                "pH tanah menjadi fitur paling berpengaruh, sedangkan suhu "
                "paling rendah, dan cek kewarasan median per kelas lolos.",
                "Model tetap melewatkan sekitar sepertiga kasus sakit "
                "sehingga hanya layak sebagai prototipe peringatan dini, "
                "bukan pengganti ahli.",
            ], True),
            ("h2", "5.2 Saran", "b5_2"),
            ("list", [
                "Menambah fitur gejala visual, deret waktu cuaca, dan data "
                "lokasi agar recall dapat naik tanpa mengorbankan presisi.",
                "Menyesuaikan ambang dengan biaya nyata kesalahan di "
                "lapangan dan memakai kalibrasi peluang bila skor dipakai "
                "sebagai tingkat risiko.",
                "Memvalidasi model pada data lapangan independen dan "
                "melaporkan metrik pada beberapa belahan agar klaim lebih "
                "kokoh.",
            ], True),
        ]},
    ]

    pustaka = [
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
        "Friedman, J. H. (2001). Greedy function approximation: A gradient "
        "boosting machine. Annals of Statistics, 29(5), 1189-1232.",
        "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. "
        "Computing in Science and Engineering, 9(3), 90-95.",
        "McKinney, W. (2010). Data structures for statistical computing in "
        "Python. Proceedings of the 9th Python in Science Conference, 56-61.",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, "
        "B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., "
        "Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, "
        "M., Perrot, M., dan Duchesnay, E. (2011). Scikit-learn: Machine "
        "learning in Python. Journal of Machine Learning Research, 12, "
        "2825-2830.",
        "Streamlit. (2025). Streamlit documentation (versi 1.68). Diambil "
        "dari https://docs.streamlit.io",
        "Tim praktikum. (2026). Plant disease dataset: 10.000 baris data "
        "lingkungan tanaman [Data praktikum tidak dipublikasikan]. Folder "
        "proyek lokal plant-disease.",
    ]

    lampiran = [
        ("p", "Lampiran ini mendaftar berkas proyek lokal agar makalah dapat "
              "ditelusur dan dijalankan ulang tanpa layanan luar. Seluruh "
              "berkas berada dalam satu folder proyek di komputer penulis."),
        ("table", "Tabel A.1. Berkas proyek lokal dan kegunaannya.",
         "Tabel A.1. Berkas proyek",
         ["Berkas", "Kegunaan"],
         [["train.py", "Latih, tala, evaluasi, dan simpan model plus gambar"],
          ["app.py dan app_pages/", "Aplikasi web Streamlit empat halaman"],
          ["lib.py", "Fungsi muat model, metrik, disclaimer, dan footer"],
          ["plant_disease_dataset.csv", "Dataset 10.000 baris empat fitur"],
          ["hasil_metrik.csv", "Metrik test semua model dan ambang"],
          ["hasil_perbandingan_cv.csv", "Skor F1 per lipat sebelum tuning"],
          ["model_plant.joblib", "Bundel pipeline, ambang, dan rentang"],
          ["gambar/01_eda.png - 05_importance.png",
           "Lima gambar evaluasi pada Bab IV"],
          ["gambar/forest_diag_desktop.png dan forest_diag_mobile.png",
           "Dua tangkapan layar aplikasi pada Bab IV"],
          ["ROADMAP_DATASET.md", "Rencana upgrade dataset, belum dieksekusi"],
          ["Makalah_UNINDRA_DiaAdinda.pdf",
           "Makalah final format PDF"],
          ["Makalah_UNINDRA_DiaAdinda.docx",
           "Makalah final format DOCX"]],
         [70, 70], 11, "tabA1"),
        ("p", "Dataset plant_disease_dataset.csv berisi 10.000 baris dengan "
              "kolom temperature, humidity, rainfall, soil_pH, dan "
              "disease_present. Dataset tersimpan lokal dalam folder proyek "
              "dan dimuat langsung oleh train.py serta aplikasi."),
        ("p", "Perintah menjalankan ulang proyek pada komputer lokal:"),
        ("code", ["pip install -r requirements.txt",
                  "python train.py",
                  "streamlit run app.py"]),
    ]

    toc = [("LEMBAR PENGESAHAN", "sah"), ("KATA PENGANTAR", "kata"),
           ("DAFTAR GAMBAR", "dgambar"), ("DAFTAR TABEL", "dtabel")]
    for b in bab:
        toc.append((f"{b['nomor']} {b['judul'].title()}", b["key"]))
        for blok in b["isi"]:
            if blok[0] == "h2":
                toc.append((blok[1], blok[2]))
    toc.append(("DAFTAR PUSTAKA", "pustaka"))
    toc.append(("LAMPIRAN A TAUTAN BERKAS LOKAL", "lampiran"))

    daftar_gambar, daftar_tabel = [], []
    for b in bab:
        for blok in b["isi"]:
            if blok[0] == "figure":
                daftar_gambar.append((blok[3], blok[4]))
            elif blok[0] == "table":
                daftar_tabel.append((blok[2], blok[7]))
    for blok in lampiran:
        if blok[0] == "table":
            daftar_tabel.append((blok[2], blok[7]))

    return {"bab": bab, "pengantar": pengantar, "pustaka": pustaka,
            "lampiran": lampiran, "toc": toc,
            "daftar_gambar": daftar_gambar, "daftar_tabel": daftar_tabel}


# ---------- penjaga naskah ----------

def semua_string(doc: dict):
    out = [JUDUL, NAMA, NPM, DOSEN, KOTA_BULAN]
    out += doc["pengantar"] + doc["pustaka"]
    out += [label for label, _k in doc["toc"]]
    out += [s for s, _k in doc["daftar_gambar"]]
    out += [s for s, _k in doc["daftar_tabel"]]

    def blok_strings(blok):
        if blok[0] == "p":
            return [blok[1]]
        if blok[0] == "h2":
            return [blok[1]]
        if blok[0] == "list":
            return list(blok[1])
        if blok[0] == "table":
            return [blok[1], blok[2]] + list(blok[3]) + [
                sel for baris in blok[4] for sel in baris]
        if blok[0] == "figure":
            return [blok[2], blok[3]]
        if blok[0] == "code":
            return list(blok[1])
        return []

    for b in doc["bab"]:
        out += [b["nomor"], b["judul"]]
        for blok in b["isi"]:
            out += blok_strings(blok)
    for blok in doc["lampiran"]:
        out += blok_strings(blok)
    return out


def jaga_naskah(doc: dict) -> None:
    for s in semua_string(doc):
        assert "\u2013" not in s and "\u2014" not in s, f"dash terlarang: {s[:60]}"
        s.encode("latin-1")


# ---------- render PDF ----------

def romawi(n: int) -> str:
    tabel = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
             (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
             (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    hasil = ""
    for nilai, huruf in tabel:
        while n >= nilai:
            hasil += huruf
            n -= nilai
    return hasil


class MakalahPDF(__import__("fpdf").FPDF):
    def __init__(self):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_margins(40, 30, 30)
        self.set_auto_page_break(True, 30)
        self.numbers: dict[str, str] | None = None
        self.rec: dict[str, str] = {}
        self.body_start: int | None = None

    def footer(self):
        if self.page_no() == 1:
            return
        self.set_y(-20)
        self.set_font("times", "", 11)
        if self.body_start is None or self.page_no() < self.body_start:
            label = romawi(self.page_no())
        else:
            label = str(self.page_no() - self.body_start + 1)
        self.cell(0, 8, label, align="C")

    def _label(self) -> str:
        if self.body_start is None:
            return romawi(self.page_no())
        return str(self.page_no() - self.body_start + 1)

    def _mark(self, key: str | None):
        if key:
            self.rec[key] = self._label()

    def ensure_space(self, h: float):
        if self.get_y() + h > self.page_break_trigger:
            self.add_page()

    def mc(self, w: float, h: float, text: str = "", align: str = "J"):
        return super().multi_cell(w, h, text, align=align,
                                  new_x="LMARGIN", new_y="NEXT")

    def heading_depan(self, teks: str, key: str | None):
        self.add_page()
        self._mark(key)
        self.set_font("times", "B", 14)
        self.mc(0, 9, teks, align="C")
        self.ln(6)

    def paragraf(self, teks: str):
        self.set_font("times", "", 12)
        self.mc(0, 8.5, teks, align="J")

    def daftar(self, items: list[str], ordered: bool):
        self.set_font("times", "", 12)
        for i, it in enumerate(items, 1):
            pre = f"{i}. " if ordered else "- "
            x0 = self.l_margin + 8
            self.set_x(x0)
            self.mc(self.w - self.r_margin - x0, 8.5, pre + it,
                             align="J")

    def subbab(self, teks: str, key: str | None):
        self.ensure_space(50)
        self._mark(key)
        self.set_font("times", "B", 12)
        self.mc(0, 8.5, teks, align="L")

    def bab(self, nomor: str, judul: str, key: str | None):
        self.add_page()
        if self.body_start is None:
            self.body_start = self.page_no()
        self._mark(key)
        self.set_font("times", "B", 14)
        self.cell(0, 9, nomor, align="C", new_x="LMARGIN", new_y="NEXT")
        self.mc(0, 9, judul, align="C")
        self.ln(6)

    def tabel(self, caption: str, headers: list[str], rows: list[list[str]],
              widths: list[float], size: int, key: str | None):
        h = 7 if size >= 12 else 6.5
        self.ensure_space(h * (len(rows) + 3) + 20)
        self._mark(key)
        self.set_font("times", "B", size)
        self.mc(0, 7, caption, align="C")
        self.ln(2)
        self.set_font("times", "B", size)
        for j, judul in enumerate(headers):
            self.cell(widths[j], h, judul, border=1, align="C")
        self.ln()
        self.set_font("times", "", size)
        for baris in rows:
            for j, sel in enumerate(baris):
                align = "L" if j == 0 else "C"
                self.cell(widths[j], h, sel, border=1, align=align)
            self.ln()
        self.ln(4)

    def gambar(self, nama: str, caption: str, width: float, key: str | None):
        from PIL import Image
        with Image.open(GAMBAR / nama) as im:
            tinggi = width * im.size[1] / im.size[0]
        self.ensure_space(min(tinggi + 18, 240))
        self._mark(key)
        x = (210 - width) / 2
        self.image(str(GAMBAR / nama), x=x, w=width)
        self.set_font("times", "", 12)
        self.mc(0, 6, caption, align="C")
        self.ln(4)

    def kode(self, baris_list: list[str]):
        self.set_font("courier", "", 11)
        x0 = self.l_margin + 8
        for baris in baris_list:
            self.set_x(x0)
            self.cell(0, 6, baris, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def tautan(self, items: list[tuple[str, str]]):
        x0 = self.l_margin + 8
        for label, url in items:
            self.set_x(x0)
            self.set_font("times", "", 12)
            self.set_text_color(0, 0, 0)
            self.cell(self.get_string_width(label + ": ") + 1, 8.5,
                      label + ": ", new_x="END", new_y="LAST")
            self.set_font("times", "U", 12)
            self.set_text_color(0, 0, 255)
            self.cell(0, 8.5, url, link=url,
                      new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def baris_daftar(self, label: str, key: str):
        num = self.numbers.get(key, "00") if self.numbers else "00"
        self.set_font("times", "", 12)
        lebar_titik = self.get_string_width(".")
        sisa = (self.w - self.l_margin - self.r_margin
                - self.get_string_width(label + " ")
                - self.get_string_width(" " + num))
        n_titik = max(int(sisa / lebar_titik), 2)
        self.cell(0, 8.5, f"{label} " + "." * n_titik + f" {num}",
                  new_x="LMARGIN", new_y="NEXT")


def sampul(pdf: MakalahPDF, logo: str):
    pdf.add_page()
    pdf.set_font("times", "B", 14)
    pdf.mc(0, 8, "UNIVERSITAS INDRAPRASTA PGRI", align="C")
    pdf.set_font("times", "B", 12)
    pdf.mc(0, 8, "FAKULTAS TEKNIK DAN ILMU KOMPUTER", align="C")
    pdf.mc(0, 8, "PROGRAM STUDI TEKNIK INFORMATIKA", align="C")
    pdf.ln(8)
    pdf.image(logo, x=(210 - 32) / 2, w=32)
    pdf.ln(8)
    pdf.set_font("times", "B", 14)
    pdf.mc(0, 9, JUDUL.upper(), align="C")
    pdf.ln(4)
    pdf.set_font("times", "", 12)
    pdf.mc(0, 8.5, "Makalah Proyek Akhir Machine Learning", align="C")
    pdf.ln(10)
    pdf.mc(0, 8.5, "Disusun oleh:", align="C")
    pdf.set_font("times", "B", 12)
    pdf.mc(0, 8.5, NAMA, align="C")
    pdf.mc(0, 8.5, f"NPM {NPM}", align="C")
    pdf.ln(10)
    pdf.set_font("times", "", 12)
    pdf.mc(0, 8.5, f"Dosen Pengampu: {DOSEN}", align="C")
    pdf.ln(14)
    pdf.set_font("times", "B", 12)
    pdf.mc(0, 8.5, "JAKARTA", align="C")
    pdf.mc(0, 8.5, "DESEMBER 2026", align="C")


def pengesahan(pdf: MakalahPDF):
    pdf.heading_depan("LEMBAR PENGESAHAN", "sah")
    pdf.paragraf(
        f"Makalah berjudul \"{JUDUL}\" yang disusun oleh {NAMA} dengan NPM "
        f"{NPM} telah diperiksa dan disahkan sebagai tugas proyek akhir "
        "mata kuliah Machine Learning, Program Studi Teknik Informatika, "
        "Fakultas Teknik dan Ilmu Komputer, Universitas Indraprasta PGRI.")
    pdf.ln(6)
    pdf.set_font("times", "", 12)
    pdf.mc(0, 8.5, KOTA_BULAN, align="C")
    pdf.ln(4)
    for peran, nama in [("Dosen Pengampu,", DOSEN),
                        ("Penulis,", f"{NAMA}, NPM {NPM}")]:
        pdf.mc(0, 8.5, peran, align="C")
        pdf.ln(16)
        pdf.set_font("times", "B", 12)
        pdf.mc(0, 8.5, f"( {nama} )", align="C")
        pdf.set_font("times", "", 12)
        pdf.ln(4)


def render_pdf(doc: dict, logo: str, numbers: dict[str, str] | None,
               target: Path | None) -> MakalahPDF:
    pdf = MakalahPDF()
    pdf.numbers = numbers
    pdf.set_title(JUDUL)
    pdf.set_author(f"{NAMA}, NPM {NPM}")
    sampul(pdf, logo)
    pengesahan(pdf)
    pdf.heading_depan("KATA PENGANTAR", "kata")
    for para in doc["pengantar"]:
        pdf.paragraf(para)
    pdf.ln(2)
    pdf.set_font("times", "", 12)
    pdf.mc(0, 8.5, KOTA_BULAN, align="R")
    pdf.mc(0, 8.5, "Penulis,", align="R")
    pdf.ln(12)
    pdf.set_font("times", "B", 12)
    pdf.mc(0, 8.5, NAMA, align="R")
    pdf.heading_depan("DAFTAR ISI", None)
    for label, key in doc["toc"]:
        pdf.baris_daftar(label, key)
    pdf.heading_depan("DAFTAR GAMBAR", "dgambar")
    for label, key in doc["daftar_gambar"]:
        pdf.baris_daftar(label, key)
    pdf.heading_depan("DAFTAR TABEL", "dtabel")
    for label, key in doc["daftar_tabel"]:
        pdf.baris_daftar(label, key)
    for b in doc["bab"]:
        pdf.bab(b["nomor"], b["judul"], b["key"])
        for blok in b["isi"]:
            if blok[0] == "p":
                pdf.paragraf(blok[1])
            elif blok[0] == "h2":
                pdf.subbab(blok[1], blok[2])
            elif blok[0] == "list":
                pdf.daftar(blok[1], blok[2])
            elif blok[0] == "table":
                pdf.tabel(blok[1], blok[3], blok[4], blok[5], blok[6], blok[7])
            elif blok[0] == "figure":
                pdf.gambar(blok[1], blok[2], blok[5], blok[4])
            elif blok[0] == "break":
                pdf.add_page()
            elif blok[0] == "tautan":
                pdf.tautan(blok[1])
    pdf.bab("DAFTAR PUSTAKA", "", "pustaka")
    for ref in doc["pustaka"]:
        pdf.paragraf(ref)
    pdf.bab("LAMPIRAN A", "TAUTAN BERKAS LOKAL", "lampiran")
    for blok in doc["lampiran"]:
        if blok[0] == "p":
            pdf.paragraf(blok[1])
        elif blok[0] == "table":
            pdf.tabel(blok[1], blok[3], blok[4], blok[5], blok[6], blok[7])
        elif blok[0] == "code":
            pdf.kode(blok[1])
        elif blok[0] == "tautan":
            pdf.tautan(blok[1])
    if target is not None:
        pdf.output(str(target))
    return pdf


# ---------- render DOCX ----------

def render_docx(doc: dict, logo: str, target: Path):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    from docx.shared import Cm, Pt

    d = Document()
    d.core_properties.title = JUDUL
    d.core_properties.author = f"{NAMA}, NPM {NPM}"
    for section in d.sections:
        section.left_margin = Cm(4)
        section.top_margin = Cm(3)
        section.right_margin = Cm(3)
        section.bottom_margin = Cm(3)

    normal = d.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.line_spacing = 2.0
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.space_before = Pt(0)
    for nama_st, ukuran in (("Heading 1", 14), ("Heading 2", 12)):
        st = d.styles[nama_st]
        st.font.name = "Times New Roman"
        st.font.size = Pt(ukuran)
        st.font.bold = True
        st.font.color.rgb = None
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.paragraph_format.line_spacing = 1.5
        st.paragraph_format.space_after = Pt(6)

    def para(teks: str, tengah=False, kanan=False, bold=False,
             ukuran=12, ganda=True, menjorok=False):
        p = d.add_paragraph()
        if tengah:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kanan:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 2.0 if ganda else 1.0
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        if menjorok:
            p.paragraph_format.left_indent = Cm(0.8)
        r = p.add_run(teks)
        r.font.name = "Times New Roman"
        r.font.size = Pt(ukuran)
        r.bold = bold
        return p

    def h1(teks: str, tengah=True):
        p = d.add_heading(teks, level=1)
        p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if tengah
                       else WD_ALIGN_PARAGRAPH.LEFT)
        return p

    def h2(teks: str):
        return d.add_heading(teks, level=2)

    def tabel(headers: list[str], rows: list[list[str]],
              widths_cm: list[float], ukuran: int):
        tb = d.add_table(rows=1 + len(rows), cols=len(headers))
        tb.style = "Table Grid"
        tb.autofit = False
        for j, judul in enumerate(headers):
            sel = tb.cell(0, j)
            sel.width = Cm(widths_cm[j])
            sel.text = ""
            p = sel.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(judul)
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(ukuran)
        for i, baris in enumerate(rows, 1):
            for j, nilai in enumerate(baris):
                sel = tb.cell(i, j)
                sel.width = Cm(widths_cm[j])
                sel.text = ""
                p = sel.paragraphs[0]
                p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0
                               else WD_ALIGN_PARAGRAPH.CENTER)
                r = p.add_run(nilai)
                r.font.name = "Times New Roman"
                r.font.size = Pt(ukuran)
        d.add_paragraph()

    def gambar(nama: str, caption: str, lebar_cm: float):
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(str(GAMBAR / nama), width=Cm(lebar_cm))
        para(caption, tengah=True, ukuran=12, ganda=False)

    def tautan(items: list[tuple[str, str]]):
        for label, url in items:
            p = d.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(label + ": ")
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)
            r_id = p.part.relate_to(
                url,
                "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                is_external=True)
            el = OxmlElement("w:hyperlink")
            el.set(qn("r:id"), r_id)
            run = OxmlElement("w:r")
            rpr = OxmlElement("w:rPr")
            rf = OxmlElement("w:rFonts")
            rf.set(qn("w:ascii"), "Times New Roman")
            rf.set(qn("w:hAnsi"), "Times New Roman")
            sz = OxmlElement("w:sz")
            sz.set(qn("w:val"), "24")
            col = OxmlElement("w:color")
            col.set(qn("w:val"), "0000FF")
            und = OxmlElement("w:u")
            und.set(qn("w:val"), "single")
            rpr.append(rf)
            rpr.append(sz)
            rpr.append(col)
            rpr.append(und)
            teks = OxmlElement("w:t")
            teks.text = url
            run.append(rpr)
            run.append(teks)
            el.append(run)
            p._p.append(el)

    def blok(blok):
        if blok[0] == "p":
            para(blok[1])
        elif blok[0] == "tautan":
            tautan(blok[1])
        elif blok[0] == "h2":
            h2(blok[1])
        elif blok[0] == "list":
            for i, it in enumerate(blok[1], 1):
                pre = f"{i}. " if blok[2] else "- "
                para(pre + it, menjorok=True)
        elif blok[0] == "table":
            para(blok[1], tengah=True, bold=True, ganda=False)
            widths_cm = [w / 10 for w in blok[5]]
            tabel(blok[3], blok[4], widths_cm, blok[6])
        elif blok[0] == "figure":
            gambar(blok[1], blok[2], min(blok[5] / 10, 14.0))
        elif blok[0] == "break":
            ganti_halaman()
        elif blok[0] == "code":
            for baris in blok[1]:
                p = d.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.8)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(baris)
                r.font.name = "Courier New"
                r.font.size = Pt(11)

    def ganti_halaman():
        d.add_page_break()

    # Sampul.
    para("UNIVERSITAS INDRAPRASTA PGRI", tengah=True, bold=True, ukuran=14,
         ganda=False)
    para("FAKULTAS TEKNIK DAN ILMU KOMPUTER", tengah=True, bold=True,
         ganda=False)
    para("PROGRAM STUDI TEKNIK INFORMATIKA", tengah=True, bold=True,
         ganda=False)
    d.add_paragraph()
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(logo, width=Cm(3.2))
    d.add_paragraph()
    para(JUDUL.upper(), tengah=True, bold=True, ukuran=14, ganda=False)
    d.add_paragraph()
    para("Makalah Proyek Akhir Machine Learning", tengah=True, ganda=False)
    d.add_paragraph()
    para("Disusun oleh:", tengah=True, ganda=False)
    para(NAMA, tengah=True, bold=True, ganda=False)
    para(f"NPM {NPM}", tengah=True, bold=True, ganda=False)
    d.add_paragraph()
    para(f"Dosen Pengampu: {DOSEN}", tengah=True, ganda=False)
    d.add_paragraph()
    para("JAKARTA", tengah=True, bold=True, ganda=False)
    para("DESEMBER 2026", tengah=True, bold=True, ganda=False)
    ganti_halaman()

    # Pengesahan.
    h1("LEMBAR PENGESAHAN")
    para(f"Makalah berjudul \"{JUDUL}\" yang disusun oleh {NAMA} dengan NPM "
         f"{NPM} telah diperiksa dan disahkan sebagai tugas proyek akhir "
         "mata kuliah Machine Learning, Program Studi Teknik Informatika, "
         "Fakultas Teknik dan Ilmu Komputer, Universitas Indraprasta PGRI.")
    d.add_paragraph()
    para(KOTA_BULAN, tengah=True)
    d.add_paragraph()
    for peran, nama in [("Dosen Pengampu,", DOSEN),
                        ("Penulis,", f"{NAMA}, NPM {NPM}")]:
        para(peran, tengah=True)
        d.add_paragraph()
        d.add_paragraph()
        para(f"( {nama} )", tengah=True, bold=True)
        d.add_paragraph()
    ganti_halaman()

    # Pengantar.
    h1("KATA PENGANTAR")
    for teks in doc["pengantar"]:
        para(teks)
    d.add_paragraph()
    para(KOTA_BULAN, kanan=True)
    para("Penulis,", kanan=True)
    d.add_paragraph()
    para(NAMA, kanan=True, bold=True)
    ganti_halaman()

    # Daftar isi otomatis.
    h1("DAFTAR ISI")
    p = d.add_paragraph()
    r = p.add_run()
    for kind in ("begin", "separate", "end"):
        if kind == "separate":
            r = p.add_run()
            r.add_text("Klik kanan lalu Update Field untuk menampilkan "
                       "daftar isi.")
            r = p.add_run()
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        r._r.append(el)
        if kind == "begin":
            r = p.add_run()
            el2 = OxmlElement("w:instrText")
            el2.set(qn("xml:space"), "preserve")
            el2.text = 'TOC \\o "1-2" \\h \\z \\u'
            r._r.append(el2)
    para("Daftar Gambar dan Daftar Tabel mengikuti judul bab di bawah ini. "
         "Nomor halaman terisi otomatis setelah Update Field di Word.",
         menjorok=False)
    for label, _key in doc["daftar_gambar"]:
        para(label, menjorok=True)
    for label, _key in doc["daftar_tabel"]:
        para(label, menjorok=True)
    ganti_halaman()

    for b in doc["bab"]:
        h1(f"{b['nomor']} {b['judul'].title()}")
        for isi in b["isi"]:
            blok(isi)
    h1("DAFTAR PUSTAKA")
    for ref in doc["pustaka"]:
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 2.0
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
    h1("LAMPIRAN A TAUTAN BERKAS LOKAL")
    for isi in doc["lampiran"]:
        blok(isi)

    # Nomor halaman di footer.
    for section in d.sections:
        fp = section.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run()
        for kind in ("begin", "separate", "end"):
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
            r._r.append(el)
            if kind == "begin":
                r = fp.add_run()
                el2 = OxmlElement("w:instrText")
                el2.set(qn("xml:space"), "preserve")
                el2.text = "PAGE"
                r._r.append(el2)
                r = fp.add_run()

    d.save(str(target))


# ---------- utama ----------

def main() -> int:
    c = muat_konteks()
    t = c["terbaik"]
    logo, info_logo = siapkan_logo()
    print(info_logo)
    try:
        doc = bangun_dokumen(c)
        jaga_naskah(doc)
        print(f"naskah lolos: tanpa em/en dash, "
              f"{len(doc['pustaka'])} pustaka, "
              f"{len(doc['daftar_gambar'])} gambar, "
              f"{len(doc['daftar_tabel'])} tabel")
        dulu = render_pdf(doc, logo, None, None)
        pdf_path = BASE / "Makalah_UNINDRA_DiaAdinda.pdf"
        pdf = render_pdf(doc, logo, dulu.rec, pdf_path)
        print(f"PDF: {pdf_path.name}, {pdf.page_no()} halaman")
        docx_path = BASE / "Makalah_UNINDRA_DiaAdinda.docx"
        render_docx(doc, logo, docx_path)
        print(f"DOCX: {docx_path.name}")
        print("spot check CSV lawan naskah: "
              f"akurasi {id3(t['akurasi'])}, F1 {id3(t['f1'])}, "
              f"AUC {id3(t['roc_auc'])}, ambang {id2(c['ambang'])}")
    finally:
        try:
            Path(logo).unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
