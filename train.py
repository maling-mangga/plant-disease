"""Latih model deteksi penyakit tanaman.

Dataset: plant_disease_dataset.csv (10.000 baris, 4 fitur numerik,
target biner disease_present). Keluaran: model_plant.joblib,
hasil_*.csv, dan 5 gambar di folder gambar/.
"""
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
DATA = BASE / "plant_disease_dataset.csv"
GAMBAR = BASE / "gambar"
GAMBAR.mkdir(exist_ok=True)

FITUR = ["temperature", "humidity", "rainfall", "soil_pH"]
TARGET = "disease_present"
SEED = 42

sns.set_theme(style="whitegrid")


def buat_pipeline(model):
    """Pipeline preprocessing numerik + model."""
    pra = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    return Pipeline([("pra", pra), ("model", model)])


def grid_lr(pipe, X, y, cw):
    """GridSearchCV LogisticRegression.

    Gaya baru sklearn 1.10: regularisasi memakai alpha + l1_ratio
    (alpha setara 1/C, solver saga mendukung semua nilai l1_ratio).
    Fallback sklearn lama: C + penalty + solver klasik.
    """
    import inspect

    baru = "alpha" in inspect.signature(LogisticRegression).parameters
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    if baru:
        est = buat_pipeline(LogisticRegression(
            solver="saga", max_iter=5000, class_weight=cw,
            random_state=SEED))
        grid = {"model__alpha": [0.01, 0.1, 1.0, 10.0],
                "model__l1_ratio": [0.0, 0.5, 1.0]}
    else:  # pragma: no cover
        est = pipe
        grid = {"model__C": [0.1, 1.0, 5.0],
                "model__penalty": ["l1", "l2"],
                "model__solver": ["liblinear"]}
    gs = GridSearchCV(est, grid, scoring="f1", cv=cv, n_jobs=-1)
    gs.fit(X, y)
    return gs


def main():
    df = pd.read_csv(DATA)
    print(f"Data: {df.shape}, null total: {int(df.isnull().sum().sum())}")
    print(df[TARGET].value_counts().to_string())

    # EDA gambar 1: distribusi target + sebaran fitur per kelas + korelasi.
    fig, axs = plt.subplots(2, 4, figsize=(16, 9))
    fig.suptitle("EDA penyakit tanaman", fontsize=14, fontweight="bold")
    sns.countplot(x=df[TARGET], hue=df[TARGET], palette=["#8fd0a5", "#e58aa5"],
                  legend=False, ax=axs[0, 0])
    axs[0, 0].set_title("Distribusi target")
    sns.heatmap(df[FITUR + [TARGET]].corr(), annot=True, fmt=".2f",
                cmap="RdYlGn", ax=axs[0, 1])
    axs[0, 1].set_title("Korelasi")
    for ax in (axs[0, 2], axs[0, 3]):
        ax.axis("off")
    axs[0, 2].text(0.5, 0.5, f"n = {len(df)}\nminoritas: "
                   f"{df[TARGET].mean():.1%}\nnull: {int(df.isnull().sum().sum())}",
                   ha="center", va="center", fontsize=11,
                   bbox=dict(boxstyle="round", facecolor="#FFF5F7"))
    for i, f in enumerate(FITUR):
        sns.boxplot(x=df[TARGET], y=df[f], hue=df[TARGET],
                    palette=["#8fd0a5", "#e58aa5"], legend=False, ax=axs[1, i])
        axs[1, i].set_title(f"Sebaran {f} per kelas")
        axs[1, i].set_xlabel("0 sehat / 1 sakit")
    fig.tight_layout()
    fig.savefig(GAMBAR / "01_eda.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Split 80:20 stratified.
    X = df[FITUR]
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Train {X_tr.shape}, test {X_te.shape}")

    # Imbalance: pakai class_weight bila minoritas < 35%.
    minor = min(y_tr.mean(), 1 - y_tr.mean())
    pakai_cw = minor < 0.35
    cw = "balanced" if pakai_cw else None
    print(f"Minoritas train: {minor:.1%}, class_weight: {cw}")

    model_awal = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight=cw,
                                                 random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight=cw,
                                               random_state=SEED, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
        "KNN": KNeighborsClassifier(),
    }
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    skor_cv = {}
    for nama, m in model_awal.items():
        s = cross_val_score(buat_pipeline(m), X_tr, y_tr, cv=cv5,
                            scoring="f1", n_jobs=-1)
        skor_cv[nama] = s
        print(f"CV F1 {nama}: {s.mean():.4f} +- {s.std():.4f}")

    # Tuning: GridSearchCV untuk LR dan KNN, RandomizedSearchCV 12 iter
    # untuk RF dan GB.
    hasil = {}
    gs_lr = grid_lr(buat_pipeline(
        LogisticRegression(max_iter=3000, class_weight=cw, random_state=SEED)),
        X_tr, y_tr, cw)
    hasil["LogisticRegression"] = gs_lr
    print(f"LR terbaik: {gs_lr.best_score_:.4f} {gs_lr.best_params_}")

    gb_base = GradientBoostingClassifier(random_state=SEED)
    rs_gb = RandomizedSearchCV(
        buat_pipeline(gb_base),
        {"model__n_estimators": [100, 200, 300],
         "model__learning_rate": [0.05, 0.1, 0.2],
         "model__max_depth": [2, 3, 4, 5],
         "model__subsample": [0.8, 1.0]},
        n_iter=12, scoring="f1", cv=cv5, random_state=SEED, n_jobs=-1)
    rs_gb.fit(X_tr, y_tr)
    hasil["GradientBoosting"] = rs_gb
    print(f"GB terbaik: {rs_gb.best_score_:.4f} {rs_gb.best_params_}")

    rs_rf = RandomizedSearchCV(
        buat_pipeline(RandomForestClassifier(class_weight=cw, random_state=SEED,
                                             n_jobs=-1)),
        {"model__n_estimators": [150, 250, 400],
         "model__max_depth": [None, 10, 20, 30],
         "model__min_samples_split": [2, 5, 10],
         "model__min_samples_leaf": [1, 2, 4]},
        n_iter=12, scoring="f1", cv=cv5, random_state=SEED, n_jobs=-1)
    rs_rf.fit(X_tr, y_tr)
    hasil["RandomForest"] = rs_rf
    print(f"RF terbaik: {rs_rf.best_score_:.4f} {rs_rf.best_params_}")

    gs_knn = GridSearchCV(
        buat_pipeline(KNeighborsClassifier()),
        {"model__n_neighbors": [3, 5, 7, 11, 15, 21],
         "model__weights": ["uniform", "distance"],
         "model__p": [1, 2]},
        scoring="f1", cv=cv5, n_jobs=-1)
    gs_knn.fit(X_tr, y_tr)
    hasil["KNN"] = gs_knn
    print(f"KNN terbaik: {gs_knn.best_score_:.4f} {gs_knn.best_params_}")

    # Model terbaik = F1 CV tertinggi (skor tuning).
    terbaik = max(hasil, key=lambda k: hasil[k].best_score_)
    best_pipe = hasil[terbaik].best_estimator_
    print(f"Model terbaik: {terbaik} (F1 CV {hasil[terbaik].best_score_:.4f})")

    # Threshold dari kurva PR hasil cross_val_predict (max F1).
    prob_cv = cross_val_predict(best_pipe, X_tr, y_tr, cv=cv5,
                                method="predict_proba")[:, 1]
    pres, rec, thr = precision_recall_curve(y_tr, prob_cv)
    f1s = 2 * pres * rec / np.maximum(pres + rec, 1e-12)
    i_best = int(np.argmax(f1s))
    ambang = float(thr[max(i_best - 1, 0)]) if i_best > 0 else 0.5
    ambang = float(np.clip(ambang, 0.05, 0.95))
    print(f"Ambang PR max F1: {ambang:.3f} (F1 CV {f1s[i_best]:.4f})")

    # Metrik test untuk semua model tuning pada ambang default 0.5,
    # plus baris model terbaik pada ambang PR.
    baris = []
    for nama, gs in hasil.items():
        p = gs.best_estimator_.predict(X_te)
        pr = gs.best_estimator_.predict_proba(X_te)[:, 1]
        baris.append({
            "model": nama, "ambang": 0.5,
            "cv_f1_mean": float(gs.best_score_),
            "akurasi": accuracy_score(y_te, p),
            "presisi": precision_score(y_te, p, zero_division=0),
            "recall": recall_score(y_te, p, zero_division=0),
            "f1": f1_score(y_te, p, zero_division=0),
            "roc_auc": roc_auc_score(y_te, pr),
            "avg_precision": average_precision_score(y_te, pr),
            "params": str(gs.best_params_),
        })
    prob_te = best_pipe.predict_proba(X_te)[:, 1]
    pred_te = (prob_te >= ambang).astype(int)
    baris.append({
        "model": f"{terbaik} (ambang PR {ambang:.2f})", "ambang": ambang,
        "cv_f1_mean": float(hasil[terbaik].best_score_),
        "akurasi": accuracy_score(y_te, pred_te),
        "presisi": precision_score(y_te, pred_te, zero_division=0),
        "recall": recall_score(y_te, pred_te, zero_division=0),
        "f1": f1_score(y_te, pred_te, zero_division=0),
        "roc_auc": roc_auc_score(y_te, prob_te),
        "avg_precision": average_precision_score(y_te, prob_te),
        "params": str(hasil[terbaik].best_params_),
    })
    metrik = pd.DataFrame(baris)
    metrik.to_csv(BASE / "hasil_metrik.csv", index=False)
    cv_df = pd.DataFrame(
        {k: v for k, v in skor_cv.items()}).melt(
        var_name="model", value_name="f1")
    cv_df.to_csv(BASE / "hasil_perbandingan_cv.csv", index=False)
    print(metrik[["model", "akurasi", "presisi", "recall", "f1",
                  "roc_auc"]].to_string(index=False))

    # Gambar 2: perbandingan F1 CV antar model.
    fig, ax = plt.subplots(figsize=(8, 5))
    nama_m = list(skor_cv)
    rerata = [skor_cv[k].mean() for k in nama_m]
    sebar = [skor_cv[k].std() for k in nama_m]
    warna = ["#e58aa5" if k == terbaik else "#b7a6c9" for k in nama_m]
    ax.bar(nama_m, rerata, yerr=sebar, color=warna, edgecolor="#7a4a5e",
           capsize=5)
    ax.set_title("Perbandingan F1 CV 5 lipat")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    for x, v in zip(nama_m, rerata):
        ax.text(x, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(GAMBAR / "02_perbandingan.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Gambar 3: kurva ROC dan PR model terbaik di data test.
    fpr, tpr, _ = roc_curve(y_te, prob_te)
    pr_, rc_, _ = precision_recall_curve(y_te, prob_te)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    axs[0].plot(fpr, tpr, color="#D6336C", lw=2,
                label=f"AUC {auc(fpr, tpr):.3f}")
    axs[0].plot([0, 1], [0, 1], "--", color="gray")
    axs[0].set_title(f"ROC {terbaik}")
    axs[0].set_xlabel("FPR")
    axs[0].set_ylabel("TPR")
    axs[0].legend()
    axs[1].plot(rc_, pr_, color="#7a4a5e", lw=2,
                label=f"AP {average_precision_score(y_te, prob_te):.3f}")
    axs[1].axvline(recall_score(y_te, pred_te), color="#e58aa5",
                   ls="--", label=f"ambang {ambang:.2f}")
    axs[1].set_title(f"Precision Recall {terbaik}")
    axs[1].set_xlabel("Recall")
    axs[1].set_ylabel("Precision")
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(GAMBAR / "03_roc_pr.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Gambar 4: confusion matrix model terbaik pada ambang PR.
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cm = confusion_matrix(y_te, pred_te)
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu", ax=ax)
    ax.set_title(f"Confusion matrix {terbaik} (ambang {ambang:.2f})")
    ax.set_xlabel("Prediksi (0 sehat, 1 sakit)")
    ax.set_ylabel("Aktual")
    fig.tight_layout()
    fig.savefig(GAMBAR / "04_confusion.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Gambar 5: feature importance (koefisien / bawaan / permutasi).
    model = best_pipe.named_steps["model"]
    if hasattr(model, "coef_"):
        nilai = np.abs(np.asarray(model.coef_).ravel())
        judul = "above: nilai mutlak koefisien"
    elif hasattr(model, "feature_importances_"):
        nilai = np.asarray(model.feature_importances_)
        judul = "bawaan model"
    else:
        Xt = best_pipe.named_steps["pra"].transform(X_te)
        r = permutation_importance(model, Xt, y_te, n_repeats=10,
                                   random_state=SEED, scoring="f1")
        nilai = r.importances_mean
        judul = "permutation importance (F1)"
    urut = np.argsort(nilai)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([FITUR[i] for i in urut], nilai[urut], color="#e58aa5",
            edgecolor="#7a4a5e")
    ax.set_title(f"Feature importance {terbaik} ({judul})")
    fig.tight_layout()
    fig.savefig(GAMBAR / "05_importance.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Sanity: median per kelas sebagai contoh sehat vs sakit.
    med = df.groupby(TARGET)[FITUR].median()
    print("Median per kelas:")
    print(med.to_string())
    for kelas in (0, 1):
        contoh = med.loc[[kelas]]
        prb = float(best_pipe.predict_proba(contoh)[0, 1])
        pred = int(prb >= ambang)
        label = "sehat" if kelas == 0 else "sakit"
        print(f"Contoh {label}: prob sakit {prb:.3f} -> prediksi "
              f"{'sakit' if pred else 'sehat'} (ambang {ambang:.2f})")

    # Simpan bundel joblib.
    rentang = {f: (float(X_tr[f].min()), float(X_tr[f].max())) for f in FITUR}
    joblib.dump({"pipeline": best_pipe, "model_name": terbaik,
                 "threshold": ambang, "fitur": FITUR, "rentang": rentang,
                 "median_per_kelas": med.to_dict(),
                 "metrik_test": metrik[metrik["model"].str.startswith(terbaik)]
                 .to_dict("records")},
                BASE / "model_plant.joblib")
    print("Tersimpan: model_plant.joblib, hasil_metrik.csv, "
          "hasil_perbandingan_cv.csv, 5 gambar.")


if __name__ == "__main__":
    main()
