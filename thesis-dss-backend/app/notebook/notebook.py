# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown] id="14fc3cd5"
# # Segmentasi Nasabah K-Means++ (RFM, Purchase Only) → FAHP → Modified VIKOR
#
# Peta notebook → Bab 4:
# | Bagian notebook | Isi | Bab laporan |
# |---|---|---|
# | Setup | Lingkungan lokal dan pemuatan `spending_data.csv` | — |
# | 4.1 | EDA, preprocessing, ekstraksi fitur RFM/LRFM | **4.1** |
# | 4.2 | K-Means++, pemilihan model, profil cluster RFM | **4.2** |
# | 4.3 | FAHP, VIKOR global, VIKOR termodifikasi, rekomendasi | **4.3.1–4.3.4** |
# | 4.4 | Validasi kompromi dan sensitivitas 121 skenario | **4.4.1–4.4.2** |
# | 4.5 | Pembahasan dan keterbatasan (non-komputasi) | **4.5** |
#
# > Jalankan **berurutan dari atas ke bawah** (Run All) di Jupyter/VS Code. Dataset
# > `spending_data.csv` dibaca dari root workspace; semua fungsi bantu didefinisikan sebelum dipakai.

# %% [markdown] id="setup-config"
# # **Setup dan Konfigurasi**
#
# Sel ini menyiapkan lingkungan lokal (bukan Google Colab): menetapkan root workspace,
# memverifikasi dataset `spending_data.csv`, dan mengimpor modul backend `thesis-dss-backend`
# yang dipakai pada Bab 4. Nilai `RANDOM_STATE = 42` ditetapkan sekali di sini dan tidak
# diubah pada proses berikutnya.

# %% [markdown] id="setup-clone"
# ## Siapkan working directory dan path modul
# Notebook dijalankan langsung dari workspace yang memuat `spending_data.csv` dan folder
# `thesis-dss-backend`; tidak ada clone repositori maupun unduhan dataset.

# %% id="79c5d456"
import os, sys
from pathlib import Path

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / "spending_data.csv").is_file() and (p / "thesis-dss-backend").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError(
        "Root workspace tidak ditemukan. Jalankan notebook dari dalam folder yang memuat "
        "'spending_data.csv' dan folder 'thesis-dss-backend'."
    )
os.chdir(ROOT)
if str(ROOT / "thesis-dss-backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "thesis-dss-backend"))
print("Working dir:", os.getcwd())
print("Dataset    :", ROOT / "spending_data.csv")

# %% [markdown] id="setup-dataset"
# ## Verifikasi dataset transaksi
# Dataset sudah tersedia secara lokal sebagai `spending_data.csv`; sel ini hanya memastikan
# file ada sebelum 4.1 memuatnya. Tidak ada unduhan Kaggle.

# %% id="ccaad92b"
DATA_PATH = ROOT / "spending_data.csv"
assert DATA_PATH.is_file(), f"Dataset tidak ditemukan: {DATA_PATH}"
print("Dataset:", DATA_PATH, f"({DATA_PATH.stat().st_size / 1_048_576:.2f} MB)")

# %% [markdown] id="setup-import"
# ## Impor pustaka dan modul backend
# Seluruh fungsi `app.core.*` dan `app.db.*` diimpor apa adanya. `RANDOM_STATE = 42`
# dipakai konsisten pada pencarian K-Means++ dan benchmark.

# %% id="9020bb72"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

# preprocessing
from app.core.preprocessing.data_cleaning import (
    remove_duplicates, removed_invalid_records,
    cap_outlier_iqr_matrix, conditional_log_transform_matrix,
)
from app.core.preprocessing.feature_extraction import extract_rfm, extract_lrfm
# clustering
from app.core.clustering.normalization import z_score_normalize, z_score_inverse_transform
from app.core.clustering.elbow_method import run_elbow_search, detect_elbow_point
from app.core.clustering.silhouette_score import silhouette_score, silhouette_samples
# FAHP
from app.db.metadata_repo import (
    FAHP_MAIN_CRITERIA_LABELS, FAHP_MAIN_CRITERIA_MATRIX,
    FAHP_RISIKO_SUBCRITERIA_LABELS, FAHP_RISIKO_SUBCRITERIA_MATRIX,
    FAHP_HUBUNGAN_SUBCRITERIA_LABELS, FAHP_HUBUNGAN_SUBCRITERIA_MATRIX,
    VIKOR_CRITERIA_LABELS, VIKOR_CRITERIA_TYPES, VIKOR_DECISION_MATRIX,
    VIKOR_STRATEGY_LABELS, get_target_vectors_matrix,
)
from app.core.fahp.tfn_conversion import build_tfn_matrix_from_crisp
from app.core.fahp.consistency_check import check_consistency_from_crisp
from app.core.fahp.slsqp.solver import solve_slsqp
from app.core.fahp.defuzzification import defuzzify_and_rank
from app.core.fahp.hierarchical_weights import compute_global_weights, global_weights_to_vector
# VIKOR
from app.core.vikor.compromise_index import (
    compute_utility_measure, compute_regret_measure, compute_compromise_index,
)
from app.core.vikor.decision_matrix import get_best_and_worst_per_criterion, normalize_decision_matrix
from app.core.vikor.modified_vikor import validate_compromise_solution, modified_vikor
from app.core.vikor.sensitivity_metric import evaluate_stability, compute_spearman_rho

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.titlesize"] = 12
RANDOM_STATE = 42

# %% [markdown] id="41-title"
# # **4.1 Pengumpulan dan Prapemrosesan Data Awal**

# %% [markdown] id="411-title"
# ## **4.1.1 Hasil Pengumpulan, Pemeriksaan, dan Penyaringan Data**
#
# Memuat dataset mentah, memeriksa kualitas data (missing, duplikasi, rentang tanggal),
# menyaring hanya transaksi `Purchase`, lalu mengaudit statistik deskriptif dan distribusi
# kategorikal/bulanan sebagai dasar Tabel 4.1–4.4 dan Gambar 4.1–4.3.

# %% [markdown] id="411-load"
# ### Memuat dataset dan menyeragamkan tipe tanggal
# Kolom `Transaction Date` dikonversi ke `datetime`; nilai yang gagal diparse menjadi `NaT`
# dan dihitung sebagai tanggal tidak valid.

# %% id="2c8d419a"
df_raw = pd.read_csv(DATA_PATH)
df_raw["Transaction Date"] = pd.to_datetime(df_raw["Transaction Date"], errors="coerce")
print("Shape:", df_raw.shape)
df_raw.info()

# %% [markdown] id="411-quality"
# ### Pemeriksaan kualitas data mentah (Tabel 4.1)
# Menampilkan cuplikan data, statistik deskriptif, jumlah missing value per kolom,
# duplikasi `Transaction ID`, rentang tanggal, dan jumlah tanggal tidak valid.

# %% id="da3b5c35"
display(df_raw.head())
display(df_raw.describe(include="all").T)
print("Missing values per kolom:"); display(df_raw.isna().sum())
print("Duplicate Transaction ID :", df_raw.duplicated("Transaction ID").sum())
print("Rentang tanggal          :", df_raw["Transaction Date"].min().date(), "s.d.", df_raw["Transaction Date"].max().date())
print("Tanggal invalid          :", df_raw["Transaction Date"].isna().sum())

# %% [markdown] id="411-type"
# ### Distribusi `Transaction Type` (Tabel 4.2 dan Gambar 4.1)
# Menghitung jumlah dan persentase tiap tipe transaksi, lalu membandingkan distribusi
# `Transaction Amount` antar tipe untuk melihat bias nominal.

# %% id="371fc55a"
type_table = pd.DataFrame({
    "count": df_raw["Transaction Type"].value_counts(),
    "pct": (df_raw["Transaction Type"].value_counts(normalize=True) * 100).round(2),
})
display(type_table)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
bars = axes[0].bar(type_table.index.astype(str), type_table["count"])
axes[0].set_title("Jumlah Transaksi per Transaction Type")
axes[0].set_ylabel("Jumlah transaksi")
for bar, v, p in zip(bars, type_table["count"], type_table["pct"]):
    axes[0].text(bar.get_x() + bar.get_width()/2, v + type_table["count"].max()*0.01,
                 f"{v:,}\n({p:.1f}%)", ha="center", fontsize=10)
sns.boxplot(data=df_raw, x="Transaction Type", y="Transaction Amount", ax=axes[1],
            hue="Transaction Type", legend=False)
axes[1].set_title("Distribusi Amount per Transaction Type")
plt.tight_layout(); plt.show()

# %% [markdown] id="411-filter"
# ### Penyaringan transaksi `Purchase`
# Hanya transaksi bertipe `Purchase` yang dianalisis; jumlah baris sebelum dan sesudah
# filter dicatat untuk memastikan proporsi data yang dipertahankan.

# %% id="6a0046b4"
df_purchase = df_raw[df_raw["Transaction Type"].eq("Purchase")].copy()
print(f"Sebelum filter: {df_raw.shape} | Sesudah filter: {df_purchase.shape} "
      f"({len(df_purchase)/len(df_raw)*100:.2f}% data)")

# %% [markdown] id="411-numeric"
# ### Statistik deskriptif numerik `Purchase` (Tabel 4.3 dan Gambar 4.2)
# Meringkas `Transaction Amount`, `Customer Age`, dan `Customer Income` (count, mean,
# median, std, min, Q1, Q3, max, skew) serta memvisualisasikan histogram dan boxplot.

# %% id="09304803"
num_cols = ["Transaction Amount", "Customer Age", "Customer Income"]
desc = pd.DataFrame({
    "count": df_purchase[num_cols].count(), "mean": df_purchase[num_cols].mean().round(2),
    "median": df_purchase[num_cols].median().round(2), "std": df_purchase[num_cols].std().round(2),
    "min": df_purchase[num_cols].min().round(2), "q1": df_purchase[num_cols].quantile(.25).round(2),
    "q3": df_purchase[num_cols].quantile(.75).round(2), "max": df_purchase[num_cols].max().round(2),
    "skew": df_purchase[num_cols].skew().round(3),
})
display(desc)

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for i, col in enumerate(num_cols):
    sns.histplot(df_purchase[col], kde=True, ax=axes[0, i], color="steelblue")
    axes[0, i].set_title(f"Histogram — {col}")
    sns.boxplot(x=df_purchase[col], ax=axes[1, i], color="lightcoral")
    axes[1, i].set_title(f"Boxplot — {col}")
plt.tight_layout(); plt.show()

# %% [markdown] id="411-categorical"
# ### Distribusi `Merchant Category` dan `Customer Gender` (Tabel 4.4)
# Menghitung frekuensi dan proporsi merchant category serta gender pada data `Purchase`.

# %% id="9f31c921"
# Kategorikal
merchant_counts = df_purchase["Merchant Category"].value_counts()
display(pd.DataFrame({"count": merchant_counts, "pct": (merchant_counts/len(df_purchase)*100).round(2)}))
display(df_purchase["Customer Gender"].value_counts().to_frame("count")
        .assign(pct=lambda d: (d["count"]/len(df_purchase)*100).round(2)))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].pie(merchant_counts.values, labels=merchant_counts.index, autopct="%1.1f%%", startangle=90)
axes[0].set_title("Proporsi Merchant Category — Purchase")
sns.barplot(x=merchant_counts.values, y=merchant_counts.index, ax=axes[1],
            hue=merchant_counts.index, legend=False)
axes[1].set_title("Jumlah Transaksi per Merchant Category — Purchase")
plt.tight_layout(); plt.show()

# %% [markdown] id="411-monthly"
# ### Jumlah transaksi `Purchase` per bulan (Gambar 4.3)
# Agregasi jumlah transaksi berdasarkan periode bulanan untuk melihat pola musiman.

# %% id="411-monthly-code"
monthly_purchase = df_purchase["Transaction Date"].dt.to_period("M").value_counts().sort_index()
fig, ax = plt.subplots(figsize=(10, 4))
monthly_purchase.plot(kind="bar", ax=ax, color="steelblue")
ax.set_title("Jumlah Transaksi Purchase per Bulan")
ax.set_xlabel("Periode"); ax.set_ylabel("Jumlah transaksi")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.show()

# %% [markdown] id="interpretasi-411"
# ### Interpretasi hasil 4.1.1
#
# - Data mentah berukuran `(100000, 10)` dengan `0` missing value, `0` duplikat `Transaction ID`, dan `0` tanggal tidak valid; rentang tanggal `2024-01-01` sampai `2024-07-30`. Ini berarti tahap pembersihan awal tidak perlu membuang baris karena masalah kualitas dasar tersebut.
# - Komposisi `Transaction Type` hampir merata: `Chargeback` 33383 (33.38%), `Refund` 33336 (33.34%), dan `Purchase` 33281 (33.28%). Karena analisis dibatasi pada transaksi `Purchase`, filter menyisakan 33281 baris atau 33.28% data mentah.
# - Pada data `Purchase`, `Transaction Amount` memiliki mean 2496.19, median 2495.76, std 1438.95, dan skewness 0.004; `Customer Age` mean 49.02, median 49.00, std 18.18, skewness -0.004; `Customer Income` mean 109921.39, median 109902.00, std 52082.43, skewness 0.001. Ketiganya simetris, sehingga belum ada alasan kuat untuk transformasi distribusi pada tahap EDA ini.
# - `Merchant Category` tersebar merata pada enam kategori, demikian pula `Customer Gender` (Other 11153 atau 33.51%, Male 11091 atau 33.33%, Female 11037 atau 33.16%). Tren jumlah transaksi bulanan divisualisasikan pada Gambar 4.3; nilai numerik per bulan tidak dicetak pada output ini (`[BELUM TERSEDIA]`).

# %% [markdown] id="412-title"
# ## **4.1.2 Agregasi Tingkat Nasabah dan Ekstraksi Fitur RFM serta LRFM**
#
# Transaksi `Purchase` diagregasi menjadi profil unik per nasabah, lalu diekstraksi fitur
# `RFM` dan `LRFM`. Skewness awal diperiksa sebagai dasar penentuan transformasi di 4.1.3.

# %% [markdown] id="412-txncust"
# ### Distribusi jumlah transaksi `Purchase` per nasabah (Gambar 4.4)
# Menghitung jumlah transaksi tiap `Customer ID` beserta statistik ringkasnya.

# %% id="412-txncust-code"
txn_per_customer = df_purchase.groupby("Customer ID").size()
print("Total transaksi purchase :", len(df_purchase))
print("Customer unik            :", txn_per_customer.size)
print("Rata-rata / median / min / max transaksi per customer:",
      round(txn_per_customer.mean(), 2), "/", txn_per_customer.median(), "/",
      txn_per_customer.min(), "/", txn_per_customer.max())

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(txn_per_customer, bins=12, kde=True, ax=axes[0], color="teal")
axes[0].axvline(txn_per_customer.mean(), color="red", linestyle="--", label=f"Mean = {txn_per_customer.mean():.1f}")
axes[0].set_title("Distribusi Jumlah Transaksi Purchase per Customer"); axes[0].legend()
sns.boxplot(x=txn_per_customer, ax=axes[1], color="teal")
axes[1].set_title("Boxplot Transaksi per Customer")
plt.tight_layout(); plt.show()

# %% [markdown] id="412-clean"
# ### Deduplikasi dan validasi record
# Menghapus duplikasi berdasarkan `Transaction ID` dan membuang record yang tidak memenuhi
# field wajib, numerik, serta nilai positif pada `Transaction Amount`.

# %% id="04fbcd98"
records = df_purchase.to_dict("records")
records_deduped, n_dupes = remove_duplicates(records, key_fields=["Transaction ID"])
records_valid, drop_report = removed_invalid_records(
    records=records_deduped,
    required_fields=["Customer ID", "Transaction Date", "Transaction Amount"],
    numeric_fields=["Transaction Amount"],
    positive_fields=["Transaction Amount"],
)
print(f"Dropped {n_dupes} duplicates. Invalid report: {drop_report}")

# %% [markdown] id="412-extract"
# ### Ekstraksi fitur `RFM` dan `LRFM` serta skewness awal (Tabel 4.5, Gambar 4.5–4.6)
# `RFM` = Recency, Frequency, Monetary. `LRFM` menambahkan `Length` (selisih hari transaksi
# pertama dan terakhir). Statistik dan distribusi mentah ditampilkan untuk kedua matriks.

# %% id="71f58012"
FIELDS = dict(customer_id_field="Customer ID", date_field="Transaction Date", amount_field="Transaction Amount")
rfm_matrix,  ids_rfm  = extract_rfm(records=records_valid, **FIELDS)
lrfm_matrix, ids_lrfm = extract_lrfm(records=records_valid, **FIELDS)
print(f"RFM : {rfm_matrix.shape[0]} customer | LRFM: {lrfm_matrix.shape[0]} customer")

RFM_COLS  = ["Recency", "Frequency", "Monetary"]
LRFM_COLS = ["Length", "Recency", "Frequency", "Monetary"]
rfm_raw_df  = pd.DataFrame(rfm_matrix,  columns=RFM_COLS)
lrfm_raw_df = pd.DataFrame(lrfm_matrix, columns=LRFM_COLS)

def raw_desc(frame):
    return pd.DataFrame({"count": frame.count(), "mean": frame.mean().round(2), "median": frame.median().round(2),
                         "std": frame.std().round(2), "min": frame.min().round(2), "Q1": frame.quantile(.25).round(2),
                         "Q3": frame.quantile(.75).round(2), "max": frame.max().round(2), "skew": frame.skew().round(3)})
print("RFM (raw):");  display(raw_desc(rfm_raw_df))
print("LRFM (raw):"); display(raw_desc(lrfm_raw_df))

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for i, col in enumerate(RFM_COLS):
    sns.histplot(rfm_raw_df[col], kde=True, ax=axes[0, i], color="steelblue"); axes[0, i].set_title(f"Histogram — RFM {col}")
    sns.boxplot(x=rfm_raw_df[col], ax=axes[1, i], color="lightcoral");        axes[1, i].set_title(f"Boxplot — RFM {col}")
plt.suptitle("Distribusi Fitur RFM (raw)", fontsize=14, fontweight="bold"); plt.tight_layout(); plt.show()

fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for i, col in enumerate(LRFM_COLS):
    sns.histplot(lrfm_raw_df[col], kde=True, ax=axes[0, i], color="seagreen"); axes[0, i].set_title(f"Histogram — LRFM {col}")
    sns.boxplot(x=lrfm_raw_df[col], ax=axes[1, i], color="lightcoral");       axes[1, i].set_title(f"Boxplot — LRFM {col}")
plt.suptitle("Distribusi Fitur LRFM (raw)", fontsize=14, fontweight="bold"); plt.tight_layout(); plt.show()

# %% [markdown] id="interpretasi-412"
# ### Interpretasi hasil 4.1.2
#
# - Sebanyak 33281 transaksi `Purchase` berasal dari 8778 nasabah unik, dengan rata-rata 3.79 transaksi per nasabah, median 4.0, minimum 1, dan maksimum 12. Karena satu nasabah dapat memiliki beberapa transaksi, agregasi ke level `Customer ID` diperlukan sebelum membentuk RFM/LRFM.
# - Deduplikasi tidak menghapus baris (`0`) dan validasi record tidak menemukan pelanggaran (`total_rows=33281`, `kept_rows=33281`, `dropped_rows=0`). Dengan demikian matriks RFM dan LRFM sama-sama memuat 8778 nasabah.
# - Skewness awal menunjukkan `Recency` paling miring ke kanan (`1.195`), diikuti `Monetary` (`0.692`) dan `Frequency` (`0.622`), sedangkan `Length` sedikit miring ke kiri (`-0.380`). Nilai `Recency` yang tinggi menandakan ada nasabah dengan jeda transaksi yang sangat lama; fitur ini menjadi kandidat utama transformasi logaritmik bersyarat.
# - Jumlah nasabah dengan tepat satu transaksi atau `Length = 0` tidak dicetak pada output aktual (`[BELUM TERSEDIA]`), sehingga interpretasi porsi nasabah baru tidak dapat diturunkan hanya dari sel ini.

# %% [markdown] id="413-title"
# ## **4.1.3 Penanganan Outlier dan Standardisasi**
#
# Tiga langkah berurutan: (1) transformasi logaritmik bersyarat `ln(1+x)` untuk fitur dengan
# `|skewness| > 1,0`, (2) capping outlier berbasis IQR dengan `k = 1.5`, dan (3) standardisasi
# Z-score. Parameter hasil standardisasi disimpan untuk inversi di subbab 4.2.3.

# %% [markdown] id="413-log"
# ### Langkah 1 — Transformasi logaritmik bersyarat
# Hanya fitur dengan skewness absolut di atas `1,0` yang ditransformasi dengan `ln(1+x)`.

# %% id="413-log-code"
# RFM: log transform bersyarat (skew > 1)
rfm_log, applied_rfm = conditional_log_transform_matrix(rfm_matrix, columns=list(range(3)), skew_threshold=1.0)
print("Log applied (RFM):", applied_rfm)

# LRFM: pipeline yang sama
lrfm_log, applied_lrfm = conditional_log_transform_matrix(lrfm_matrix, columns=list(range(4)), skew_threshold=1.0)
print("Log applied (LRFM):", applied_lrfm)

# %% [markdown] id="413-cap"
# ### Langkah 2 — Capping outlier IQR `k = 1.5`
# Nilai di luar batas `[Q1 − 1,5·IQR, Q3 + 1,5·IQR]` dipotong ke batas tersebut.

# %% id="413-cap-code"
# Capping IQR 1.5x
rfm_capped, rfm_lower, rfm_upper = cap_outlier_iqr_matrix(rfm_log, k=1.5)
print("Capping lower (RFM):", np.round(rfm_lower, 2), "| upper:", np.round(rfm_upper, 2))

lrfm_capped, lrfm_lower, lrfm_upper = cap_outlier_iqr_matrix(lrfm_log, k=1.5)
print("Capping lower (LRFM):", np.round(lrfm_lower, 2), "| upper:", np.round(lrfm_upper, 2))

# %% [markdown] id="413-zscore"
# ### Langkah 3 — Standardisasi Z-score
# Setiap fitur diskalakan dengan mean dan standard deviation dari data yang telah di-log dan
# di-cap. Parameter `mean`/`std` disimpan untuk inversi centroid.

# %% id="413-zscore-code"
# Standardisasi Z-score
rfm_norm, rfm_mean, rfm_std = z_score_normalize(rfm_capped)
print("Mean (RFM):", np.round(rfm_mean, 2), "| Std:", np.round(rfm_std, 2))

lrfm_norm, lrfm_mean, lrfm_std = z_score_normalize(lrfm_capped)
print("Mean (LRFM):", np.round(lrfm_mean, 2), "| Std:", np.round(lrfm_std, 2))

# %% [markdown] id="413-validate"
# ### Validasi transformasi (Tabel 4.6–4.8 dan Gambar 4.7)
# Memeriksa skewness sebelum/sesudah log, jumlah sel yang terkena capping, hasil Z-score,
# serta menampilkan distribusi fitur yang ditransformasi.

# %% id="a1be79f4"
# Validasi: skewness sebelum/sesudah log, jumlah sel ter-cap, dan z-score
rfm_log_df  = pd.DataFrame(rfm_log,  columns=RFM_COLS)
lrfm_log_df = pd.DataFrame(lrfm_log, columns=LRFM_COLS)
print("Skewness RFM  (before -> after log):"); display(pd.DataFrame({"before": rfm_raw_df.skew().round(3),  "after": rfm_log_df.skew().round(3)}))
print("Skewness LRFM (before -> after log):"); display(pd.DataFrame({"before": lrfm_raw_df.skew().round(3), "after": lrfm_log_df.skew().round(3)}))

for name, a, b in [("RFM", rfm_log, rfm_capped), ("LRFM", lrfm_log, lrfm_capped)]:
    n = int(np.sum(~np.isclose(np.asarray(a), np.asarray(b))))
    print(f"Sel ter-cap {name:<4}: {n:,} dari {np.asarray(a).size:,} ({100*n/np.asarray(a).size:.3f}%)")
print("Post z-score RFM  mean/std:", np.round(rfm_norm.mean(axis=0), 4), np.round(rfm_norm.std(axis=0), 4))
print("Post z-score LRFM mean/std:", np.round(lrfm_norm.mean(axis=0), 4), np.round(lrfm_norm.std(axis=0), 4))

logged = [(RFM_COLS[j], rfm_raw_df, rfm_log_df) for j, w in applied_rfm.items() if w]
if logged:
    fig, axes = plt.subplots(2, len(logged), figsize=(6*len(logged), 7), squeeze=False)
    for i, (col, b, a) in enumerate(logged):
        sns.histplot(b[col], kde=True, ax=axes[0, i], color="steelblue"); axes[0, i].set_title(f"RFM {col} — BEFORE log")
        sns.histplot(a[col], kde=True, ax=axes[1, i], color="darkorange"); axes[1, i].set_title(f"RFM {col} — AFTER log")
    plt.tight_layout(); plt.show()

# %% [markdown] id="interpretasi-413"
# ### Interpretasi hasil 4.1.3
#
# - Transformasi logaritmik bersyarat hanya diterapkan pada `Recency` (skewness `1.195 > 1`), yang menurunkan skewness menjadi `-0.834`. `Length` (`-0.380`), `Frequency` (`0.622`), dan `Monetary` (`0.692`) tidak berubah karena tidak memenuhi ambang skewness.
# - Capping IQR `k = 1.5` menandai `307` sel untuk RFM dari `26334` sel (`1.166%`) dan `307` sel untuk LRFM dari `35112` sel (`0.874%`). Proporsi sel ter-cap kecil; rincian jumlah sel ter-cap per fitur tidak dicetak (`[BELUM TERSEDIA]`).
# - Setelah Z-score, mean tiap fitur RFM dan LRFM menjadi `0` (dengan pembulatan tampilan) dan std menjadi `1`. Standardisasi ini menyamakan skala antarfitur sehingga jarak Euclidean pada K-Means++ tidak didominasi fitur dengan satuan besar seperti `Monetary`.
# - Batas capping dan parameter Z-score yang dipakai adalah hasil estimasi dari data, bukan nilai hard-coded; `RANDOM_STATE = 42` hanya mengatur reproduksibilitas K-Means++ dan benchmark.

# %% [markdown] id="42-title"
# # **4.2 Hasil Segmentasi dan Pemilihan Model Fitur**

# %% [markdown] id="421-title"
# ## **4.2.1 Penentuan Banyak Cluster Optimal**
#
# K-Means++ dijalankan pada rentang `k = 3` hingga `k = 10` untuk matriks Z-score `RFM` dan
# `LRFM`, lalu dihitung *overall silhouette score* tiap `k`. Nilai tertinggi menentukan
# banyak cluster optimal menurut silhouette.

# %% [markdown] id="421-run"
# ### Menjalankan K-Means++ dan menghitung silhouette `k = 3..10`
# `run_elbow_search()` menjalankan K-Means++ untuk setiap `k` dengan `RANDOM_STATE = 42`;
# `silhouette_score()` menghitung overall silhouette; `detect_elbow_point()` mencatat `k`
# menurut elbow sebagai pembanding.

# %% id="b57be954"
K_MIN, K_MAX = 3, 10

def evaluate_k(norm_matrix, name):
    results = run_elbow_search(norm_matrix, k_min=K_MIN, k_max=K_MAX, random_state=RANDOM_STATE)
    k_vals = np.array([r["k"] for r in results])
    wcss   = np.array([r["wcss"] for r in results])
    sil    = np.array([silhouette_score(norm_matrix, r["labels"]) for r in results])
    elbow_k = int(detect_elbow_point(k_vals, wcss))
    sil_k   = int(k_vals[np.argmax(sil)])
    print(f"{name:<5} -> k optimal (Elbow) = {elbow_k} | k optimal (Silhouette) = {sil_k}")
    return results, k_vals, wcss, sil, elbow_k, sil_k

print("Menjalankan K-Means++ untuk RFM dan LRFM (k=3..10) ...")
rfm_results,  rfm_k_vals,  rfm_wcss,  rfm_sil,  rfm_elbow_k,  rfm_sil_k  = evaluate_k(rfm_norm,  "RFM")
lrfm_results, lrfm_k_vals, lrfm_wcss, lrfm_sil, lrfm_elbow_k, lrfm_sil_k = evaluate_k(lrfm_norm, "LRFM")

# %% [markdown] id="421-table"
# ### Tabel 4.9 dan Gambar 4.8 — silhouette `k = 3..10`
# Tabel merangkum nilai silhouette RFM dan LRFM; grafik menampilkan tren nilai tersebut
# terhadap `k` dengan garis bantu di `k = 3`.

# %% id="bb4f0079"
display(pd.DataFrame({
    "k": rfm_k_vals,
    "RFM_Silhouette": rfm_sil.round(4),
    "LRFM_Silhouette": lrfm_sil.round(4),
}))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

configs = [
    (axes[0], rfm_k_vals, rfm_sil, "RFM", "tab:blue", "o"),
    (axes[1], lrfm_k_vals, lrfm_sil, "LRFM", "tab:green", "s"),
]

for ax, kv, s, title, color, marker in configs:
    ax.plot(kv, s, marker=marker, linewidth=2, color=color)
    ax.axvline(x=3, color="gray", linestyle=":", alpha=0.8)
    ax.annotate(f"k=3 ({s[0]:.4f})", (kv[0], s[0]), textcoords="offset points", xytext=(8, -4), fontsize=9, fontweight="bold", color=color)
    ax.set_xlabel("Jumlah Cluster (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title(f"Evaluasi Silhouette Score Model {title}")
    ax.set_xticks(kv)
    ax.set_ylim(0.23, 0.38)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown] id="interpretasi-421"
# ### Interpretasi hasil 4.2.1
#
# - Metode elbow menyarankan `k = 6` untuk RFM dan `k = 5` untuk LRFM, sedangkan silhouette score mencapai nilai tertinggi pada `k = 3` untuk kedua model: RFM `0.3587` dan LRFM `0.3005`. Karena tujuan utamanya kualitas pemisahan cluster, silhouette dipakai sebagai kriteria penentu, sehingga `k = 3` yang dilanjutkan ke profil dan MCDM.
# - Untuk perbandingan `k = 3` vs `k = 6`: silhouette RFM turun dari `0.3587` ke `0.2932`, dan LRFM turun dari `0.3005` ke `0.2833`. Profil centroid/karakteristik cluster `k = 6` tidak dihitung pada notebook ini (`[BELUM TERSEDIA]`).
# - Nilai silhouette LRFM di semua `k` yang diuji (3–10) lebih rendah daripada RFM pada `k` yang sama; ini menjadi sinyal awal bahwa penambahan `Length` tidak meningkatkan kualitas segmentasi pada dataset ini.

# %% [markdown] id="422-title"
# ## **4.2.2 Komparasi Kualitas Segmentasi**
#
# Kualitas segmentasi dibandingkan lewat silhouette per cluster (`silhouette_samples`) pada
# `k = 3` dan waktu eksekusi (5x pengulangan) untuk `k = 3` maupun `k = 3..10`. Model dengan
# silhouette lebih tinggi ditetapkan sebagai model fitur final.

# %% [markdown] id="422-cluster"
# ### Tabel 4.10–4.11 — silhouette per cluster (`k = 3`)
# Setiap sampel dihitung silhouette-nya lalu diagregasi per cluster (mean, min, max, count)
# untuk model RFM dan LRFM. Selisih overall silhouette menentukan model pemenang.

# %% id="90a7a35c"
# Silhouette per-sample memakai implementasi backend (from scratch)
def per_cluster_silhouette(norm_matrix, results, k, name):
    labels = next(r for r in results if r["k"] == k)["labels"]
    sv = silhouette_samples(norm_matrix, labels)
    tab = (pd.DataFrame({"cluster": labels, "silhouette": sv}).groupby("cluster")["silhouette"]
           .agg(["mean", "min", "max", "count"]).round(4))
    tab.index = [f"Cluster {c}" for c in tab.index]
    print(f"\n{name} per-cluster silhouette (k={k}):"); display(tab)
    print(f"  Overall silhouette: {sv.mean():.4f}")
    return tab, float(sv.mean())

rfm_sil_tab_k3,  rfm_sil_k3  = per_cluster_silhouette(rfm_norm,  rfm_results,  3, "RFM")
lrfm_sil_tab_k3, lrfm_sil_k3 = per_cluster_silhouette(lrfm_norm, lrfm_results, 3, "LRFM")
winner = "RFM" if rfm_sil_k3 > lrfm_sil_k3 else "LRFM"
print(f"\nKEPUTUSAN: {winner} dipilih (RFM={rfm_sil_k3:.4f} vs LRFM={lrfm_sil_k3:.4f}, selisih {abs(rfm_sil_k3-lrfm_sil_k3):.4f})")
assert winner == "RFM", "Bagian selanjutnya dibangun untuk RFM; periksa kembali jika LRFM menang."

# %% [markdown] id="422-chart"
# ### Gambar 4.9 — perbandingan silhouette per cluster RFM vs LRFM
# Diagram batang menampilkan rata-rata silhouette tiap cluster pada `k = 3` untuk kedua model.

# %% id="422-chart-code"
clusters = rfm_sil_tab_k3.index
x = np.arange(len(clusters)); width = 0.38
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x - width/2, rfm_sil_tab_k3["mean"].values, width, label="RFM", color="tab:blue")
ax.bar(x + width/2, lrfm_sil_tab_k3["mean"].values, width, label="LRFM", color="tab:green")
ax.set_xticks(x); ax.set_xticklabels(clusters)
ax.set_xlabel("Cluster"); ax.set_ylabel("Rata-rata Silhouette")
ax.set_title("Perbandingan Silhouette per Cluster RFM vs LRFM (k=3)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.show()

# %% [markdown] id="422-bench"
# ### Waktu eksekusi 5x pengulangan (`k = 3` dan `k = 3..10`)
# Benchmark membandingkan rata-rata waktu `run_elbow_search()` untuk seluruh rentang `k`
# dan khusus `k = 3`, sekaligus mencatat jumlah iterasi `k = 3`.

# %% id="4ndyBMJAzqnx"
def benchmark_kmeans(norm_matrix, name, repeats=5):
    times_all, times_k3 = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res_all = run_elbow_search(norm_matrix, k_min=K_MIN, k_max=K_MAX, random_state=RANDOM_STATE)
        times_all.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        res_k3 = run_elbow_search(norm_matrix, k_min=3, k_max=3, random_state=RANDOM_STATE)
        times_k3.append(time.perf_counter() - t1)

    n_iter_k3 = res_k3[0]["n_iter"]
    print(f"{name:<5} | k=3..10 avg: {np.mean(times_all)*1000:.2f} ms (std: {np.std(times_all)*1000:.2f} ms) "
          f"| k=3 avg: {np.mean(times_k3)*1000:.2f} ms | n_iter (k=3): {n_iter_k3}")

benchmark_kmeans(rfm_norm, "RFM")
benchmark_kmeans(lrfm_norm, "LRFM")

# %% [markdown] id="interpretasi-422"
# ### Interpretasi hasil 4.2.2
#
# - Pada `k = 3`, RFM unggul dengan silhouette keseluruhan `0.3587` dibanding LRFM `0.3005` (selisih `0.0583`). Karena itu RFM dipilih sebagai representasi fitur untuk tahap FAHP–VIKOR. Persentase keunggulan relatif tidak dicetak pada output aktual (`[BELUM TERSEDIA]`).
# - Sebaran silhouette per cluster RFM: Cluster 0 mean `0.2815` (min `-0.0357`, count `2037`), Cluster 1 mean `0.4385` (min `0.0191`, count `4083`), Cluster 2 mean `0.2954` (min `-0.0697`, count `2658`). Nilai minimum negatif pada sebagian anggota menunjukkan ada titik yang lebih dekat ke cluster lain, tetapi rata-rata keseluruhan tetap positif.
# - Untuk LRFM: Cluster 0 mean `0.2351` (min `-0.0784`, count `3934`), Cluster 1 mean `0.2729` (min `-0.0296`, count `2171`), Cluster 2 mean `0.4191` (min `0.0218`, count `2673`). Cluster 1 RFM (`0.4385`) adalah cluster dengan kualitas pemisahan terbaik secara rata-rata.
# - Benchmark: RFM `k = 3..10` rata-rata `10397.72 ms` (std `2333.12 ms`), sedangkan pada `k = 3` rata-rata `706.34 ms` dengan `n_iter` `40`. LRFM `k = 3..10` rata-rata `10584.74 ms` (std `3270.66 ms`), pada `k = 3` rata-rata `463.42 ms` dengan `n_iter` `36`. LRFM lebih cepat pada `k = 3`, tetapi selisih waktu ini tidak mengubah keputusan karena RFM tetap lebih unggul secara kualitas segmentasi.

# %% [markdown] id="423-title"
# ## **4.2.3 Karakteristik Profil Nasabah**
#
# Centroid RFM hasil `k = 3` dikembalikan ke skala asli (inversi Z-score lalu inversi
# `ln(1+x)`), diberi label segmen berdasarkan median populasi (`R = 39`, `F = 4`,
# `M = 8.752,17`), lalu divisualisasikan sebaran cluster serta boxplot fitur RFM.

# %% [markdown] id="423-centroid"
# ### Tabel 4.12, Gambar 4.10–4.11 — centroid asli, label segmen, dan sebaran cluster (`k = 3`)
# `analyze_k()` menginversi centroid, menghitung ukuran/persentase cluster, dan memberi label
# segmen; scatter 3D serta boxplot menampilkan sebaran RFM pada skala asli.

# %% id="65254fd8"
POP_MEDIAN = np.median(rfm_matrix, axis=0)      # [Recency, Frequency, Monetary]

def label_segment(real_centroid):
    r, f, m = real_centroid
    r_mid = abs(r / POP_MEDIAN[0] - 1) < 0.10
    r_good, f_good, m_good = r < POP_MEDIAN[0], f >= POP_MEDIAN[1], m >= POP_MEDIAN[2]
    if r_mid and f_good and m_good:                  return "Loyal (recency sedang)"
    if r_good and f_good and m_good:                 return "Champions"
    if r_good and f_good:                            return "Loyal"
    if r_good and m_good:                            return "Potential Loyalist"
    if r_good:                                       return "New / Promising"
    if f_good and m_good:                            return "Cannot Lose Them"
    if f_good:                                       return "At-Risk Loyal"
    if not m_good:                                   return "Lost / At-Risk"
    return "Needs Attention"

def analyze_k(results, matrix_raw, matrix_capped, mean, std, applied_log, k, cols, label, axes_3d=(0, 1, 2)):
    model  = next(r for r in results if r["k"] == k)
    labels = model["labels"]
    real = z_score_inverse_transform(model["centroids"], mean, std).copy()
    for j, was_logged in applied_log.items():
        if was_logged:
            real[:, j] = np.expm1(real[:, j])
    cent = pd.DataFrame(real, columns=cols); cent.index.name = "Cluster ID"
    cent["Segmen"] = [label_segment(real[c]) for c in range(k)]
    cent["Size"] = [int(np.sum(labels == c)) for c in range(k)]
    cent["Pct"] = (cent["Size"] / cent["Size"].sum() * 100).round(2)
    print(f"\n{'='*80}\n{label} — k = {k}: centroid (nilai asli)\n{'='*80}")
    display(cent.round(2))

    fig3 = plt.figure(figsize=(8, 6)); ax3 = fig3.add_subplot(111, projection="3d")
    xa, ya, za = axes_3d
    for cid in range(k):
        mask = labels == cid
        ax3.scatter(matrix_capped[mask, xa], matrix_capped[mask, ya], matrix_capped[mask, za],
                    s=8, alpha=0.6, label=f"Cluster {cid}")
    ax3.set_xlabel(cols[xa]); ax3.set_ylabel(cols[ya]); ax3.set_zlabel(cols[za])
    ax3.set_title(f"3D Scatter {label} (k={k})"); ax3.legend()
    plt.tight_layout(); plt.show()

    real_df = pd.DataFrame(matrix_raw, columns=cols)
    real_df["Cluster"] = "Cluster " + pd.Series(labels).astype(str)
    fig, axs = plt.subplots(1, len(cols), figsize=(6*len(cols), 4))
    for i, f in enumerate(cols):
        sns.boxplot(x="Cluster", y=f, data=real_df, ax=axs[i], hue="Cluster", palette="Set2", legend=False)
        axs[i].set_title(f"{label} — {f} (k={k})"); axs[i].set_xlabel(""); axs[i].tick_params(axis="x", rotation=15)
    plt.tight_layout(); plt.show()
    return real, labels

RFM_ARGS = dict(results=rfm_results, matrix_raw=rfm_matrix, matrix_capped=rfm_capped,
                mean=rfm_mean, std=rfm_std, applied_log=applied_rfm, cols=RFM_COLS, label="RFM")
real_k3, labels_k3 = analyze_k(k=3, **RFM_ARGS)
print("Median populasi R/F/M:", np.round(POP_MEDIAN, 2))

# %% [markdown] id="interpretasi-423"
# ### Interpretasi hasil 4.2.3
#
# - Dengan median populasi `R = 39.0`, `F = 4.0`, dan `M = 8752.17`, label segmen dibentuk dari posisi centroid terhadap median tersebut.
# - Cluster 0 (`New / Promising`) berisi 2037 nasabah (23.21%) dengan centroid `Recency = 8.11`, `Frequency = 3.63`, `Monetary = 8571.22`. Recency jauh lebih kecil dari median (baru bertransaksi), sehingga segmen ini prospektif untuk akuisisi dan pengembangan awal.
# - Cluster 1 (`Lost / At-Risk`) adalah segmen terbesar: 4083 nasabah (46.51%) dengan `Recency = 70.29`, `Frequency = 2.51`, `Monetary = 5865.32`. Recency tinggi dan Frequency/Monetary rendah menandakan nasabah yang sudah lama tidak bertransaksi dan perlu pendekatan reaktivasi/retensi.
# - Cluster 2 (`Champions`) berisi 2658 nasabah (30.28%) dengan `Recency = 25.53`, `Frequency = 5.86`, `Monetary = 15569.69`. Frekuensi dan Monetary tertinggi di antara ketiga cluster; segmen ini paling bernilai secara transaksi.
# - Profil centroid RFM untuk `k = 6` tidak dicetak (`[BELUM TERSEDIA]`), sehingga perbandingan profil hanya tersedia untuk `k = 3`.

# %% [markdown] id="43-title"
# # **4.3 Implementasi Hybrid MCDM (FAHP dan VIKOR Termodifikasi)**

# %% [markdown] id="431-title"
# ## **4.3.1 Pembobotan Kriteria dengan Fuzzy AHP**
#
# Urutan: (1) uji konsistensi matriks crisp (CR <= 0,1), (2) konversi TFN, optimasi Modified
# Fuzzy LLSM via SLSQP, defuzzifikasi CoA, dan normalisasi, lalu (3) perkalian bobot lokal
# subkriteria ke bobot global 8 kriteria leaf.

# %% [markdown] id="431-consistency"
# ### Uji konsistensi matriks perbandingan (Tabel 4.13)
# Matriks utama, sub-Risiko, dan sub-Hubungan diperiksa dengan `check_consistency_from_crisp()`;
# matriks yang tidak konsisten (`CR > 0,1`) menghentikan proses.

# %% id="ba9c2cca"
# Cek konsistensi matriks perbandingan
for name, mat, labels_ in [("Utama", FAHP_MAIN_CRITERIA_MATRIX, FAHP_MAIN_CRITERIA_LABELS),
                           ("Sub-Risiko", FAHP_RISIKO_SUBCRITERIA_MATRIX, FAHP_RISIKO_SUBCRITERIA_LABELS),
                           ("Sub-Hubungan", FAHP_HUBUNGAN_SUBCRITERIA_MATRIX, FAHP_HUBUNGAN_SUBCRITERIA_LABELS)]:
    cr = check_consistency_from_crisp(mat, len(labels_))
    print(f"{name:<13}: {cr.message}")
    if not cr.is_consistent:
        raise ValueError(f"Matriks {name} tidak konsisten!")

# %% [markdown] id="431-slsqp"
# ### Konversi TFN, Modified Fuzzy LLSM (SLSQP), defuzzifikasi CoA, dan bobot global
# `build_tfn_matrix_from_crisp()` membentuk TFN, `solve_slsqp()` mengoptimasi bobot,
# `defuzzify_and_rank()` melakukan defuzzifikasi dan normalisasi. Bobot lokal lalu dikalikan
# hierarkis via `compute_global_weights()` menjadi vektor 8 kriteria `vikor_weights`.

# %% id="1fc7a65f"
def fahp_weights(matrix, labels_):
    l, m, u = build_tfn_matrix_from_crisp(matrix, len(labels_))
    res = solve_slsqp(l, m, u, len(labels_), verbose=False)
    return defuzzify_and_rank(res.wL, res.wM, res.wU, labels=labels_)

ranked_main = fahp_weights(FAHP_MAIN_CRITERIA_MATRIX,      FAHP_MAIN_CRITERIA_LABELS)
ranked_risk = fahp_weights(FAHP_RISIKO_SUBCRITERIA_MATRIX, FAHP_RISIKO_SUBCRITERIA_LABELS)
ranked_hub  = fahp_weights(FAHP_HUBUNGAN_SUBCRITERIA_MATRIX, FAHP_HUBUNGAN_SUBCRITERIA_LABELS)

main_weights = {it["label"]: it["normalized"] for it in ranked_main}
risk_weights = {f"Risiko_{it['label']}": it["normalized"] for it in ranked_risk}
hub_weights  = {f"Hubungan_{it['label'].replace(' ', '')}": it["normalized"] for it in ranked_hub}

global_weights_dict = compute_global_weights(main_weights, {"Risiko": risk_weights, "Hubungan": hub_weights})
for leaf in ["Keuntungan", "Biaya", "Kemudahan"]:          # kriteria tanpa sub-kriteria
    global_weights_dict[leaf] = main_weights[leaf]
vikor_weights = global_weights_to_vector(global_weights_dict, VIKOR_CRITERIA_LABELS)
assert abs(vikor_weights.sum() - 1.0) < 1e-6, "bobot global tidak berjumlah 1"

# %% [markdown] id="431-report"
# ### Tabel 4.14–4.16 dan Gambar 4.12 — bobot kriteria utama, subkriteria, dan global
# Menampilkan bobot 5 kriteria utama, bobot lokal sub-Risiko dan sub-Hubungan, bobot global
# 8 kriteria leaf (input VIKOR), serta diagram batang bobot utama vs global.

# %% id="fc6c7f9d"
print("Bobot 5 kriteria utama:")
for lbl, w in sorted(main_weights.items(), key=lambda x: -x[1]): print(f"  {lbl:<25}: {w:.4f}")
print("\nBobot lokal sub-Risiko:")
for it in ranked_risk: print(f"  {it['label']:<25}: {it['normalized']:.4f}")
print("\nBobot lokal sub-Hubungan:")
for it in ranked_hub:  print(f"  {it['label']:<25}: {it['normalized']:.4f}")
print("\nBobot global 8 kriteria (input VIKOR):")
for lbl, w in zip(VIKOR_CRITERIA_LABELS, vikor_weights): print(f"  {lbl:<28}: {w:.4f}")
print(f"  {'TOTAL':<28}: {vikor_weights.sum():.4f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sm = sorted(main_weights.items(), key=lambda x: -x[1])
b1 = axes[0].barh([x[0] for x in sm][::-1], [x[1] for x in sm][::-1], color="steelblue", edgecolor="black")
axes[0].set_title("(a) Bobot 5 Kriteria Utama", fontweight="bold")
order = np.argsort(vikor_weights)[::-1]
b2 = axes[1].barh([VIKOR_CRITERIA_LABELS[i] for i in order][::-1], vikor_weights[order][::-1], color="darkorange", edgecolor="black")
axes[1].set_title("(b) Bobot Global 8 Kriteria Leaf", fontweight="bold")
for ax, bars in [(axes[0], b1), (axes[1], b2)]:
    for bar in bars:
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2, f"{bar.get_width():.4f}", va="center")
    ax.set_xlabel("Bobot"); ax.set_xlim(0, max(b.get_width() for b in bars) * 1.15)
plt.tight_layout(); plt.show()

# %% [markdown] id="interpretasi-431"
# ### Interpretasi hasil 4.3.1
#
# - Uji konsistensi lolos untuk semua matriks: kriteria utama `CR = 0.0765` dan sub-Risiko `CR = 0.0332`, keduanya di bawah ambang `0.1`; sub-Hubungan konsisten secara trivial (`n = 2`, `RI = 0`, `CR = 0`). Hasil bobot FAHP dapat dipakai untuk perhitungan VIKOR.
# - Bobot kriteria utama: `Risiko 0.3620`, `Hubungan 0.2818`, `Keuntungan 0.1719`, `Biaya 0.1040`, `Kemudahan 0.0804`. Prioritas tertinggi ada pada risiko dan hubungan, sejalan dengan fokus strategi pemasaran bank yang mempertimbangkan risiko operasional/reputasi dan retensi nasabah.
# - Bobot lokal sub-Risiko: `Operasional 0.4778`, `Reputasi 0.3173`, `Finansial 0.2049`; sub-Hubungan: `Retensi Nasabah 0.7103`, `Nilai Eksklusif 0.2897`. Dari agregasi global, bobot leaf terbesar adalah `Hubungan_RetensiNasabah 0.2001`, diikuti `Risiko_Operasional 0.1729` dan `Keuntungan 0.1719`; bobot terkecil adalah `Risiko_Finansial 0.0742`. Total bobot global `1.0000`.
# - Implikasi untuk VIKOR: kriteria dengan bobot global besar (`Hubungan_RetensiNasabah`, `Risiko_Operasional`, `Keuntungan`) paling menentukan nilai `S` dan `R`, sedangkan bobot kecil seperti `Risiko_Finansial` dan `Kemudahan` memberi kontribusi lebih terbatas.

# %% [markdown] id="432-title"
# ## **4.3.2 Kalkulasi VIKOR Global**
#
# Matriks keputusan 6 strategi x 8 kriteria (skala 1–6) dinormalisasi, lalu dihitung group
# utility S, individual regret R, dan indeks kompromi global Q dengan v = 0,5.

# %% [markdown] id="432-decision"
# ### Tabel 4.17 — matriks keputusan dan titik referensi
# `get_best_and_worst_per_criterion()` menghitung vektor f* (terbaik) dan f- (terburuk)
# sesuai tipe kriteria; `DQ = 1/(m-1)` dipakai sebagai ambang acceptable advantage.

# %% id="432-decision-code"
# Parameter. v = 0.5 (default proposal). β tidak punya nilai default di proposal:
# β dianalisis sebagai deret (0..1). BETA_DEMO = 0.8 adalah konfigurasi ilustratif Tabel 4.22–4.26.
V_FIXED   = 0.5
BETA_DEMO = 0.8          # konfigurasi ilustratif (v = 0,5; beta = 0,8) untuk Tabel 4.22-4.26
BETA_ROWS = [0.0, 0.5, BETA_DEMO, 1.0]   # β yang ditampilkan berdampingan di tabel

decision = np.array(VIKOR_DECISION_MATRIX, dtype=float)
M  = decision.shape[0]
DQ = 1 / (M - 1)

print(f"Decision matrix ({M} strategi x {decision.shape[1]} kriteria) — skala 1..6")
print(f"{'':<3}{'Strategi':<36}| " + " | ".join(f"{c[:6]:>6}" for c in VIKOR_CRITERIA_LABELS))
for i, row in enumerate(decision):
    print(f"{i:<3}{VIKOR_STRATEGY_LABELS[i]:<36}| " + " | ".join(f"{int(v):>6}" for v in row))
print("Tipe kriteria:", VIKOR_CRITERIA_TYPES)

f_best, f_worst = get_best_and_worst_per_criterion(decision, VIKOR_CRITERIA_TYPES)
print("\nf* (best) :", f_best.astype(int).tolist())
print("f- (worst):", f_worst.astype(int).tolist())

# %% [markdown] id="432-measures"
# ### Tabel 4.18–4.19 — S, R, dan Q global (v = 0,5)
# `normalize_decision_matrix()`, `compute_utility_measure()`, `compute_regret_measure()`, dan
# `compute_compromise_index()` menghasilkan S, R, Q untuk seluruh strategi.

# %% id="432-measures-code"
normalized = normalize_decision_matrix(decision, VIKOR_CRITERIA_TYPES)
S = compute_utility_measure(normalized, vikor_weights)
R = compute_regret_measure(normalized, vikor_weights)
Q_base = compute_compromise_index(S, R, v=V_FIXED)

display(pd.DataFrame({"Strategi": VIKOR_STRATEGY_LABELS, "S": S.round(4), "R": R.round(4),
                      f"Q (v={V_FIXED}, β=0)": Q_base.round(4)}))
print("Strategi dengan S minimum :", VIKOR_STRATEGY_LABELS[int(np.argmin(S))])
print("Strategi dengan R minimum :", VIKOR_STRATEGY_LABELS[int(np.argmin(R))])

# %% [markdown] id="interpretasi-432"
# ### Interpretasi hasil 4.3.2
#
# - Titik referensi yang dipakai adalah `f* = [1, 1, 1, 6, 6, 6, 1, 1]` dan `f- = [6, 6, 6, 1, 1, 1, 6, 6]`, dengan `v = 0.5` dan `β = 0`.
# - Urutan `Q` dari terkecil (terbaik): `Program Retensi Nasabah 0.0303`, `Cross Selling dan Up Selling 0.0415`, `Layanan Premium 0.5271`, `Pemasaran Digital dan Akuisisi 0.8107`, `Kampanye Aktifkan Kembali 0.8123`, `Kemitraan Strategis 0.8962`. Dengan demikian VIKOR global menempatkan Retensi sebagai alternatif terbaik dan Cross Selling sebagai alternatif kedua.
# - Perhatikan trade-off antara kriteria: `Cross Selling dan Up Selling` memiliki `S` minimum (`0.1720` vs `0.2100` untuk Retensi), sedangkan `Program Retensi Nasabah` memiliki `R` minimum (`0.0692` vs `0.0801` untuk Cross Selling). Tidak ada alternatif yang sekaligus terbaik pada `S` dan `R`; indeks kompromi `Q` menggabungkan keduanya dan menghasilkan Retensi di posisi pertama untuk `v = 0.5`.
# - Nilai `Q` pada tahap ini belum memasukkan jarak centroid; integrasi dengan karakteristik cluster dilakukan pada 4.3.3 melalui `Q'`.

# %% [markdown] id="433-title"
# ## **4.3.3 Integrasi Jarak Centroid dengan Indeks Kompromi Termodifikasi**
#
# Langkah: centroid RFM → skala asli (inverse z-score dan inverse log) → min-max **global**
# (batas populasi, sesuai proposal) → jarak Euclidean ternormalisasi ke 6 vektor target
# (Eq. 6.24–6.25) → Q′ = (1−β)·Q + β·D (Eq. 6.23). Evaluasi pada `k = 3` dan `v = 0,5`.

# %% [markdown] id="433-prep"
# ### Penyiapan target, parameter populasi, dan fungsi jarak
# `compute_normalized_euclidean()` menghitung jarak Euclidean ternormalisasi; `POP_MIN` dan
# `POP_MAX` berasal dari data RFM mentah; `TARGETS` adalah 6 vektor target strategi.
# `prepare_k()` menginversi centroid RFM, menormalisasi min-max global, lalu menghitung jarak
# dan label segmen untuk `k = 3`.

# %% id="9663cfef"
def compute_normalized_euclidean(targets, centroid):
    t = np.asarray(targets, dtype=float); c = np.asarray(centroid, dtype=float).flatten()
    return np.sqrt(np.sum((t - c) ** 2, axis=1)) / np.sqrt(t.shape[1])

SHORT_NAME = {"Program Retensi Nasabah": "Retensi", "Pemasaran Digital dan Akuisisi": "Pemasaran",
              "Cross Selling dan Up Selling": "CrossSell", "Kampanye Aktifkan Kembali": "Kampanye",
              "Kemitraan Strategis": "Kemitraan", "Layanan Premium": "Premium"}
SN = [SHORT_NAME[s] for s in VIKOR_STRATEGY_LABELS]

POP_MIN, POP_MAX = rfm_matrix.min(axis=0), rfm_matrix.max(axis=0)
TARGETS = np.array(get_target_vectors_matrix("RFM"))
DIM = ["Recency", "Frequency", "Monetary"]

def prepare_k(k):
    model = next(r for r in rfm_results if r["k"] == k)
    real = z_score_inverse_transform(model["centroids"], rfm_mean, rfm_std).copy()
    for j, was_logged in applied_rfm.items():
        if was_logged:
            real[:, j] = np.expm1(real[:, j])
    norm = (real - POP_MIN) / (POP_MAX - POP_MIN + 1e-9)
    labels_arr = model["labels"]
    sizes = np.array([int(np.sum(labels_arr == i)) for i in range(k)])
    return {"k": k, "real": real, "norm": norm, "labels": labels_arr, "sizes": sizes, "pcts": sizes / sizes.sum() * 100,
            "distances": {i: compute_normalized_euclidean(TARGETS, norm[i]) for i in range(k)},
            "segment": {i: label_segment(real[i]) for i in range(k)}}

DATA = {3: prepare_k(3)}
print("Min populasi R/F/M:", np.round(POP_MIN, 2), "| Max:", np.round(POP_MAX, 2))

# %% [markdown] id="433-norm"
# ### Tabel 4.20–4.21 — centroid ternormalisasi Min-Max global dan jarak D_norm
# Vektor target ditampilkan, lalu centroid ternormalisasi `k = 3` dan jarak ke tiap strategi
# dihitung; strategi terdekat tiap cluster ditandai.

# %% id="ab1b5dd5"
print("Vektor target (Tabel 7.3):")
display(pd.DataFrame(TARGETS, index=VIKOR_STRATEGY_LABELS, columns=DIM))
d = DATA[3]
print("\n=== k=3: centroid ternormalisasi (min-max global) ===")
display(pd.DataFrame(d["norm"], columns=DIM).round(3).assign(Segmen=[d["segment"][c] for c in range(3)], Size_pct=d["pcts"].round(1)))
print("=== k=3: jarak ternormalisasi D_norm (baris = cluster, kolom = strategi) ===")
display(pd.DataFrame(np.array([d["distances"][c] for c in range(3)]), columns=SN).round(4)
        .assign(Terdekat=[SN[int(np.argmin(d["distances"][c]))] for c in range(3)]))

# %% [markdown] id="interpretasi-433-jarak"
# ### Interpretasi jarak centroid (4.3.3)
#
# - Setelah normalisasi Min-Max global, centroid RFM `k = 3` menjadi: Cluster 0 `(0.038, 0.239, 0.248)` (23.2%), Cluster 1 `(0.333, 0.138, 0.170)` (46.5%), Cluster 2 `(0.121, 0.442, 0.451)` (30.3%). Cluster 1 didominasi posisi Recency tinggi (nasabah lama), Cluster 2 memiliki Frequency dan Monetary tinggi (Champions).
# - Berdasarkan `D_norm` saja, alternatif terdekat tiap cluster adalah: Cluster 0 `Kemitraan` (`0.3389`), Cluster 1 `Pemasaran` (`0.2725`), dan Cluster 2 `Kemitraan` (`0.2232`). Jarak ini hanya mengukur kedekatan profil strategi terhadap centroid target, belum memperhitungkan kompromi global `Q`.
# - Oleh sebab itu, hasil akhir `Q'` dapat berbeda dari sekadar alternatif terdekat; bagian berikutnya menunjukkan bagaimana `Q`, `D_norm`, dan parameter `β` digabungkan.

# %% [markdown] id="433-example"
# ### Tabel 4.22 — contoh perhitungan Q′ (C1, v = 0,5; β = 0,8)
# `vikor_cluster()` menghitung Q′ = (1−β)·Q + β·D_norm dan peringkatnya, lalu dicek silang
# terhadap `modified_vikor()` backend. `show_vikor_cluster()` menampilkan rincian komponen
# Q′, D_norm, dan himpunan kompromi untuk C1.

# %% id="eefe39d8"
def vikor_cluster(k, cid, v=V_FIXED, beta=BETA_DEMO):
    """Q' = (1-beta)*Q(v) + beta*D_norm. Return Q', ranking (indeks, terbaik dulu), compromise set."""
    Q_v = compute_compromise_index(S, R, v=float(v))
    Q_mod = (1 - beta) * Q_v + beta * DATA[k]["distances"][cid]
    rank = np.argsort(Q_mod, kind="stable")
    comp = validate_compromise_solution(Q_mod[rank], S, R, rank)
    return Q_mod, rank, comp

# Cek silang terhadap modified_vikor() backend
for _c in range(3):
    _chk = modified_vikor(decision, vikor_weights, VIKOR_CRITERIA_TYPES, v=V_FIXED, beta=BETA_DEMO,
                          cluster_distances=DATA[3]["distances"][_c])
    assert np.allclose(_chk["Q_modified"], vikor_cluster(3, _c)[0]), f"Q' berbeda dari backend (C{_c})"
print("✓ Q' notebook konsisten dengan modified_vikor() backend untuk semua cluster k=3")

def show_vikor_cluster(k, cid, v=V_FIXED, beta=BETA_DEMO):
    Q_mod, rank, comp = vikor_cluster(k, cid, v, beta)
    Q_v = compute_compromise_index(S, R, v=float(v)); dists = DATA[k]["distances"][cid]
    print("=" * 100)
    print(f"CONTOH HITUNG — k={k}, cluster {cid} ({DATA[k]['segment'][cid]}, {DATA[k]['pcts'][cid]:.1f}%) | v={v}, β={beta}")
    print("=" * 100)
    tab = pd.DataFrame({"Strategi": VIKOR_STRATEGY_LABELS, "Q": Q_v.round(4), "D_norm": dists.round(4),
                        "(1-β)·Q": ((1 - beta) * Q_v).round(4), "β·D": (beta * dists).round(4), "Q'": Q_mod.round(4)})
    tab["Rank"] = np.argsort(np.argsort(Q_mod, kind="stable")) + 1
    display(tab.sort_values("Rank").reset_index(drop=True))
    print(f"Selisih Q'(A2) − Q'(A1) = {Q_mod[rank[1]] - Q_mod[rank[0]]:.4f} (DQ = {DQ:.2f}) | himpunan kompromi: "
          f"{[SHORT_NAME[VIKOR_STRATEGY_LABELS[i]] for i in comp]}")

show_vikor_cluster(3, 1)   # C1 (Lost / At-Risk)

# %% [markdown] id="433-rank1"
# ### Tabel 4.23–4.24 — Rank-1 untuk β ∈ {0,0; 0,5; 0,8; 1,0} dan urutan penuh (v = 0,5)
# Merangkum strategi peringkat pertama tiap cluster pada beberapa nilai β, serta urutan penuh
# 6 strategi pada β = 0,8 (`k = 3`).

# %% id="fc21848c"
rows = []
for cid in range(3):
    row = {"Cluster": cid, "Segmen": DATA[3]["segment"][cid], "Size (%)": round(DATA[3]["pcts"][cid], 1)}
    for b in BETA_ROWS:
        row[f"Rank-1 β={b}"] = SN[vikor_cluster(3, cid, beta=b)[1][0]]
    rows.append(row)
display(pd.DataFrame(rows))

rows = []
for cid in range(3):
    rk = vikor_cluster(3, cid, beta=BETA_DEMO)[1]
    rows.append({"Cluster": cid, "Segmen": DATA[3]["segment"][cid], **{f"#{p+1}": SN[i] for p, i in enumerate(rk)}})
print(f"\nUrutan penuh k=3 pada β={BETA_DEMO}, v={V_FIXED}")
display(pd.DataFrame(rows))

# %% [markdown] id="interpretasi-433-rank"
# ### Interpretasi peringkat dan pergeseran β (4.3.3)
#
# - Pada contoh Cluster 1 (`Lost / At-Risk`, 46.5%) dengan `v = 0.5` dan `β = 0.8`: `Pemasaran Digital dan Akuisisi` menempati Rank 1 dengan `Q' = 0.3801`, diikuti `Program Retensi Nasabah` `Q' = 0.4028` (selisih `0.0226`, `DQ = 0.20`) dan kompromi set `['Pemasaran', 'Retensi', 'CrossSell', 'Kemitraan', 'Kampanye']`. Meskipun `Q` global Retensi jauh lebih kecil (`0.0303` vs `0.8107`), `D_norm` Pemasaran lebih kecil (`0.2725` vs `0.4959`), sehingga komponen `β · D_norm` mengangkat Pemasaran ke posisi pertama.
# - Pergeseran Rank-1 terhadap `β`: pada `β = 0.0` dan `β = 0.5` ketiga cluster memilih `Retensi`; pada `β = 0.8` Cluster 1 bergeser ke `Pemasaran`; pada `β = 1.0` Cluster 0 dan Cluster 2 bergeser ke `Kemitraan` sedangkan Cluster 1 tetap `Pemasaran`. Semakin besar `β`, semakin besar pengaruh jarak centroid relatif terhadap indeks kompromi global.
# - Urutan penuh pada `β = 0.8`: Cluster 0 `Retensi > CrossSell > Kemitraan > Pemasaran > Premium > Kampanye`; Cluster 1 `Pemasaran > Retensi > CrossSell > Kemitraan > Kampanye > Premium`; Cluster 2 `Retensi > CrossSell > Kemitraan > Premium > Pemasaran > Kampanye`.
# - Ambang numerik `β*` saat peringkat berubah tidak dihitung pada output ini (`[BELUM TERSEDIA]`); yang tersedia adalah perubahan Rank-1 pada grid `β` yang diuji.

# %% [markdown] id="434-title"
# ## **4.3.4 Ringkasan Rekomendasi Strategi Pemasaran per Segmen**
#
# Ringkasan rekomendasi utama dan anggota *compromise set* untuk konfigurasi ilustratif
# `k = 3`, `v = 0,5`, `β = 0,8` (Tabel 4.25–4.26).

# %% id="4a68c6a9"
REKOM = []
for cid in range(3):
    Q_mod, rank, comp = vikor_cluster(3, cid, v=V_FIXED, beta=BETA_DEMO)
    REKOM.append({"Cluster": cid, "Segmen": DATA[3]["segment"][cid], "Size (%)": round(DATA[3]["pcts"][cid], 1),
                  "Rekomendasi utama": SN[rank[0]], "Q' utama": round(float(Q_mod[rank[0]]), 4),
                  "Selisih Q' (A2−A1)": round(float(Q_mod[rank[1]] - Q_mod[rank[0]]), 4),
                  "#Alternatif kompromi": len(comp)})
REKOM = pd.DataFrame(REKOM)
print(f"RINGKASAN REKOMENDASI — k=3, v={V_FIXED}, β={BETA_DEMO} (Tabel 4.25)")
display(REKOM)

rows = []
for cid in range(3):
    _, rank, comp = vikor_cluster(3, cid, v=V_FIXED, beta=BETA_DEMO)
    rows.append({"Cluster": cid, "Segmen": DATA[3]["segment"][cid],
                 "Anggota compromise set": ", ".join(SN[i] for i in comp)})
print(f"\nANGGOTA COMPROMISE SET — k=3, v={V_FIXED}, β={BETA_DEMO} (Tabel 4.26)")
display(pd.DataFrame(rows))

# %% [markdown] id="interpretasi-434"
# ### Interpretasi rekomendasi 4.3.4
#
# - Pada konfigurasi `v = 0.5`, `β = 0.8`, rekomendasi utama adalah: Cluster 0 `Retensi` (`Q' = 0.3470`, selisih `0.0151`, 5 alternatif kompromi); Cluster 1 `Pemasaran` (`Q' = 0.3801`, selisih `0.0226`, 5 alternatif); Cluster 2 `Retensi` (`Q' = 0.2108`, selisih `0.0229`, 4 alternatif).
# - Selisih `Q'(A2) - Q'(A1)` terkecil ada pada Cluster 0 (`0.0151`) dan terbesar pada Cluster 2 (`0.0229`). Semua selisih berada di bawah `DQ = 0.20`, sehingga hasil dibaca sebagai rekomendasi berbasis himpunan kompromi, bukan satu pemenang tunggal.
# - Compromise set Cluster 0 memuat `Retensi, CrossSell, Kemitraan, Pemasaran, Premium`; Cluster 1 memuat `Pemasaran, Retensi, CrossSell, Kemitraan, Kampanye`; Cluster 2 memuat `Retensi, CrossSell, Kemitraan, Premium`. Rekomendasi utama dapat dilengkapi alternatif dalam himpunan sesuai kapasitas dan prioritas bank, dengan Cluster 1 sebagai prioritas reaktivasi dan Cluster 2 sebagai prioritas mempertahankan nasabah bernilai tinggi.

# %% [markdown] id="44-title"
# # **4.4 Pengujian Ketangguhan Sistem dan Rekomendasi**

# %% [markdown] id="441-title"
# ## **4.4.1 Validasi Kondisi Kompromi**
#
# Validasi mengikuti Eq. 6.26 dan uji stabilitas: (a) *acceptable advantage*:
# Q′(A2) − Q′(A1) ≥ DQ = 1/(m−1); (b) *acceptable stability*: A1 juga terbaik menurut S atau R.
# Jika keduanya terpenuhi → solusi kompromi **tunggal**; jika tidak → **himpunan** solusi
# kompromi. Diuji pada 12 kombinasi (`k = 3` × β ∈ {0,0; 0,5; 0,8; 1,0}, `v = 0,5`).

# %% [markdown] id="441-table"
# ### Tabel 4.27–4.28 — validasi solusi kompromi (v = 0,5)
# `validate_compromise_solution()` dari backend menjadi acuan; `compromise_check()` memeriksa
# selisih Q′ dua peringkat teratas terhadap `DQ` dan kestabilan A1 terhadap S/R.

# %% id="92353788"
BEST_S, BEST_R = int(np.argmin(S)), int(np.argmin(R))

def compromise_check(cid, beta, v=V_FIXED):
    Q, rank, comp = vikor_cluster(3, cid, v=v, beta=beta)
    gap = Q[rank[1]] - Q[rank[0]]
    adv = bool(gap >= DQ); stab = bool(int(rank[0]) in (BEST_S, BEST_R))
    assert (len(comp) == 1) == (adv and stab), "logika validasi tidak konsisten dengan backend"
    return {"Cluster": cid, "Segmen": DATA[3]["segment"][cid], "β": beta, "A1": SN[rank[0]], "A2": SN[rank[1]],
            "Selisih Q'(A2)-Q'(A1)": round(float(gap), 4), "DQ": round(DQ, 3),
            "Advantage": adv, "Stability": stab, "Status": "Tunggal" if len(comp) == 1 else "Himpunan",
            "#Kompromi": len(comp), "Himpunan kompromi": [SN[i] for i in comp]}

CC = pd.DataFrame([compromise_check(cid, b) for cid in range(3) for b in BETA_ROWS])
print(f"VALIDASI KOMPROMI — k=3, v={V_FIXED} (Tabel 4.27)")
display(CC)
print("\nRingkasan: jumlah skenario (cluster × β) dengan solusi kompromi TUNGGAL:")
display(CC.groupby("β")["Status"].apply(lambda s: f"{(s == 'Tunggal').sum()} dari {len(s)}").to_frame())
print("\nJumlah alternatif dalam himpunan kompromi per β (Tabel 4.28):")
display(CC.pivot_table(index="β", columns="Cluster", values="#Kompromi", aggfunc="first"))

# %% [markdown] id="interpretasi-441"
# ### Interpretasi validasi kompromi 4.4.1
#
# - Sebanyak 12 skenario (`k = 3` × `β ∈ {0.0, 0.5, 0.8, 1.0}`, `v = 0.5`) diuji dengan `DQ = 0.20`. Seluruh skenario berstatus `Himpunan`; jumlah skenario dengan solusi kompromi tunggal adalah `0 dari 3` pada setiap nilai `β`.
# - Kriteria `Advantage` bernilai `False` untuk seluruh 12 skenario. Kriteria `Stability` bernilai `True` pada `β = 0.0` dan `β = 0.5`, serta `False` pada `β = 1.0` untuk ketiga cluster; pada Cluster 1 `Stability` juga `False` pada `β = 0.8`.
# - Selisih `Q'(A2) - Q'(A1)` berkisar dari `0.0112` hingga `0.0873`; nilai terbesar terjadi pada Cluster 0 saat `β = 1.0` (`0.0873`). Jumlah alternatif dalam himpunan kompromi pada `β = 0.8` adalah 5 untuk Cluster 0, 5 untuk Cluster 1, dan 4 untuk Cluster 2; pada `β = 1.0` menjadi 5, 3, dan 4.
# - Implikasi: output validasi tidak mengklaim solusi tunggal yang stabil di semua kondisi. Rekomendasi harus disajikan bersama compromise set dan sensitivitas parameter, terutama karena pada `β = 1.0` stabilitas ranking menurun.

# %% [markdown] id="442-title"
# ## **4.4.2 Analisis Sensitivitas**
#
# Grid search 11 × 11 = 121 kombinasi (v, β) dari 0,0 sampai 1,0 langkah 0,1 terhadap baseline
# VIKOR standar (v = 0,5; β = 0,0) untuk `k = 3`. `evaluate_stability()` dari backend
# menghitung **TRS_full** (121 skenario), **TRS_unique** (111 skenario unik; baris β = 1
# diduplikasi), dan korelasi peringkat Spearman (r_s) tiap skenario terhadap baseline.

# %% [markdown] id="442-sweep"
# ### Sweep 121 skenario (v × β)
# `evaluate_stability()` dijalankan untuk tiap cluster `k = 3`; hasilnya disimpan dalam `SENS`
# dan diringkas ke `META` (TRS, ρ, jumlah alternatif kompromi, distribusi Rank-1).

# %% id="2e4c545f"
V_GRID    = np.round(np.linspace(0.0, 1.0, 11), 1)
BETA_GRID = np.round(np.linspace(0.0, 1.0, 11), 1)
BASE_V, BASE_BETA = V_FIXED, 0.0

def sweep_sensitivity(cid):
    dists = DATA[3]["distances"][cid]
    rep = evaluate_stability(decision, vikor_weights, VIKOR_CRITERIA_TYPES, dists, baseline_v=BASE_V, baseline_beta=BASE_BETA)
    nv, nb = len(V_GRID), len(BETA_GRID)
    top = np.array([sc["ranking"][0] for sc in rep["scenarios"]]).reshape(nv, nb)
    rho = np.array([sc["spearman_rho"] for sc in rep["scenarios"]]).reshape(nv, nb)
    ncomp = np.array([len(sc["full_result"]["compromise_solutions"]) for sc in rep["scenarios"]]).reshape(nv, nb)
    base = modified_vikor(decision, vikor_weights, VIKOR_CRITERIA_TYPES, v=BASE_V, beta=BASE_BETA, cluster_distances=dists)
    return {"top": top, "rho": rho, "ncomp": ncomp, "top_ref": int(base["ranking"][0]["alternative_index"]),
            "trs_full": rep["trs_full_percent"], "trs_unique": rep["trs_unique_percent"]}

SENS = {cid: sweep_sensitivity(cid) for cid in range(3)}

def sens_meta(cid):
    s = SENS[cid]
    return {"Cluster": cid, "Segmen": DATA[3]["segment"][cid], "Size (%)": round(DATA[3]["pcts"][cid], 1),
            "Rank-1 baseline": SN[s["top_ref"]], "TRS_full (%)": round(s["trs_full"], 2), "TRS_unique (%)": round(s["trs_unique"], 2),
            "ρ avg": round(float(s["rho"].mean()), 3), "ρ min": round(float(s["rho"].min()), 3),
            "#Kompromi min": int(s["ncomp"].min()), "#Kompromi max": int(s["ncomp"].max()),
            "Status TRS": "Sangat Stabil" if s["trs_full"] >= 80 else "Stabil" if s["trs_full"] >= 60 else "Cukup" if s["trs_full"] >= 40 else "Sensitif",
            "Distribusi Rank-1": {SN[i]: int(np.sum(s["top"] == i)) for i in np.unique(s["top"])}}
META = pd.DataFrame([sens_meta(cid) for cid in range(3)])
print("✓ sweep 121 skenario selesai untuk semua cluster k=3")

# %% [markdown] id="442-trs-title"
# ### Top Rank Stability (TRS) — Tabel 4.29 dan Gambar 4.13
# **TRS_full** = persentase dari 121 skenario dengan Rank-1 sama dengan baseline;
# **TRS_unique** = persentase dari 111 skenario unik. Ringkasan TRS per cluster disertai
# rata-rata tertimbang ukuran cluster, lalu heatmap Rank-1 pada grid (v × β) untuk `k = 3`.

# %% id="17aa59e5"
print(f"TRS — k=3 | baseline v={BASE_V}, β={BASE_BETA} (Tabel 4.29)")
display(META[["Cluster", "Segmen", "Size (%)", "Rank-1 baseline", "TRS_full (%)", "TRS_unique (%)", "Status TRS", "Distribusi Rank-1"]])
w = DATA[3]["pcts"] / 100
ringkas = pd.DataFrame([{
    "TRS_full tertimbang (%)": round(float(np.sum(w * META["TRS_full (%)"].values)), 2),
    "TRS_unique tertimbang (%)": round(float(np.sum(w * META["TRS_unique (%)"].values)), 2),
    "TRS_full min (%)": META["TRS_full (%)"].min(), "TRS_full max (%)": META["TRS_full (%)"].max(),
}])
print("\nRingkasan TRS (tertimbang ukuran cluster):"); display(ringkas)

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
STRAT_COLORS = plt.cm.tab10(np.arange(6))
def plot_rank1_heatmaps():
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6), squeeze=False)
    used = set()
    for cid in range(3):
        ax = axes[0][cid]; top = SENS[cid]["top"]; used |= set(np.unique(top).tolist())
        ax.imshow(top, origin="lower", cmap=ListedColormap(STRAT_COLORS), vmin=-0.5, vmax=5.5, aspect="auto", extent=[-0.05, 1.05, -0.05, 1.05])
        ax.set_title(f"C{cid} — {DATA[3]['segment'][cid]} (TRS {SENS[cid]['trs_full']:.0f}%)", fontsize=10)
        ax.set_xlabel("β"); ax.set_ylabel("v"); ax.set_xticks(BETA_GRID[::2]); ax.set_yticks(V_GRID[::2])
    fig.legend(handles=[Patch(color=STRAT_COLORS[i], label=SN[i]) for i in sorted(used)], loc="lower center", ncol=len(used), frameon=False)
    plt.suptitle("Gambar 4.13 — Rank-1 pada 121 skenario (v × β), k=3", fontweight="bold")
    plt.tight_layout(rect=(0, 0.05, 1, 0.96)); plt.show()
plot_rank1_heatmaps()

# %% [markdown] id="interpretasi-442-trs"
# ### Interpretasi TRS 4.4.2
#
# - Dengan baseline `v = 0.5`, `β = 0.0`, `TRS_full` Cluster 0 `65.29%` (Stabil), Cluster 1 `47.11%` (Cukup), Cluster 2 `67.77%` (Stabil); `TRS_unique` masing-masing `71.17%`, `51.35%`, `73.87%`. Secara tertimbang ukuran cluster, `TRS_full = 57.58%` dan `TRS_unique = 62.77%`, dengan rentang `TRS_full` dari `47.11%` (minimum) sampai `67.77%` (maksimum).
# - Cluster 2 paling stabil, diikuti Cluster 0, sedangkan Cluster 1 paling sensitif terhadap perubahan `v` dan `β`. Ini sejalan dengan posisi Cluster 1 yang pada `β = 0.8` sudah bergeser ke `Pemasaran`.
# - Distribusi Rank-1 pada 121 skenario: Cluster 0 `Retensi 79`, `CrossSell 31`, `Kemitraan 11`; Cluster 2 `Retensi 82`, `CrossSell 28`, `Kemitraan 11`. Distribusi lengkap Cluster 1 tidak tercetak utuh pada output (`[BELUM TERSEDIA]`), tetapi baris yang tampak memuat `Retensi 57` dan `Pemasaran 32`.

# %% [markdown] id="442-spec-title"
# ### Spearman's Rank Correlation — Tabel 4.30
# Korelasi peringkat Spearman (r_s) urutan penuh tiap skenario terhadap baseline, diringkas
# per cluster: rata-rata, minimum, dan jumlah alternatif kompromi.

# %% id="4fe5f74b"
print(f"Spearman ρ terhadap baseline — k=3, v={V_FIXED} (Tabel 4.30)")
display(META[["Cluster", "Segmen", "Size (%)", "ρ avg", "ρ min", "#Kompromi min", "#Kompromi max"]])
# %% [markdown] id="interpretasi-442-spearman"
# ### Interpretasi Spearman dan sensitivitas 4.4.2
#
# - Korelasi peringkat Spearman rata-rata terhadap baseline: Cluster 0 `0.693`, Cluster 1 `0.503`, Cluster 2 `0.744`; nilai minimum masing-masing `-0.143`, `-0.600`, dan `0.143`. Cluster 2 memiliki rata-rata korelasi tertinggi dan tidak pernah negatif pada skenario yang diuji, sedangkan Cluster 1 memiliki rata-rata terendah dan dapat mengalami pembalikan peringkat (`ρ` minimum `-0.600`).
# - Hasil Spearman konsisten dengan TRS: Cluster 0 dan Cluster 2 berstatus `Stabil`, Cluster 1 `Cukup`. Sensitivitas jumlah alternatif kompromi: Cluster 0 minimum 2 dan maksimum 6, Cluster 1 minimum 2 dan maksimum 5, Cluster 2 minimum 2 dan maksimum 4.
# - Secara keseluruhan, pipeline FAHP–VIKOR termodifikasi menghasilkan rekomendasi yang cukup stabil untuk Cluster 0 dan Cluster 2, tetapi rekomendasi Cluster 1 perlu dibaca lebih hati-hati karena sensitivitas dan pembalikan peringkatnya lebih tinggi. Ambang flip `β*` tidak dihitung pada notebook ini (`[BELUM TERSEDIA]`).

