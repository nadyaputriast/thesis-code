# =====================================================================
# FAHP -- Hierarchical criteria structure (Tabel 7.2, Gambar 7.3)
# =====================================================================
#
# Level 2: 5 main criteria. Level 3: subcriteria exist ONLY under
# "Risiko" (3 subcriteria) and "Hubungan" (2 subcriteria). "Biaya",
# "Keuntungan", and "Kemudahan" have no subcriteria -- they are leaf
# nodes directly at Level 2.
#
# Because of this, solve_slsqp() must run THREE separate times (once
# per matrix below), and the two subcriteria groups' results must be
# combined with their parent's weight via Eq 6.15 (w_global = w_lokal *
# w_utama) -- see app/core/fahp/hierarchical_weights.py, which exists
# in this codebase specifically for this step.

FAHP_MAIN_CRITERIA_LABELS = ["Risiko", "Biaya", "Keuntungan", "Kemudahan", "Hubungan"]

# Tabel 9.2 -- Matriks Perbandingan Berpasangan Kriteria Utama
FAHP_MAIN_CRITERIA_MATRIX = [
    [1,    7,    5,    7,    3],
    [1/7,  1,    1/3,  3,    1/7],
    [1/5,  3,    1,    5,    1/3],
    [1/7,  1/3,  1/5,  1,    1/7],
    [1/3,  7,    3,    7,    1],
]

FAHP_RISIKO_SUBCRITERIA_LABELS = ["Reputasi", "Finansial", "Operasional"]

# Tabel 9.3 -- Matriks Perbandingan Berpasangan Subkriteria Risiko Implementasi
FAHP_RISIKO_SUBCRITERIA_MATRIX = [
    [1,    3,   1/3],
    [1/3,  1,   1/5],
    [3,    5,   1],
]

FAHP_HUBUNGAN_SUBCRITERIA_LABELS = ["Retensi Nasabah", "Nilai Eksklusif"]

# Tabel 9.4 -- Matriks Perbandingan Berpasangan Subkriteria Hubungan Jangka Panjang
FAHP_HUBUNGAN_SUBCRITERIA_MATRIX = [
    [1,    5],
    [1/5,  1],
]

# The final 8 LEAF-level criteria that feed VIKOR's decision matrix,
# in the exact column order VIKOR_DECISION_MATRIX below uses. "Risiko"
# and "Hubungan" themselves do NOT appear -- they are replaced by their
# subcriteria, since a hierarchical weight vector must bottom out at
# leaf nodes before it can weight a flat decision matrix.
VIKOR_CRITERIA_LABELS = [
    "Keuntungan",
    "Biaya",
    "Kemudahan",
    "Risiko_Finansial",
    "Risiko_Operasional",
    "Risiko_Reputasi",
    "Hubungan_NilaiEksklusif",
    "Hubungan_RetensiNasabah",
]

# =====================================================================
# VIKOR -- Decision matrix (Tabel 9.5) and criteria types (Eq 6.18/6.19)
# =====================================================================
#
# Cell values are the literature-synthesized RANKING (1..6) each
# strategy received on that criterion -- NOT a raw performance score.
# Row order matches VIKOR_STRATEGY_LABELS; column order matches
# VIKOR_CRITERIA_LABELS.

VIKOR_STRATEGY_LABELS = [
    "Program Retensi Nasabah",
    "Pemasaran Digital dan Akuisisi",
    "Cross Selling dan Up Selling",
    "Kampanye Aktifkan Kembali",
    "Kemitraan Strategis",
    "Layanan Premium",
]

# Untung Biaya Mudah R.Fin R.Ops R.Rep NilaiEks Retensi
VIKOR_DECISION_MATRIX = [
    [2, 3, 3, 6, 4, 6, 3, 1],   # Program Retensi Nasabah
    [3, 6, 5, 2, 2, 2, 5, 5],   # Pemasaran Digital dan Akuisisi
    [1, 1, 1, 4, 6, 4, 2, 3],   # Cross Selling dan Up Selling
    [6, 2, 2, 5, 5, 5, 6, 6],   # Kampanye Aktifkan Kembali
    [4, 5, 6, 1, 1, 1, 4, 4],   # Kemitraan Strategis
    [5, 4, 4, 3, 3, 3, 1, 2],   # Layanan Premium
]

# Per Eq 6.18/6.19: "benefit" = rank 1 is the MOST FAVORABLE condition
# (f* = min, f- = max). "cost" = rank 1 is the MOST DANGEROUS/RISKY
# condition (f* = max, f- = min). Column order matches VIKOR_CRITERIA_LABELS.
VIKOR_CRITERIA_TYPES = [
    "benefit",  # Keuntungan               (1 = margin profit tertinggi)
    "benefit",  # Biaya                    (1 = paling hemat)
    "benefit",  # Kemudahan                (1 = paling mudah)
    "cost",     # Risiko_Finansial         (1 = paling berisiko)
    "cost",     # Risiko_Operasional       (1 = paling berisiko)
    "cost",     # Risiko_Reputasi          (1 = paling berisiko)
    "benefit",  # Hubungan_NilaiEksklusif  (1 = dampak tertinggi)
    "benefit",  # Hubungan_RetensiNasabah  (1 = dampak tertinggi)
]

# =====================================================================
# VIKOR -- Target ideal vectors per strategy (Tabel 7.3)
# =====================================================================
#
# Domain-driven profile initialization from CRM literature -- these are
# heuristic BASELINE coordinates, not something derived mathematically
# from the FAHP/clustering results, and not something end users adjust
# via the UI. Their robustness is validated via the 121-scenario (v,
# beta) sensitivity sweep (app/core/vikor/sensitivity_metric.py).
#
# Two versions exist because clustering can pick EITHER RFM (3 dims) or
# LRFM (4 dims) as the winning feature set (see clustering_service.py's
# "winning_model") -- vikor_service.py must select the matching version.
#
# RFM column order:  [Recency, Frequency, Monetary]
# LRFM column order: [Length, Recency, Frequency, Monetary]
# (matches app/core/preprocessing/feature_extraction.py's extract_rfm /
# extract_lrfm column order exactly -- verified against that file.)

VIKOR_TARGET_VECTORS_RFM = {
    "Program Retensi Nasabah":        [0.2, 0.8, 0.7],
    "Pemasaran Digital dan Akuisisi": [0.8, 0.2, 0.2],
    "Cross Selling dan Up Selling":   [0.2, 0.9, 0.6],
    "Kampanye Aktifkan Kembali":      [0.9, 0.1, 0.3],
    "Kemitraan Strategis":            [0.5, 0.5, 0.5],
    "Layanan Premium":                [0.1, 0.8, 1.0],
}

VIKOR_TARGET_VECTORS_LRFM = {
    "Program Retensi Nasabah":        [0.8, 0.2, 0.8, 0.7],
    "Pemasaran Digital dan Akuisisi": [0.2, 0.8, 0.2, 0.2],
    "Cross Selling dan Up Selling":   [0.6, 0.2, 0.9, 0.6],
    "Kampanye Aktifkan Kembali":      [0.8, 0.9, 0.1, 0.3],
    "Kemitraan Strategis":            [0.5, 0.5, 0.5, 0.5],
    "Layanan Premium":                [0.7, 0.1, 0.8, 1.0],
}

FAHP_HIERARCHY_ROOT = {
    "label": "root",
    "matrix": FAHP_MAIN_CRITERIA_MATRIX,
    "children": [
        {
            "label": "Risiko",
            "matrix": FAHP_RISIKO_SUBCRITERIA_MATRIX,
            "children": [
                {"label": "Risiko_Reputasi", "children": []},
                {"label": "Risiko_Finansial", "children": []},
                {"label": "Risiko_Operasional", "children": []},
            ],
        },
        {"label": "Biaya", "children": []},
        {"label": "Keuntungan", "children": []},
        {"label": "Kemudahan", "children": []},
        {
            "label": "Hubungan",
            "matrix": FAHP_HUBUNGAN_SUBCRITERIA_MATRIX,
            "children": [
                {"label": "Hubungan_RetensiNasabah", "children": []},
                {"label": "Hubungan_NilaiEksklusif", "children": []},
            ],
        },
    ],
}

def get_target_vectors_matrix(winning_model: str):
    """
    Return the target ideal vector matrix (list of lists, one row per
    strategy, in VIKOR_STRATEGY_LABELS order) for whichever feature set
    clustering_service.py picked as the winner.

    Parameters
    ----------
    winning_model : str
        "RFM" or "LRFM" -- exactly as returned by
        ClusteringService.execute_pipeline()'s "winning_model" field.

    Returns
    -------
    list[list[float]], shape (6, 3) if RFM or (6, 4) if LRFM.

    Raises
    ------
    ValueError
        If winning_model is neither "RFM" nor "LRFM" -- a silent
        fallback here would mean picking the wrong-dimensioned target
        vectors and either crashing deep inside euclidean_distance.py
        with a cryptic shape-mismatch, or worse, broadcasting incorrectly
        without an error at all.
    """
    if winning_model == "RFM":
        source = VIKOR_TARGET_VECTORS_RFM
    elif winning_model == "LRFM":
        source = VIKOR_TARGET_VECTORS_LRFM
    else:
        raise ValueError(
            f"winning_model must be 'RFM' or 'LRFM', got {winning_model!r}."
        )
    return [source[label] for label in VIKOR_STRATEGY_LABELS]