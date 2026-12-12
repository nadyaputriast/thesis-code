import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.core.preprocessing.feature_extraction import extract_rfm_lrfm
from app.core.preprocessing.data_cleaning import (
    remove_duplicates,
    removed_invalid_records,
    filter_transaction_types,
    cap_outlier_iqr_matrix,
    conditional_log_transform_matrix,
    _compute_skewness,
)
from app.core.clustering.normalization import z_score_normalize, z_score_inverse_transform
from app.core.clustering.elbow_method import run_elbow_search, detect_elbow_point
from app.core.clustering.silhouette_score import silhouette_estimate

CLUSTERING_RANDOM_STATE = 42
IQR_FACTOR = 1.5
SKEWNESS_THRESHOLD = 1.0
MIN_CUSTOMERS = 10

# Optional observer for the async job runner. It only reports stage
# boundaries; it never influences what is computed.
ProgressCallback = Callable[[str, int, str], None]

_EXPM1_SAFE_LIMIT = 700.0

# Feature order is fixed by feature_extraction.build_feature_matrices().
FEATURE_NAMES = {
    "RFM": ["Recency", "Frequency", "Monetary"],
    "LRFM": ["Length", "Recency", "Frequency", "Monetary"],
}


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 1)


def _histogram(values: np.ndarray, bins: int = 20) -> dict:
    """Compact histogram for the UI.

    The backend never ships raw customer rows to the browser, so the shape of
    each feature has to be summarised here. The mean/std let the frontend draw
    a normal reference curve with the same moments as the data; they are not a
    normality claim.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"bin_edges": [], "counts": [], "mean": 0.0, "std": 0.0, "n": 0}

    counts, edges = np.histogram(finite, bins=bins)
    return {
        "bin_edges": [round(float(edge), 6) for edge in edges],
        "counts": [int(count) for count in counts],
        "mean": round(float(np.mean(finite)), 6),
        "std": round(float(np.std(finite)), 6),
        "n": int(finite.size),
    }


def _correlation_matrix(values: np.ndarray) -> List[List[Optional[float]]]:
    """Pearson correlation of the raw feature columns.

    Computed before log1p/winsorizing/z-score because the Data profile panel
    describes the data as received, not the modeling representation. A
    constant feature makes the correlation 0/0; that entry becomes None so the
    UI can render "—" instead of a fabricated zero.
    """
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] == 0:
        return []

    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.atleast_2d(np.corrcoef(values, rowvar=False))

    return [
        [
            None if not np.isfinite(corr[i, j]) else round(float(corr[i, j]), 4)
            for j in range(corr.shape[1])
        ]
        for i in range(corr.shape[0])
    ]


class ClusteringService:
    @staticmethod
    def _evaluate_feature_set(X_raw: np.ndarray, feature_names: List[str]) -> dict:
        """
        Run the full transformation -> clustering -> evaluation pipeline for
        one feature matrix.

        Stages (in order):
          1. conditional log1p   (only for |skewness| > 1.0)
          2. IQR winsorizing     (k = 1.5, per feature, in the logged space)
          3. z-score             (mean 0, std 1)
          4. elbow search        (k = K_MIN..min(K_MAX, n-1))
          5. silhouette for every k in that range; the final k is the
             silhouette maximum (or the elbow, if CLUSTERING_K_SELECTION=elbow)
          6. centroids inverse-transformed back to business units
        """
        n_samples = X_raw.shape[0]
        if n_samples < MIN_CUSTOMERS:
            raise ValueError(
                f"Only {n_samples} customers remain after preprocessing. "
                f"At least {MIN_CUSTOMERS} are required for meaningful clustering."
            )

        if X_raw.shape[1] != len(feature_names):
            raise ValueError("Feature names length does not match number of columns in X_raw.")

        # --- 1. Conditional log1p (skewness computed once, reused) --------
        skewness_before = {
            j: _compute_skewness(X_raw[:, j]) for j in range(X_raw.shape[1])
        }
        X_log, applied_log = conditional_log_transform_matrix(
            X_raw,
            columns=list(range(X_raw.shape[1])),
            skew_threshold=SKEWNESS_THRESHOLD,
            verbose=False,
            precomputed_skewness=skewness_before,
        )

        # --- 2. IQR capping (in the post-log space) ----------------------
        X_capped, iqr_lower, iqr_upper = cap_outlier_iqr_matrix(X_log, k=IQR_FACTOR)

        # --- 3. Z-score --------------------------------------------------
        X_norm, mean_vals, std_vals = z_score_normalize(X_capped)

        feature_trace = []
        for j, feature_name in enumerate(feature_names):
            capped_count = int(np.count_nonzero(~np.isclose(X_log[:, j], X_capped[:, j])))
            feature_trace.append({
                "feature": feature_name,
                "skewness_before": float(skewness_before[j]),
                "log1p_applied": bool(applied_log.get(j, False)),
                "skewness_after": float(_compute_skewness(X_log[:, j])),
                "iqr_lower": float(iqr_lower[j]) if np.isfinite(iqr_lower[j]) else None,
                "iqr_upper": float(iqr_upper[j]) if np.isfinite(iqr_upper[j]) else None,
                "capped_count": capped_count,
                "capped_percent": round(100.0 * capped_count / n_samples, 2),
                "mean_before_zscore": float(mean_vals[j]),
                "std_before_zscore": float(std_vals[j]),
                "raw_min": float(X_raw[:, j].min()),
                "raw_max": float(X_raw[:, j].max()),
                "raw_mean": float(X_raw[:, j].mean()),
                # Raw and post-log1p distributions. If log1p was not applied,
                # histogram_after is identical to histogram_before; the UI
                # renders the second panel only when log1p_applied is true.
                "histogram_before": _histogram(X_raw[:, j]),
                "histogram_after": _histogram(X_log[:, j]),
            })

        # --- 4. Elbow search --------------------------------------------
        k_max = min(settings.CLUSTERING_K_MAX, n_samples - 1)
        k_min = min(settings.CLUSTERING_K_MIN, k_max)
        if k_max < 2:
            raise ValueError(
                f"Cannot search for cluster counts with only {n_samples} customers."
            )

        elbow_results = run_elbow_search(
            X_norm,
            k_min=k_min,
            k_max=k_max,
            n_init=settings.CLUSTERING_N_INIT,
            random_state=CLUSTERING_RANDOM_STATE,
        )
        k_values = np.array([r["k"] for r in elbow_results])
        wcss_values = np.array([r["wcss"] for r in elbow_results])

        # --- 5. Silhouette for every k, then pick the final k ------------
        # The notebook reports both the elbow k and the silhouette-optimal k
        # for each feature set, then clusters at the silhouette maximum. Doing
        # the same here keeps the DSS and the thesis on one number.
        sample_size = settings.SILHOUETTE_SAMPLE_SIZE or None
        silhouette_curve = []
        for result in elbow_results:
            estimate = silhouette_estimate(
                X_norm,
                result["labels"],
                sample_size=sample_size,
                random_state=CLUSTERING_RANDOM_STATE,
            )
            silhouette_curve.append(
                {
                    "k": int(result["k"]),
                    "silhouette": float(estimate["score"]),
                    "sampled": bool(estimate["sampled"]),
                    "sample_size": estimate["sample_size"],
                }
            )

        elbow_k = int(detect_elbow_point(k_values, wcss_values))
        best_entry = max(silhouette_curve, key=lambda entry: entry["silhouette"])
        k_best_silhouette = int(best_entry["k"])

        if settings.CLUSTERING_K_SELECTION == "elbow":
            optimal_k = elbow_k
        else:
            optimal_k = k_best_silhouette

        optimal_model = next(r for r in elbow_results if r["k"] == optimal_k)
        chosen = next(entry for entry in silhouette_curve if entry["k"] == optimal_k)
        sil = {
            "score": chosen["silhouette"],
            "sampled": chosen["sampled"],
            "sample_size": chosen["sample_size"],
        }
        labels = optimal_model["labels"]

        # --- 6. Centroids back to raw business scale --------------------
        centroids = z_score_inverse_transform(
            optimal_model["centroids"],
            mean_vals,
            std_vals,
        )

        centroids_raw = centroids.copy()
        for j in range(centroids_raw.shape[1]):
            if applied_log.get(j, False):
                centroids_raw[:, j] = np.expm1(
                    np.clip(
                        centroids_raw[:, j],
                        -_EXPM1_SAFE_LIMIT,
                        _EXPM1_SAFE_LIMIT,
                    )
                )

        if not np.all(np.isfinite(centroids_raw)):
            raise ValueError("Clustering produced non-finite centroid values.")

        # Population bounds used by VIKOR's min-max centroid scaling, in the
        # same business units as centroids_raw. These MUST come from the raw
        # matrix, not X_capped: the thesis notebook computes
        # POP_MIN/POP_MAX = rfm_matrix.min()/max() on the raw features, and
        # IQR winsorizing would move those extremes.
        data_min = X_raw.min(axis=0).astype(float)
        data_max = X_raw.max(axis=0).astype(float)

        cluster_sizes = np.bincount(labels, minlength=optimal_k).tolist()

        return {
            "optimal_k": int(optimal_k),
            "elbow_k": int(elbow_k),
            "k_best_silhouette": int(k_best_silhouette),
            "k_selection_rule": settings.CLUSTERING_K_SELECTION,
            "silhouette_score": float(sil["score"]),
            "silhouette_sampled": bool(sil["sampled"]),
            "silhouette_sample_size": sil["sample_size"],
            "silhouette_curve": silhouette_curve,
            "wcss": float(optimal_model["wcss"]),
            "centroids_raw": centroids_raw,
            "labels": labels,
            "cluster_sizes": [int(n) for n in cluster_sizes],
            "data_min": data_min,
            "data_max": data_max,
            "k_range": {"min": int(k_min), "max": int(k_max)},
            "elbow_curve": [
                {"k": int(r["k"]), "wcss": float(r["wcss"])}
                for r in elbow_results
            ],
            "preprocessing_trace": {
                "log_method": "log1p",
                "skewness_threshold": SKEWNESS_THRESHOLD,
                "skewness_rule": "abs(skewness) > 1.0",
                "iqr_factor": IQR_FACTOR,
                "features": feature_trace,
            },
            "feature_correlation": {
                "features": list(feature_names),
                "matrix": _correlation_matrix(X_raw),
            },
        }

    @staticmethod
    def _evaluate_both_models(
        X_rfm: np.ndarray, X_lrfm: np.ndarray
    ) -> Tuple[dict, dict]:
        """
        Evaluate RFM and LRFM. The two workloads are independent, so they
        run concurrently by default; each one uses its own seeded RNG, so
        the results are identical to sequential execution.
        """
        if not settings.CLUSTERING_PARALLEL_MODELS:
            return (
                ClusteringService._evaluate_feature_set(X_rfm, FEATURE_NAMES["RFM"]),
                ClusteringService._evaluate_feature_set(X_lrfm, FEATURE_NAMES["LRFM"]),
            )

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="clustering") as pool:
            rfm_future = pool.submit(
                ClusteringService._evaluate_feature_set, X_rfm, FEATURE_NAMES["RFM"]
            )
            lrfm_future = pool.submit(
                ClusteringService._evaluate_feature_set, X_lrfm, FEATURE_NAMES["LRFM"]
            )
            return rfm_future.result(), lrfm_future.result()

    @staticmethod
    def execute_pipeline(
        records: List[Dict[str, Any]],
        customer_id_field: str,
        date_field: str,
        amount_field: str,
        transaction_id_field: Optional[str] = None,
        date_format: Optional[str] = None,
        transaction_type_field: Optional[str] = None,
        transaction_type_values: Optional[List[str]] = None,
        progress: Optional[ProgressCallback] = None,
    ) -> dict:
        """
        Orchestrate the preprocessing pipeline and the RFM vs LRFM contest.

        Data integration is intentionally NOT a step here: this DSS consumes
        a single transaction export, so there is no second source to join.
        The response states that explicitly instead of pretending a stage
        ran.

        Pipeline (same order as the thesis notebook):
          selection       keep only the mapped transaction type(s), e.g.
                          "Purchase". Without this, Frequency counts refunds
                          and Monetary sums withdrawals.
          cleaning        deduplicate, then drop missing / non-finite /
                          non-positive / bad-date rows
          reduction       transaction rows -> one RFM/LRFM row per customer
          transformation  log1p -> IQR winsorizing -> z-score
          modelling       elbow search + silhouette per k, RFM vs LRFM

        `transaction_type_field=None` disables the selection stage (generic
        upload). When the field is mapped but no values are given,
        settings.TRANSACTION_TYPE_VALUES ("Purchase") is used.
        """
        started = time.perf_counter()
        timings: Dict[str, float] = {}

        if not records:
            raise ValueError("The uploaded file contains no transaction rows.")

        if progress is not None:
            progress("selection", 5, "Memfilter tipe transaksi…")

        # ---------------- 0. TRANSACTION SELECTION -----------------------
        # Must run before deduplication/validation: the notebook filters the
        # raw frame to Purchases first, then cleans. Anything else makes the
        # row counts in the report disagree with the thesis.
        stage_start = time.perf_counter()
        selected_records = records
        transaction_filter: Optional[Dict[str, Any]] = None

        if transaction_type_field:
            values = list(transaction_type_values or settings.TRANSACTION_TYPE_VALUES)
            selected_records, transaction_filter = filter_transaction_types(
                records=records,
                field=transaction_type_field,
                values=values,
            )
            if not selected_records:
                breakdown = ", ".join(
                    f"{label}={count:,}"
                    for label, count in list(
                        transaction_filter["value_counts"].items()
                    )[:6]
                )
                raise ValueError(
                    f"No row has {transaction_type_field} = "
                    f"{', '.join(transaction_filter['allowed_values'])}. "
                    f"Values found: {breakdown or '(none)'}. Pick the values "
                    f"you actually want to analyse, or leave the transaction "
                    f"type unmapped to analyse every row."
                )

        timings["selection_ms"] = _ms(stage_start)

        if progress is not None:
            progress("cleaning", 15, "Membersihkan data transaksi…")

        # ---------------- 1. DATA CLEANING -------------------------------
        stage_start = time.perf_counter()

        keep_fields = [customer_id_field, date_field, amount_field]
        if transaction_id_field:
            keep_fields.append(transaction_id_field)

        # Deduplicate first, then validate -- the notebook's order
        # (remove_duplicates -> removed_invalid_records). Duplicate detection
        # runs on the raw rows, so when no transaction ID is mapped it still
        # compares the WHOLE row (raised column-count aside, this is why the
        # upload keeps every column when the ID is unmapped).
        deduped_records, n_duplicates = remove_duplicates(
            selected_records,
            key_fields=[transaction_id_field] if transaction_id_field else None,
        )

        cleaned_records, report = removed_invalid_records(
            deduped_records,
            required_fields=[customer_id_field, date_field, amount_field],
            numeric_fields=[amount_field],
            positive_fields=[amount_field],
            date_fields=[date_field],
            date_format=date_format,
            keep_fields=keep_fields,
        )
        report["duplicates"] = n_duplicates
        report["dedupe_key"] = transaction_id_field or "all_columns"
        report["rows_after_transaction_filter"] = len(selected_records)
        report["transaction_type_filtered"] = (
            transaction_filter["excluded_rows"] if transaction_filter else 0
        )
        valid_transaction_count = report["kept_rows"]

        # Date span of the cleaned transactions for the read-only Data
        # profile. removed_invalid_records() has already normalized every
        # date to a naive datetime, so min/max are safe here.
        date_values = [
            row[date_field]
            for row in cleaned_records
            if row.get(date_field) is not None
        ]
        if date_values:
            date_min = min(date_values).date()
            date_max = max(date_values).date()
            date_range = {
                "min": date_min.isoformat(),
                "max": date_max.isoformat(),
                "span_days": (date_max - date_min).days,
            }
        else:
            date_range = {"min": None, "max": None, "span_days": None}

        timings["cleaning_ms"] = _ms(stage_start)

        if not cleaned_records:
            raise ValueError(
                "No valid records remain after cleaning. Every row was "
                "dropped for one of: missing customer/date/amount, "
                "non-numeric or non-positive amount, unparseable date, or "
                "duplicate. Check the file and the column mapping."
            )

        if progress is not None:
            progress("reduction", 35, "Mengekstraksi fitur RFM dan LRFM…")

        # ---------------- 2. DATA REDUCTION ------------------------------
        stage_start = time.perf_counter()
        feature_stats: Dict[str, Any] = {}
        X_rfm, X_lrfm, customer_ids = extract_rfm_lrfm(
            cleaned_records,
            customer_id_field=customer_id_field,
            date_field=date_field,
            amount_field=amount_field,
            date_format=date_format,
            stats=feature_stats,
        )
        customer_count = len(customer_ids)
        timings["feature_extraction_ms"] = _ms(stage_start)

        if customer_count < MIN_CUSTOMERS:
            raise ValueError(
                f"Only {customer_count} unique customers were found. "
                f"At least {MIN_CUSTOMERS} customers are required for "
                f"meaningful clustering."
            )

        feature_preview = [
            {
                "customer_id": str(customer_ids[i]),
                "rfm": [float(v) for v in X_rfm[i]],
                "lrfm": [float(v) for v in X_lrfm[i]],
            }
            for i in range(min(10, customer_count))
        ]

        if progress is not None:
            progress(
                "clustering",
                60,
                "Menjalankan K-Means++ dan mengevaluasi jumlah cluster (k)…",
            )

        # ---------------- 3. TRANSFORMATION + MODELLING ------------------
        stage_start = time.perf_counter()
        rfm_metrics, lrfm_metrics = ClusteringService._evaluate_both_models(X_rfm, X_lrfm)
        timings["clustering_ms"] = _ms(stage_start)

        if progress is not None:
            progress("finalizing", 92, "Menyusun hasil dan profil segmen…")

        # Tie-break in favor of RFM (Occam's razor): a tie means the extra
        # Length dimension adds no discriminative power. Each model's score is
        # the silhouette of ITS final partition (the silhouette-maximum k by
        # default), so the two numbers describe comparable structures.
        if rfm_metrics["silhouette_score"] >= lrfm_metrics["silhouette_score"]:
            winning_model = "RFM"
            final_metrics = rfm_metrics
        else:
            winning_model = "LRFM"
            final_metrics = lrfm_metrics

        timings["total_ms"] = _ms(started)

        input_transaction_count = len(records)
        analysis_ready = len(cleaned_records)

        preprocessing = {
            "input_transaction_count": input_transaction_count,
            "selected_transaction_count": len(selected_records),
            "transaction_type_filtered_count": (
                transaction_filter["excluded_rows"] if transaction_filter else 0
            ),
            "transaction_filter": transaction_filter,
            "valid_transaction_count": valid_transaction_count,
            "duplicate_transaction_count": n_duplicates,
            "unique_transaction_count": analysis_ready,
            "transaction_count_after_deduplication": analysis_ready,
            "customer_count": customer_count,
            "reference_date": feature_stats.get("reference_date"),
            "reference_date_source": feature_stats.get("reference_date_source"),
            "date_range": date_range,
            "reduction": {
                "input_transaction_rows": input_transaction_count,
                "analysis_ready_transaction_rows": analysis_ready,
                "customer_feature_rows": customer_count,
                "rfm_feature_count": int(X_rfm.shape[1]),
                "lrfm_feature_count": int(X_lrfm.shape[1]),
                "row_reduction_percent": round(
                    100.0 * (1 - customer_count / max(analysis_ready, 1)), 2
                ),
            },
            "feature_preview": feature_preview,
            "stages": ClusteringService._build_stage_report(
                report=report,
                input_rows=input_transaction_count,
                valid_rows=valid_transaction_count,
                analysis_ready_rows=analysis_ready,
                duplicates=n_duplicates,
                customer_count=customer_count,
                date_format=date_format,
                reference_date=feature_stats.get("reference_date"),
                rfm_metrics=rfm_metrics,
                lrfm_metrics=lrfm_metrics,
                transaction_filter=transaction_filter,
            ),
            "timings": timings,
        }

        return {
            "cleaning_report": report,
            "preprocessing": preprocessing,
            "winning_model": winning_model,
            "winning_k": final_metrics["optimal_k"],
            "winning_silhouette_score": final_metrics["silhouette_score"],
            "centroids_raw": final_metrics["centroids_raw"],
            "data_min": final_metrics["data_min"],
            "data_max": final_metrics["data_max"],
            "rfm_details": rfm_metrics,
            "lrfm_details": lrfm_metrics,
        }

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_stage_report(
        report: Dict[str, Any],
        input_rows: int,
        valid_rows: int,
        analysis_ready_rows: int,
        duplicates: int,
        customer_count: int,
        date_format: Optional[str],
        reference_date: Optional[str],
        rfm_metrics: dict,
        lrfm_metrics: dict,
        transaction_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        The preprocessing narrative, one entry per stage.

        Order is the canonical data-preparation taxonomy (Han & Kamber:
        cleaning -> integration -> reduction -> transformation), NOT the
        execution order of the code. Integration is reported in its textbook
        position even though it does not apply, so the report reads as a
        complete answer to "which preprocessing steps did you perform?"
        instead of looking like integration was forgotten.

        Transaction-type selection is prepended when it ran, because it is a
        row-selection step that precedes every other one (the notebook filters
        to Purchases before cleaning) and the numbers only reconcile when the
        reader sees it first.
        """
        cleaning_metrics = [
            {"label": "Baris masuk pembersihan", "value": report.get("rows_after_transaction_filter", input_rows)},
            {"label": "Pelanggan/tanggal/jumlah yang hilang", "value": report["missing_required"]},
            {"label": "Tanggal tidak dapat diurai", "value": report["invalid_date"]},
            {"label": "Jumlah non-numerik", "value": report["non_numeric"]},
            {"label": "Jumlah nol atau negatif", "value": report["non_positive"]},
            {"label": "Transaksi duplikat", "value": duplicates},
            {"label": "Baris siap dianalisis", "value": analysis_ready_rows},
            {"label": "Format tanggal diterapkan", "value": date_format or "terdeteksi otomatis"},
        ]

        reduction_metrics = [
            {"label": "Baris transaksi", "value": analysis_ready_rows},
            {"label": "Pelanggan unik", "value": customer_count},
            {"label": "Fitur RFM per pelanggan", "value": 3},
            {"label": "Fitur LRFM per pelanggan", "value": 4},
            {
                "label": "Tanggal acuan Recency",
                "value": reference_date or "tanggal transaksi terbaru dalam file",
            },
        ]

        stages: List[Dict[str, Any]] = []
        if transaction_filter:
            value_metrics = [
                {"label": str(label), "value": int(count)}
                for label, count in transaction_filter["value_counts"].items()
            ]
            stages.append(
                {
                    "key": "selection",
                    "title": "Seleksi transaksi",
                    "applied": True,
                    "summary": (
                        f"Hanya baris dengan {transaction_filter['field']} = "
                        f"{', '.join(transaction_filter['allowed_values'])} yang "
                        f"dianalisis ({transaction_filter['rows_after']:,} dari "
                        f"{transaction_filter['rows_before']:,} baris). Transaksi "
                        "lain bukan belanja, sehingga tidak boleh masuk Frequency "
                        "maupun Monetary."
                    ),
                    "rows_before": transaction_filter["rows_before"],
                    "rows_after": transaction_filter["rows_after"],
                    "metrics": [
                        {"label": "Kolom tipe transaksi", "value": transaction_filter["field"]},
                        {
                            "label": "Nilai dipertahankan",
                            "value": ", ".join(transaction_filter["allowed_values"]),
                        },
                        {
                            "label": "Baris dikeluarkan",
                            "value": transaction_filter["excluded_rows"],
                        },
                        {"label": "Sebaran nilai di file", "value": "lihat di bawah"},
                        *value_metrics,
                    ],
                }
            )

        stages.extend(
            [
                {
                    "key": "cleaning",
                    "title": "Pembersihan data",
                    "applied": True,
                    "summary": (
                        "Duplikat dibuang lebih dulu, lalu transaksi tidak valid "
                        "(field wajib kosong, jumlah non-numerik/nol/negatif, "
                        "tanggal tidak terurai). Deteksi duplikat memakai "
                        f"{report.get('dedupe_key', 'semua kolom')}."
                    ),
                    "rows_before": report.get("rows_after_transaction_filter", input_rows),
                    "rows_after": analysis_ready_rows,
                    "metrics": cleaning_metrics,
                },
                {
                    "key": "integration",
                    "title": "Integrasi data",
                    "applied": False,
                    "summary": (
                        "Tidak berlaku untuk analisis ini: sistem pendukung "
                        "keputusan memakai satu ekspor transaksi, sehingga tidak "
                        "ada sumber kedua yang perlu direkonsiliasi atau digabung."
                    ),
                    "metrics": [],
                },
                {
                    "key": "reduction",
                    "title": "Reduksi data",
                    "applied": True,
                    "summary": (
                        f"{analysis_ready_rows:,} baris transaksi diagregasi "
                        f"menjadi {customer_count:,} profil pelanggan "
                        "(satu baris per pelanggan). Pemilihan fitur kemudian "
                        "hanya mempertahankan Recency, Frequency, dan Monetary (RFM), "
                        "ditambah Length untuk kandidat LRFM."
                    ),
                    "rows_before": analysis_ready_rows,
                    "rows_after": customer_count,
                    "metrics": reduction_metrics,
                },
                {
                    "key": "transformation",
                    "title": "Transformasi data",
                    "applied": True,
                    "summary": (
                        "Fitur ditransformasi dengan log1p hanya jika |kemiringan| > "
                        f"{SKEWNESS_THRESHOLD}, dibatasi pada pagar IQR "
                        f"{IQR_FACTOR}x, lalu distandarisasi z-score "
                        "sebelum K-Means++."
                    ),
                    "metrics": [
                        {"label": "Metode log", "value": "log1p (bersyarat)"},
                        {"label": "Metode outlier", "value": f"pembatasan IQR, k={IQR_FACTOR}"},
                        {"label": "Penskalaan", "value": "z-score (rata-rata 0, simpangan baku 1)"},
                        {"label": "Ambang kemiringan", "value": f"|kemiringan| > {SKEWNESS_THRESHOLD}"},
                        {"label": "Aturan pemilihan k", "value": f"silhouette maksimum (atau {settings.CLUSTERING_K_SELECTION})"},
                    ],
                    "models": {
                        "RFM": ClusteringService._transformation_summary(rfm_metrics),
                        "LRFM": ClusteringService._transformation_summary(lrfm_metrics),
                    },
                },
            ]
        )
        return stages

    @staticmethod
    def _transformation_summary(metrics: dict) -> Dict[str, Any]:
        return {
            "k_range": metrics["k_range"],
            "silhouette_sampled": metrics["silhouette_sampled"],
            "silhouette_sample_size": metrics["silhouette_sample_size"],
            "features": metrics["preprocessing_trace"]["features"],
        }