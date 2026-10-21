import numpy as np

from app.core.preprocessing.feature_extraction import extract_rfm, extract_lrfm
from app.core.preprocessing.data_cleaning import (
    remove_duplicates,
    removed_invalid_records,
    cap_outlier_iqr_matrix,
    conditional_log_transform_matrix,
)
from app.core.clustering.normalization import z_score_normalize, z_score_inverse_transform
from app.core.clustering.elbow_method import run_elbow_search, detect_elbow_point
from app.core.clustering.silhouette_score import silhouette_score

CLUSTERING_RANDOM_STATE = 42

_EXPM1_SAFE_LIMIT = 700.0

class ClusteringService:
    @staticmethod
    def _evaluate_feature_set(X_raw: np.ndarray) -> dict:
        """
        Runs the full preprocessing, clustering, and evaluation pipeline for a single feature matrix.
        """
        if X_raw.shape[0] < 10:
            raise ValueError("Insufficient data to perform meaningful clustering.")

        # --- Step 1: conditional log transform ---
        n_features = X_raw.shape[1]
        log_columns = list(range(n_features))
        X_log, applied_log = conditional_log_transform_matrix(
            X_raw, columns=log_columns, skew_threshold=1.0, verbose=False,
        )

        # --- Step 2: IQR capping (operates in whatever space X_log is in) ---
        X_capped, iqr_lower, iqr_upper = cap_outlier_iqr_matrix(X_log, k=1.5)

        # --- Step 3: Z-score ---
        X_norm, mean_vals, std_vals = z_score_normalize(X_capped)

        # --- Step 4: elbow search ---
        elbow_results = run_elbow_search(
            X_norm, k_min=3, k_max=10, n_init=10,
            random_state=CLUSTERING_RANDOM_STATE,
        )
        k_values = np.array([r["k"] for r in elbow_results])
        wcss_values = np.array([r["wcss"] for r in elbow_results])

        # --- Step 5: optimal k ---
        optimal_k = detect_elbow_point(k_values, wcss_values)

        # --- Step 6: silhouette at optimal k ---
        optimal_model = next(r for r in elbow_results if r["k"] == optimal_k)
        sil_score = silhouette_score(X_norm, optimal_model["labels"])

        # --- Step 7: inverse-transform centroids to RAW business scale ---
        # Only expm1 columns that were actually logged (see previous fix).
        centroids_z_in_raw_space = z_score_inverse_transform(
            optimal_model["centroids"], mean_vals, std_vals
        )
        centroids_raw = centroids_z_in_raw_space.copy()
        for j in range(centroids_raw.shape[1]):
            if applied_log.get(j, False):
                clipped = np.clip(
                    centroids_raw[:, j], -_EXPM1_SAFE_LIMIT, _EXPM1_SAFE_LIMIT
                )
                centroids_raw[:, j] = np.expm1(clipped)

        if not np.all(np.isfinite(centroids_raw)):
            raise ValueError(
                "Clustering produced non-finite centroid values. Check for "
                "degenerate columns (zero variance) or extreme outliers."
            )

        # --- Bounds for VIKOR min-max centroid scaling, in RAW space ---
        #
        data_min = X_capped.min(axis=0).copy()
        data_max = X_capped.max(axis=0).copy()
        for j, was_logged in applied_log.items():
            if was_logged:
                data_min[j] = np.expm1(data_min[j])
                data_max[j] = np.expm1(data_max[j])

        return {
            "optimal_k": optimal_k,
            "silhouette_score": sil_score,
            "wcss": optimal_model["wcss"],
            "centroids_raw": centroids_raw,
            "labels": optimal_model["labels"],
            "data_min": data_min,
            "data_max": data_max,
            "elbow_curve": [{"k": int(r["k"]), "wcss": float(r["wcss"])} for r in elbow_results],
        }

    @staticmethod
    def execute_pipeline(
        records: list,
        customer_id_field: str,
        date_field: str,
        amount_field: str,
        transaction_id_field: str = None,
    ) -> dict:
        """Orchestrate RFM vs LRFM competition; return winner."""
        input_transaction_count = len(records)
        cleaned_records, report = removed_invalid_records(
            records,
            required_fields=[customer_id_field, date_field, amount_field],
            numeric_fields=[amount_field],
            positive_fields=[amount_field],
        )
        valid_transaction_count = len(cleaned_records)
        
        cleaned_records, n_duplicates = remove_duplicates(
            cleaned_records, 
            key_fields=[transaction_id_field] if transaction_id_field else None,
        )
        report["duplicates"] = n_duplicates
        
        if not cleaned_records:
            raise ValueError("No valid records remain after cleaning.")

        X_rfm, _ = extract_rfm(cleaned_records, customer_id_field, date_field, amount_field)
        X_lrfm, _ = extract_lrfm(cleaned_records, customer_id_field, date_field, amount_field)
        feature_preview = [
            {
                "rfm": X_rfm[index].tolist(),
                "lrfm": X_lrfm[index].tolist(),
            }
            for index in range(min(10, len(X_rfm)))
        ]

        rfm_metrics = ClusteringService._evaluate_feature_set(X_rfm)
        lrfm_metrics = ClusteringService._evaluate_feature_set(X_lrfm)

        # Tie-break in favor of RFM (Occam's razor). Ties mean the extra
        # Length dimension in LRFM adds no discriminative power.
        if rfm_metrics["silhouette_score"] >= lrfm_metrics["silhouette_score"]:
            winning_model = "RFM"
            final_metrics = rfm_metrics
        else:
            winning_model = "LRFM"
            final_metrics = lrfm_metrics

        return {
            "cleaning_report": report,
            "preprocessing": {
                "input_transaction_count": input_transaction_count,
                "valid_transaction_count": valid_transaction_count,
                "unique_transaction_count": len(cleaned_records),
                "customer_count": len(X_rfm),
                "feature_preview": feature_preview,
            },
            "winning_model": winning_model,
            "winning_k": final_metrics["optimal_k"],
            "winning_silhouette_score": final_metrics["silhouette_score"],
            "centroids_raw": final_metrics["centroids_raw"],
            "data_min": final_metrics["data_min"],
            "data_max": final_metrics["data_max"],
            "rfm_details": rfm_metrics,
            "lrfm_details": lrfm_metrics,
        }