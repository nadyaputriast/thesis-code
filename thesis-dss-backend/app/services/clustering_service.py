import numpy as np

from app.core.preprocessing.feature_extraction import extract_rfm, extract_lrfm
from app.core.preprocessing.data_cleaning import removed_invalid_records, cap_outlier_iqr_matrix
from app.core.clustering.normalization import z_score_normalize, z_score_inverse_transform
from app.core.clustering.elbow_method import run_elbow_search, detect_elbow_point
from app.core.clustering.silhouette_score import silhouette_score

CLUSTERING_RANDOM_STATE = 42

class ClusteringService:
    @staticmethod
    def _evaluate_feature_set(X_raw: np.ndarray) -> dict:
        """
        Runs the full preprocessing, clustering, and evaluation pipeline for a single feature matrix.
        """
        if X_raw.shape[0] < 10:
            raise ValueError("Insufficient data to perform meaningful clustering.")

        # Log-plus-one transform to normalize skewed financial data
        X_log = np.log1p(X_raw)
        
        # 1. IQR Capping to handle highly skewed variables (e.g., Monetary anomalies)
        X_capped, lower_b, upper_b = cap_outlier_iqr_matrix(X_log, k=1.5)
        
        # 2. Z-Score Normalization
        X_norm, mean_vals, std_vals = z_score_normalize(X_capped)
        
        # 3. K-Means++ Search across the specified range (k=3 to 10)
        elbow_results = run_elbow_search(X_norm, k_min=3, k_max=10, n_init=10, random_state=CLUSTERING_RANDOM_STATE)
        
        k_values = np.array([r["k"] for r in elbow_results])
        wcss_values = np.array([r["wcss"] for r in elbow_results])
        
        # 4. Detect the optimal k dynamically using the geometric point-to-chord method
        optimal_k = detect_elbow_point(k_values, wcss_values)
        
        # 5. Extract the best model at the optimal k and calculate its Silhouette Score
        optimal_model = next(r for r in elbow_results if r["k"] == optimal_k)
        sil_score = silhouette_score(X_norm, optimal_model["labels"])
        
        # 6. Inverse transform the normalized centroids back to their raw business scales 
        # (Needed later for the VIKOR Euclidean distance matching)
        centroids_log = z_score_inverse_transform(optimal_model["centroids"], mean_vals, std_vals)
        centroids_raw = np.expm1(centroids_log)
        
        data_min = np.min(X_raw, axis=0)
        data_max = np.max(X_raw, axis=0)
        
        return {
            "optimal_k": optimal_k,
            "silhouette_score": sil_score,
            "wcss": optimal_model["wcss"],
            "centroids_raw": centroids_raw,
            "labels": optimal_model["labels"],
            "data_min": data_min,
            "data_max": data_max
        }

    @staticmethod
    def execute_pipeline(records: list, customer_id_field: str, date_field: str, amount_field: str) -> dict:
        """
        Orchestrates the RFM vs. LRFM competition and returns the winning segmentation model.
        """
        # 1. Strip out missing or completely invalid rows before feature extraction
        cleaned_records, report = removed_invalid_records(
            records, 
            required_fields=[customer_id_field, date_field, amount_field],
            numeric_fields=[amount_field],
            positive_fields=[amount_field] 
        )
        
        if not cleaned_records:
            raise ValueError("No valid records remain after cleaning.")
            
        # 2. Extract both feature sets in parallel
        X_rfm, _ = extract_rfm(cleaned_records, customer_id_field, date_field, amount_field)
        X_lrfm, _ = extract_lrfm(cleaned_records, customer_id_field, date_field, amount_field)
        
        # 3. Run the evaluation pipeline for both models
        rfm_metrics = ClusteringService._evaluate_feature_set(X_rfm)
        lrfm_metrics = ClusteringService._evaluate_feature_set(X_lrfm)
        
        # 4. Compare Silhouette Scores to determine the optimal feature representation
        if rfm_metrics["silhouette_score"] > lrfm_metrics["silhouette_score"]:
            winning_model = "RFM"
            final_metrics = rfm_metrics
        else:
            winning_model = "LRFM"
            final_metrics = lrfm_metrics
            
        return {
            "cleaning_report": report,
            "winning_model": winning_model,
            "winning_k": final_metrics["optimal_k"],
            "winning_silhouette_score": final_metrics["silhouette_score"],
            "centroids_raw": final_metrics["centroids_raw"],
            "data_min": final_metrics["data_min"],
            "data_max": final_metrics["data_max"],
            "rfm_details": rfm_metrics,
            "lrfm_details": lrfm_metrics
        }