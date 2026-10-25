import numpy as np

from app.core.vikor.sensitivity_metric import evaluate_stability, find_scenario
from app.core.vikor.euclidean_distance import compute_normalized_euclidean
from app.core.clustering.normalization import min_max_normalize
from app.db.session_store import session_store

class VikorService:
    @staticmethod
    def execute_pipeline(
        session_id: str,
        decision_matrix: np.ndarray,
        weights: np.ndarray,
        criteria_types: list,
        centroids_raw: np.ndarray,
        target_vectors: np.ndarray,
        data_min: np.ndarray,
        data_max: np.ndarray,
        alternative_labels: list = None,
    ) -> dict:
        """
        Orchestrates the Modified VIKOR pipeline per cluster and runs the
        121-scenario sensitivity analysis.

        Only ONE modified_vikor() sweep runs per cluster now (the 121
        scenarios inside evaluate_stability). The "recommended" ranking
        at v=0.5, beta=0.5 is pulled from that same sweep via
        find_scenario() instead of triggering a second, duplicate
        modified_vikor() call.
        """
        # 1. Normalize the raw centroids to [0, 1] using the global population min/max
        # (Strictly specified in the proposal to maintain absolute proportions relative to the whole dataset)
        centroids_norm, _, _ = min_max_normalize(centroids_raw, data_min, data_max)

        num_clusters = centroids_norm.shape[0]
        cluster_results = []

        # 2. Iterate through each cluster to generate specific, personalized strategy rankings
        for c_idx in range(num_clusters):
            current_centroid = centroids_norm[c_idx]

            # Calculate normalized Euclidean distance between strategies and this specific cluster
            cluster_distances = compute_normalized_euclidean(target_vectors, current_centroid)

            # 3. Run the 121-scenario sensitivity sweep (v and beta from 0.0 to 1.0).
            #    This ALREADY includes the v=0.5, beta=0.5 "recommended" scenario,
            #    so no separate modified_vikor() call is needed for it.
            stability_report = evaluate_stability(
                data=decision_matrix,
                weights=weights,
                criteria_types=criteria_types,
                cluster_distances=cluster_distances
            )

            # 4. Cache the full 121-scenario sweep in the session so
            #    SensitivityService can reuse it for the /sensitivity
            #    dashboard without recomputing all 121 modified_vikor() calls.
            session_store.set(session_id, f"stability_report:cluster_{c_idx}", stability_report)

            # 5. Pull the recommended scenario (v=0.5, beta=0.5) out of the sweep
            #    instead of re-running modified_vikor().
            base_result = find_scenario(stability_report, v=0.5, beta=0.5)

            cluster_results.append({
                "cluster_index": int(c_idx),
                "centroid_norm": current_centroid.tolist(),
                "strategy_distances": cluster_distances.tolist(),
                "recommended_ranking": [
                    {
                        **item,
                        "alternative_label": (
                            alternative_labels[item["alternative_index"]]
                            if alternative_labels and item["alternative_index"] < len(alternative_labels)
                            else None
                        ),
                    }
                    for item in base_result["ranking"]
                ],
                "valid_compromise_solutions": base_result["compromise_solutions"],
                "sensitivity_analysis": {
                    "trs_full_percent": stability_report["trs_full_percent"],
                    "trs_unique_percent": stability_report["trs_unique_percent"],
                    # TRS is measured against the base VIKOR ranking at
                    # (v=0.5, beta=0.0), NOT against the beta=0.5 result above.
                    # Expose the baseline so the UI cannot imply otherwise.
                    "baseline_v": float(stability_report["baseline_v"]),
                    "baseline_beta": float(stability_report["baseline_beta"]),
                    # "scenarios": stability_report["scenarios"] # Uncomment if you need the full 121 raw dumps
                }
            })

        return {
            "status": "success",
            "total_clusters": num_clusters,
            "cluster_evaluations": cluster_results
        }