from typing import Sequence

import numpy as np

from app.core.vikor.modified_vikor import modified_vikor
from app.core.vikor.sensitivity_metric import evaluate_stability, find_scenario
from app.core.vikor.euclidean_distance import compute_normalized_euclidean
from app.db.session_store import session_store

# Single source of truth for the headline VIKOR scenario. Route defaults derive
# from these values; the frontend's legacy-cache fallback and sensitivity copy
# must be kept in sync manually (see VikorPage.tsx and SensitivityPage.tsx).
#
# BASE_BETA mirrors the thesis notebook's BETA_DEMO = 0.8, i.e. the scenario its
# chapter tables report. The notebook itself labels that value "hanya untuk
# contoh hitung/tabel, bukan nilai benar" -- it was chosen as the smallest beta
# where the Lost/At-Risk cluster switches strategy, so it is a presentation
# default, not a modelling result. Change it here (and in VikorPage.tsx) if the
# thesis adopts a different headline scenario.
BASE_V = 0.5
BASE_BETA = 0.8

STABILITY_REPORT_PREFIX = "stability_report:cluster_"


def invalidate_vikor_cache(session_id: str) -> None:
    """Drop VIKOR output and every per-cluster sweep for this session.

    Called after an upstream input changes (FAHP weights or clustering
    result). The old ranking and sensitivity heatmaps would otherwise keep
    being served from cache even though they no longer match the inputs.
    """
    session_store.delete(session_id, "vikor_result")
    session_store.delete_prefix(session_id, STABILITY_REPORT_PREFIX)


def _minmax_normalize(
    centroids_raw: np.ndarray,
    data_min: np.ndarray,
    data_max: np.ndarray,
) -> np.ndarray:
    """
    Min-max scale cluster centroids against the customer population.

    This is the thesis notebook's expression, verbatim:

        norm = (centroid - POP_MIN) / (POP_MAX - POP_MIN + 1e-9)

    `POP_MIN`/`POP_MAX` are the population's raw per-feature minimum and
    maximum (not the IQR-capped values -- the notebook computes them from the
    raw RFM/LRFM matrix). The output is in [0, 1], the same scale the target
    vectors use, so `compute_normalized_euclidean` can compare them directly.

    A zero-width range (every customer identical on that feature) would divide
    by the epsilon and explode; such a column carries no positional signal, so
    it is pinned to 0.0. Every real RFM/LRFM feature has a positive range.
    """
    raw = np.asarray(centroids_raw, dtype=float)
    low = np.asarray(data_min, dtype=float).ravel()
    high = np.asarray(data_max, dtype=float).ravel()

    if raw.ndim != 2:
        raise ValueError("centroids_raw must be a 2-D array.")
    if not np.all(np.isfinite(raw)):
        raise ValueError("centroids_raw contains NaN or Inf.")

    n_features = raw.shape[1]
    if low.shape != (n_features,) or high.shape != (n_features,):
        raise ValueError(
            "data_min and data_max must each have one entry per centroid "
            f"feature: expected {n_features}, got {low.shape} and {high.shape}."
        )
    if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
        raise ValueError("data_min/data_max contain NaN or Inf.")
    if np.any(high < low):
        raise ValueError("data_max must be greater than or equal to data_min.")

    span = high - low
    out = np.zeros_like(raw)
    positive = span > 0
    out[:, positive] = (raw[:, positive] - low[positive]) / (
        span[positive] + 1e-9
    )
    return out.clip(0.0, 1.0)  # guard against floating-point overshoot


class VikorService:
    @staticmethod
    def calculate_global(
        decision_matrix: np.ndarray,
        weights: np.ndarray,
        criteria_types: Sequence[str],
        alternative_labels: Sequence[str],
    ) -> dict:
        """
        Pure global VIKOR at the literature baseline: v=BASE_V (0.5), beta=0.

        This is deliberately separate from execute_pipeline(): it does not
        touch clusters, centroids, target vectors, cluster distances, or the
        121-scenario sweep. S_i and R_i are alternative-level and therefore
        identical to the beta=0 baseline used by every cluster's sensitivity
        report; Q_i is Q_base, not Q_modified.

        The caller owns the API-level rank-scale check. This method enforces
        shape, finiteness, criteria-type, label, and weight-normalization
        invariants so it is safe to call from non-HTTP code too.
        """
        data = np.asarray(decision_matrix, dtype=float)
        weight_vector = np.asarray(weights, dtype=float)
        types = list(criteria_types)
        labels = list(alternative_labels)

        if data.ndim != 2 or data.shape[0] < 2:
            raise ValueError(
                "decision_matrix must be a 2-D array with at least two "
                f"alternatives, got shape {data.shape}."
            )
        if data.shape[1] == 0:
            raise ValueError("decision_matrix must have at least one criterion.")
        if not np.all(np.isfinite(data)):
            raise ValueError("decision_matrix contains NaN or Inf.")

        if weight_vector.ndim != 1 or weight_vector.size != data.shape[1]:
            raise ValueError(
                f"weights must be a 1-D vector with {data.shape[1]} entries, "
                f"got shape {weight_vector.shape}."
            )
        if not np.all(np.isfinite(weight_vector)) or np.any(weight_vector < 0.0):
            raise ValueError("weights must be finite and non-negative.")
        weight_sum = float(weight_vector.sum())
        if not np.isclose(weight_sum, 1.0, atol=1e-4):
            raise ValueError(
                f"weights sum to {weight_sum:.6f}, expected 1.0."
            )

        if len(types) != data.shape[1]:
            raise ValueError(
                f"criteria_types has {len(types)} entries but decision_matrix "
                f"has {data.shape[1]} criteria."
            )
        invalid_types = sorted(set(types) - {"benefit", "cost"})
        if invalid_types:
            raise ValueError(
                f"criteria_types contains {invalid_types}; only 'benefit' and "
                "'cost' are allowed."
            )

        if len(labels) != data.shape[0]:
            raise ValueError(
                f"alternative_labels has {len(labels)} entries but "
                f"decision_matrix has {data.shape[0]} alternatives."
            )

        result = modified_vikor(
            data=data,
            weights=weight_vector,
            criteria_types=types,
            v=BASE_V,
            beta=0.0,
            cluster_distances=None,
        )

        rank_by_index = {
            int(item["alternative_index"]): int(item["rank"])
            for item in result["ranking"]
        }
        compromise = {int(idx) for idx in result["compromise_solutions"]}
        q_values = [float(value) for value in result["Q_base"]]

        alternatives = [
            {
                "alternative_index": idx,
                "alternative_label": labels[idx],
                "S": float(result["S"][idx]),
                "R": float(result["R"][idx]),
                "Q": q_values[idx],
                "rank": rank_by_index[idx],
                "is_valid_compromise": idx in compromise,
            }
            for idx in range(data.shape[0])
        ]

        return {
            "v": BASE_V,
            "beta": 0.0,
            "alternatives": alternatives,
            "S": [float(value) for value in result["S"]],
            "R": [float(value) for value in result["R"]],
            "Q": q_values,
            "compromise_solutions": [
                int(idx) for idx in result["compromise_solutions"]
            ],
        }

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
        beta: float = BASE_BETA,
    ) -> dict:
        """
        Orchestrates the Modified VIKOR pipeline per cluster and runs the
        121-scenario sensitivity analysis.

        Step 1 min-max scales the raw centroids against the population's raw
        minimum/maximum, exactly like the thesis notebook:
        `(centroid - POP_MIN) / (POP_MAX - POP_MIN + 1e-9)`. The result is in
        [0, 1], the same scale as the target vectors, so
        `compute_normalized_euclidean` compares them directly.

        `beta` selects which scenario in the 121-scenario sweep becomes the
        headline `recommended_ranking`. It must be on the same 0.1 grid as the
        sweep; `v` remains fixed at BASE_V.
        """
        try:
            beta = float(beta)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "beta must be a multiple of 0.1 in [0.0, 1.0]."
            ) from exc

        if not np.isfinite(beta):
            raise ValueError(
                "beta must be a finite multiple of 0.1 in [0.0, 1.0], "
                f"got {beta}."
            )

        snapped_beta = round(beta, 1)
        if not 0.0 <= beta <= 1.0 or abs(beta - snapped_beta) > 1e-9:
            raise ValueError(
                f"beta must be a multiple of 0.1 in [0.0, 1.0], got {beta}."
            )
        beta = snapped_beta

        # 1. Min-max scale the raw centroids against the population's raw
        #    minimum/maximum, the same transform the notebook applies before
        #    measuring distance to the target vectors.
        centroids_norm = _minmax_normalize(centroids_raw, data_min, data_max)

        num_clusters = centroids_norm.shape[0]
        cluster_results = []
        staged_reports = []

        # 2. Iterate through each cluster to generate specific, personalized
        #    strategy rankings
        for c_idx in range(num_clusters):
            current_centroid = centroids_norm[c_idx]

            # Calculate normalized Euclidean distance between strategies and
            # this specific cluster
            cluster_distances = compute_normalized_euclidean(target_vectors, current_centroid)

            # 3. Run the 121-scenario sensitivity sweep (v and beta from 0.0 to 1.0).
            #    This ALREADY includes the requested (BASE_V, beta) scenario,
            #    so no separate modified_vikor() call is needed for it.
            stability_report = evaluate_stability(
                data=decision_matrix,
                weights=weights,
                criteria_types=criteria_types,
                cluster_distances=cluster_distances
            )

            # Stage the sweep; cache writes happen only after every cluster
            # succeeds (see commit below).
            staged_reports.append((c_idx, stability_report))

            # 4. Pull the requested scenario out of the sweep instead of
            #    re-running modified_vikor().
            base_result = find_scenario(
                stability_report, v=BASE_V, beta=beta
            )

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
                    # (v=0.5, beta=0.0), NOT against recommended_ranking above.
                    # Expose the baseline so the UI cannot imply otherwise.
                    "baseline_v": float(stability_report["baseline_v"]),
                    "baseline_beta": float(stability_report["baseline_beta"]),
                    # "scenarios": stability_report["scenarios"] # Uncomment if you need the full 121 raw dumps
                }
            })

        # 5. Commit the sweeps only after the loop completed. Clearing the
        #    prefix first also removes reports left over from a previous run
        #    with more clusters (e.g. the user re-clustered with a smaller k).
        session_store.delete_prefix(session_id, STABILITY_REPORT_PREFIX)
        for c_idx, stability_report in staged_reports:
            session_store.set(
                session_id,
                f"{STABILITY_REPORT_PREFIX}{c_idx}",
                stability_report,
            )

        return {
            "status": "success",
            # Record the base scenario explicitly. The frontend labels the
            # ranking with these values instead of hardcoding them, so a
            # future modeling change cannot silently mislabel cached results.
            "v": BASE_V,
            "beta": beta,
            "total_clusters": num_clusters,
            "cluster_evaluations": cluster_results
        }
