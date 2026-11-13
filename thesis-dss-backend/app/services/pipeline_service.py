"""
Headless entry point for the FAHP -> VIKOR half of the pipeline.

Why this exists
---------------
The HTTP routes (routes_fahp.py, routes_vikor.py) are the only place that
used to know how to wire the pieces together: take the cached clustering
result, take the FAHP leaf weights, pick the target vectors that match the
winning feature set, then call VikorService. A Colab notebook cannot call a
route function directly (it needs auth + a live session), so it would have
had to re-implement that wiring -- and a second copy of the wiring drifts.

PipelineService is that wiring, callable without HTTP. Colab, scripts and
tests call it; tests/test_pipeline_parity.py asserts it returns the SAME
numbers as POST /api/vikor/calculate, so any drift fails CI instead of
silently producing two different "truths".

It only orchestrates. All mathematics stays in app/core/ (from scratch).
"""

from typing import Any, Dict, Optional

import numpy as np

from app.db import metadata_repo
from app.db.session_store import session_store
from app.services.fahp_service import FAHPService
from app.services.vikor_service import VikorService


def _arr(value) -> np.ndarray:
    return np.asarray(value, dtype=float)


class PipelineService:
    @staticmethod
    def run_fahp(session_id: str, hierarchy_root: Optional[dict] = None) -> dict:
        """
        Hierarchical Fuzzy AHP (Modified Fuzzy LLSM via the from-scratch
        SLSQP solver). Defaults to the hierarchy in metadata_repo.py.
        Caches the result under the same session key the API uses.
        """
        result = FAHPService.run_full_pipeline(hierarchy_root)
        session_store.set(session_id, "fahp_hierarchical_result", result)
        return result

    @staticmethod
    def run_vikor(
        session_id: str,
        clustering_result: Optional[Dict[str, Any]] = None,
        fahp_result: Optional[Dict[str, Any]] = None,
        decision_matrix=None,
        criteria_types=None,
        target_vectors=None,
        alternative_labels=None,
    ) -> dict:
        """
        Modified VIKOR per cluster + 121-scenario sensitivity sweep.

        clustering_result / fahp_result default to what is cached in the
        session. Every other argument defaults to the literature values in
        metadata_repo.py, exactly like POST /api/vikor/calculate with an
        empty body.
        """
        clustering_result = clustering_result or session_store.get(
            session_id, "clustering_result"
        )
        if not clustering_result:
            raise ValueError(
                "No clustering result for this session. Run clustering first "
                "and store it with session_store.set(session_id, "
                "'clustering_result', ...)."
            )
        fahp_result = fahp_result or session_store.get(
            session_id, "fahp_hierarchical_result"
        )
        if not fahp_result:
            raise ValueError("No FAHP result for this session. Run run_fahp() first.")

        winning_model = clustering_result["winning_model"]
        centroids_raw = _arr(clustering_result["centroids_raw"])
        data_min = _arr(clustering_result["data_min"])
        data_max = _arr(clustering_result["data_max"])
        n_features = centroids_raw.shape[1]
        if data_min.shape != (n_features,) or data_max.shape != (n_features,):
            raise ValueError(
                f"data_min/data_max shapes {data_min.shape}/{data_max.shape} do "
                f"not match {winning_model} centroids with {n_features} features."
            )

        data_distribution_raw = clustering_result.get("data_distribution")
        if not isinstance(data_distribution_raw, (list, tuple)):
            raise ValueError(
                "Clustering result is missing data_distribution. Re-run "
                "clustering with the current backend version."
            )
        data_distribution = [
            _arr(arr).ravel() for arr in data_distribution_raw
        ]
        if len(data_distribution) != n_features:
            raise ValueError(
                f"data_distribution has {len(data_distribution)} feature arrays "
                f"but the {winning_model} centroids have {n_features} features."
            )
        for j, ref in enumerate(data_distribution):
            if ref.size == 0:
                raise ValueError(
                    f"data_distribution[{j}] is empty; percentile-rank "
                    f"normalization needs at least one reference value."
                )
            if not np.all(np.isfinite(ref)):
                raise ValueError(
                    f"data_distribution[{j}] contains NaN or Inf. Re-run "
                    f"clustering."
                )

        expected_labels = list(metadata_repo.VIKOR_CRITERIA_LABELS)
        labels = list(fahp_result.get("criteria_labels") or [])
        weights = _arr(fahp_result["vikor_weight_vector"])
        if decision_matrix is None and labels != expected_labels:
            raise ValueError(
                f"FAHP leaf order {labels} != default decision-matrix column "
                f"order {expected_labels}; weights would hit the wrong columns."
            )
        if weights.ndim != 1 or np.any(weights < 0) or not np.isclose(
            weights.sum(), 1.0, atol=1e-4
        ):
            raise ValueError(
                f"FAHP weights must be non-negative and sum to 1, got sum "
                f"{weights.sum():.6f}."
            )

        dm = _arr(
            metadata_repo.VIKOR_DECISION_MATRIX
            if decision_matrix is None
            else decision_matrix
        )
        m = dm.shape[0]
        if dm.min() < 1.0 or dm.max() > m:
            raise ValueError(
                f"decision_matrix must be RANK scale 1..{m}; got range "
                f"[{dm.min():g}, {dm.max():g}]."
            )
        types = list(
            metadata_repo.VIKOR_CRITERIA_TYPES if criteria_types is None else criteria_types
        )
        tv = _arr(
            metadata_repo.get_target_vectors_matrix(winning_model)
            if target_vectors is None
            else target_vectors
        )
        alts = list(
            metadata_repo.VIKOR_STRATEGY_LABELS
            if alternative_labels is None
            else alternative_labels
        )
        if dm.shape[1] != weights.size or len(types) != weights.size:
            raise ValueError("decision_matrix / criteria_types / weights size mismatch.")
        if tv.shape != (m, n_features):
            raise ValueError(
                f"target_vectors shape {tv.shape} != ({m}, {n_features}) for {winning_model}."
            )
        if len(alts) != m:
            raise ValueError("alternative_labels length != number of alternatives.")

        result = VikorService.execute_pipeline(
            session_id=session_id,
            decision_matrix=dm,
            weights=weights,
            criteria_types=types,
            centroids_raw=centroids_raw,
            target_vectors=tv,
            data_min=data_min,
            data_max=data_max,
            data_distribution=data_distribution,
            alternative_labels=alts,
        )
        session_store.set(session_id, "vikor_result", result)
        return result

    @staticmethod
    def run_fahp_vikor(session_id: str, clustering_result: Optional[dict] = None) -> dict:
        """Convenience: FAHP then VIKOR. Returns both results."""
        fahp = PipelineService.run_fahp(session_id)
        vikor = PipelineService.run_vikor(
            session_id, clustering_result=clustering_result, fahp_result=fahp
        )
        return {"fahp": fahp, "vikor": vikor}
