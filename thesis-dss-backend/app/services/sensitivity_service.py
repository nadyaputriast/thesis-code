import numpy as np
from typing import Optional, List

from app.core.vikor.sensitivity_metric import evaluate_stability
from app.db.session_store import session_store  # ASSUMED API -- see note below


class SensitivityService:
    """
    Orchestrates retrieval/computation of the 121-combination (v, beta)
    sensitivity sweep for the /sensitivity dashboard (routes_sensitivity.py).

    ASSUMED session_store.py interface (not yet verified against your
    actual implementation -- adjust the two calls below if your real
    session_store.py uses a different signature):
        session_store.get(session_id: str, key: str) -> Any | None
        session_store.set(session_id: str, key: str, value: Any) -> None
    """

    @staticmethod
    def get_sensitivity_report(
        session_id: str,
        cluster_index: int,
        decision_matrix: Optional[np.ndarray] = None,
        weights: Optional[np.ndarray] = None,
        criteria_types: Optional[List[str]] = None,
        cluster_distances: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Returns the full 121-combination (v, beta) sensitivity sweep for
        one cluster, reshaped for SensitivityHeatmap.tsx.

        Cache-first: if VikorService already computed and stored the
        stability_report for this session + cluster (see vikor_service.py),
        reuse it instead of re-running 121 modified_vikor() calls. Falls
        back to a fresh evaluate_stability() call if nothing is cached --
        this requires decision_matrix / weights / criteria_types /
        cluster_distances to be supplied by the caller in that case.

        Raises
        ------
        ValueError
            If there's no cached report AND insufficient data was
            supplied to compute one fresh. This is intentional -- silently
            returning an empty/default report would hide a real workflow
            error (e.g. the frontend calling /sensitivity before /vikor,
            or after the 30-minute session TTL expired).
        """
        cache_key = f"stability_report:cluster_{cluster_index}"
        cached = session_store.get(session_id, cache_key)

        if cached is not None:
            stability_report = cached
        else:
            missing = [
                name for name, val in [
                    ("decision_matrix", decision_matrix),
                    ("weights", weights),
                    ("criteria_types", criteria_types),
                    ("cluster_distances", cluster_distances),
                ] if val is None
            ]
            if missing:
                raise ValueError(
                    f"No cached sensitivity report found for session={session_id}, "
                    f"cluster={cluster_index}, and cannot recompute -- missing: "
                    f"{missing}. Either call /vikor first for this session, or "
                    f"provide these fields explicitly to recompute standalone."
                )

            stability_report = evaluate_stability(
                data=decision_matrix,
                weights=weights,
                criteria_types=criteria_types,
                cluster_distances=cluster_distances,
            )
            session_store.set(session_id, cache_key, stability_report)

        return SensitivityService._format_for_heatmap(stability_report)

    @staticmethod
    def _format_for_heatmap(stability_report: dict) -> dict:
        """
        Reshapes the flat 121-entry scenario list into a v x beta grid so
        SensitivityHeatmap.tsx can index directly by (v, beta) without
        pivoting a flat list client-side.
        """
        scenarios = stability_report["scenarios"]
        v_values = sorted({s["v"] for s in scenarios})
        beta_values = sorted({s["beta"] for s in scenarios})

        cells = []
        for s in scenarios:
            cells.append({
                "v": s["v"],
                "beta": s["beta"],
                "top_rank_alternative": s["ranking"][0],
                "spearman_rho": s["spearman_rho"],
                "top_stable": s["top_stable"],
            })

        return {
            "trs_full_percent": stability_report["trs_full_percent"],
            "trs_unique_percent": stability_report["trs_unique_percent"],
            "baseline_v": stability_report["baseline_v"],
            "baseline_beta": stability_report["baseline_beta"],
            "v_values": v_values,
            "beta_values": beta_values,
            "cells": cells,
        }