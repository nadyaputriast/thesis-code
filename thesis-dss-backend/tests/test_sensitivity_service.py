"""Sensitivity heatmap reshaping and cache behaviour (app/services/sensitivity_service.py)."""

import numpy as np
import pytest

from app.db.session_store import session_store
from app.services import sensitivity_service
from app.services.sensitivity_service import SensitivityService


def _report() -> dict:
    return {
        "baseline_v": 0.5,
        "baseline_beta": 0.0,
        "trs_full_percent": 75.0,
        "trs_unique_percent": 70.0,
        "scenarios": [
            {
                "v": 0.0,
                "beta": 0.0,
                "ranking": [0, 1, 2],
                "spearman_rho": 1.0,
                "top_stable": True,
            },
            {
                "v": 0.0,
                "beta": 1.0,
                "ranking": [1, 0, 2],
                "spearman_rho": -1.0,
                "top_stable": False,
            },
            {
                "v": 1.0,
                "beta": 0.0,
                "ranking": [0, 1, 2],
                "spearman_rho": 1.0,
                "top_stable": True,
            },
        ],
    }


def test_format_for_heatmap_pivots_the_flat_scenarios():
    formatted = SensitivityService._format_for_heatmap(_report())

    assert formatted["trs_full_percent"] == 75.0
    assert formatted["trs_unique_percent"] == 70.0
    assert formatted["baseline_v"] == 0.5
    assert formatted["baseline_beta"] == 0.0
    assert formatted["v_values"] == [0.0, 1.0]
    assert formatted["beta_values"] == [0.0, 1.0]
    assert len(formatted["cells"]) == 3
    assert formatted["cells"][1] == {
        "v": 0.0,
        "beta": 1.0,
        "top_rank_alternative": 1,
        "spearman_rho": -1.0,
        "top_stable": False,
    }


def test_cached_report_is_returned_without_recomputing(session_id):
    session_store.set(session_id, "stability_report:cluster_2", _report())

    formatted = SensitivityService.get_sensitivity_report(session_id, 2)

    assert formatted["v_values"] == [0.0, 1.0]
    assert len(formatted["cells"]) == 3


def test_uncached_report_lists_the_missing_inputs(session_id):
    with pytest.raises(ValueError, match="missing") as caught:
        SensitivityService.get_sensitivity_report(session_id, 0)

    message = str(caught.value)
    for name in (
        "decision_matrix",
        "weights",
        "criteria_types",
        "cluster_distances",
    ):
        assert name in message


def test_uncached_report_lists_only_the_missing_inputs(session_id):
    with pytest.raises(ValueError, match="missing") as caught:
        SensitivityService.get_sensitivity_report(
            session_id,
            0,
            decision_matrix=np.eye(3),
            weights=np.full(3, 1 / 3),
        )

    message = str(caught.value)
    assert "criteria_types" in message
    assert "cluster_distances" in message
    assert "decision_matrix" not in message


def test_uncached_report_computes_and_caches(session_id, monkeypatch):
    calls = {"n": 0}

    def fake_evaluate_stability(**kwargs):
        calls["n"] += 1
        return _report()

    monkeypatch.setattr(
        sensitivity_service, "evaluate_stability", fake_evaluate_stability
    )

    data = np.array([[1.0, 2.0], [2.0, 1.0], [1.5, 1.5]])
    weights = np.array([0.5, 0.5])
    types = ["benefit", "cost"]
    distances = np.array([0.1, 0.2, 0.3])

    first = SensitivityService.get_sensitivity_report(
        session_id,
        0,
        decision_matrix=data,
        weights=weights,
        criteria_types=types,
        cluster_distances=distances,
    )
    assert calls["n"] == 1
    assert first["cells"][0]["top_rank_alternative"] == 0

    stored = session_store.get(session_id, "stability_report:cluster_0")
    assert stored is not None

    # Second call is served from the cache the first call populated.
    second = SensitivityService.get_sensitivity_report(
        session_id,
        0,
        decision_matrix=data,
        weights=weights,
        criteria_types=types,
        cluster_distances=distances,
    )
    assert calls["n"] == 1
    assert second == first
