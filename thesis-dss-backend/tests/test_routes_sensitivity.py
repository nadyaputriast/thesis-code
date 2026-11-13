"""Sensitivity route contracts (app/api/routes_sensitivity.py)."""

import pytest

from app.db.session_store import session_store


def test_report_requires_a_live_session(client):
    response = client.get(
        "/api/sensitivity/report",
        params={"session_id": "gone", "cluster_index": 0},
    )
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


def test_report_needs_vikor_first(client, session_id):
    response = client.get(
        "/api/sensitivity/report",
        params={"session_id": session_id, "cluster_index": 0},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "result_not_ready"
    assert "/api/vikor/calculate" in response.json()["detail"]


def test_report_rejects_a_cluster_outside_winning_k(client, full_session):
    response = client.get(
        "/api/sensitivity/report",
        params={"session_id": full_session, "cluster_index": 2},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "cluster_out_of_range"
    assert "winning_k=2" in response.json()["detail"]


def test_report_explains_a_missing_per_cluster_cache(client, full_session):
    response = client.get(
        "/api/sensitivity/report",
        params={"session_id": full_session, "cluster_index": 0},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_input"
    assert "No cached sensitivity report" in response.json()["detail"]


def test_report_reshapes_the_cached_sweep(client, sensitivity_session):
    response = client.get(
        "/api/sensitivity/report",
        params={"session_id": sensitivity_session, "cluster_index": 1},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["baseline_v"] == pytest.approx(0.5)
    assert body["baseline_beta"] == pytest.approx(0.0)
    assert body["trs_full_percent"] == pytest.approx(62.5)
    assert body["v_values"] == pytest.approx([i / 10 for i in range(11)])
    assert body["beta_values"] == pytest.approx([i / 10 for i in range(11)])
    assert len(body["cells"]) == 121
    assert all(0 <= cell["top_rank_alternative"] < 6 for cell in body["cells"])
    # The route must be a pure read of cluster 1, not cluster 0.
    assert session_store.get(sensitivity_session, "stability_report:cluster_1")
