"""VIKOR route contracts (app/api/routes_vikor.py)."""

import pytest

from app.db import metadata_repo
from app.db.session_store import session_store


def _post_calculate(client, session_id, **params):
    query = {"session_id": session_id, **params}
    return client.post("/api/vikor/calculate", params=query)


# -------------------------------------------------------------- /calculate

def test_calculate_requires_a_live_session(client):
    response = _post_calculate(client, "gone")
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


def test_calculate_needs_clustering_first(client, session_id):
    response = _post_calculate(client, session_id)

    assert response.status_code == 400
    assert response.json()["code"] == "upstream_missing"
    assert "/api/clustering/compare" in response.json()["detail"]


def test_calculate_needs_fahp_after_clustering(client, session_id, clustering_result):
    session_store.set(session_id, "clustering_result", clustering_result)

    response = _post_calculate(client, session_id)

    assert response.status_code == 400
    assert response.json()["code"] == "upstream_missing"
    assert "calculate-hierarchy" in response.json()["detail"]


def test_calculate_rejects_beta_off_the_sweep_grid(client, seeded_session):
    response = _post_calculate(client, seeded_session, beta=0.25)

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_scenario"
    assert "multiple of 0.1" in response.json()["detail"]


def test_calculate_rejects_a_decision_matrix_outside_rank_scale(
    client, seeded_session
):
    response = client.post(
        "/api/vikor/calculate",
        params={"session_id": seeded_session},
        json={
            "decision_matrix": [
                [0.0] * len(metadata_repo.VIKOR_CRITERIA_LABELS)
                for _ in metadata_repo.VIKOR_STRATEGY_LABELS
            ]
        },
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_scale"
    assert "RANK scale" in response.json()["detail"]


def test_calculate_rejects_invalid_criteria_types(client, seeded_session):
    decision_matrix = [
        list(row) for row in metadata_repo.VIKOR_DECISION_MATRIX
    ]
    response = client.post(
        "/api/vikor/calculate",
        params={"session_id": seeded_session},
        json={
            "decision_matrix": decision_matrix,
            "criteria_types": ["benefit"] * 7 + ["neutral"],
        },
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_input"
    assert "neutral" in response.json()["detail"]


def test_calculate_runs_the_full_pipeline_and_caches_every_scenario(
    client, seeded_session
):
    response = _post_calculate(client, seeded_session, beta=0.3)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["v"] == pytest.approx(0.5)
    assert body["beta"] == pytest.approx(0.3)
    assert body["total_clusters"] == 2
    assert len(body["cluster_evaluations"]) == 2
    for index, evaluation in enumerate(body["cluster_evaluations"]):
        assert evaluation["cluster_index"] == index
        assert len(evaluation["recommended_ranking"]) == 6
        assert len(evaluation["strategy_distances"]) == 6
        assert evaluation["sensitivity_analysis"]["baseline_v"] == pytest.approx(0.5)
        assert evaluation["sensitivity_analysis"]["baseline_beta"] == pytest.approx(0.0)
        assert 0.0 <= evaluation["sensitivity_analysis"]["trs_full_percent"] <= 100.0

    cached = session_store.get(seeded_session, "vikor_result")
    assert cached["total_clusters"] == 2
    report = session_store.get(seeded_session, "stability_report:cluster_0")
    assert len(report["scenarios"]) == 121
    assert "full_result" in report["scenarios"][0]


# -------------------------------------------------------------- GET result

def test_get_result_is_404_before_calculate(client, session_id):
    response = client.get("/api/vikor/result", params={"session_id": session_id})

    assert response.status_code == 404
    assert response.json()["code"] == "result_not_ready"
    assert "/api/vikor/calculate" in response.json()["detail"]


def test_get_result_returns_the_cached_payload(client, full_session, vikor_result):
    response = client.get(
        "/api/vikor/result", params={"session_id": full_session}
    )

    assert response.status_code == 200
    assert response.json() == vikor_result


# ----------------------------------------------------------------- scenario

def test_scenario_requires_a_cached_sweep(client, session_id):
    response = client.get(
        "/api/vikor/scenario",
        params={"session_id": session_id, "cluster_index": 0},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "result_not_ready"


def test_scenario_rejects_off_grid_values(client, sensitivity_session):
    response = client.get(
        "/api/vikor/scenario",
        params={"session_id": sensitivity_session, "cluster_index": 0, "v": 0.25},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_scenario"


def test_scenario_rejects_a_cluster_outside_total_clusters(
    client, sensitivity_session
):
    response = client.get(
        "/api/vikor/scenario",
        params={"session_id": sensitivity_session, "cluster_index": 2},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "cluster_out_of_range"
    assert "total_clusters=2" in response.json()["detail"]


def test_scenario_returns_the_cached_ranking(client, seeded_session):
    calculate = _post_calculate(client, seeded_session, beta=0.3)
    assert calculate.status_code == 200, calculate.text

    response = client.get(
        "/api/vikor/scenario",
        params={
            "session_id": seeded_session,
            "cluster_index": 0,
            "v": 0.5,
            "beta": 0.3,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["ranking"]) == 6
    assert len(body["compromise_solutions"]) >= 1
    assert len(body["S"]) == len(body["R"]) == len(body["Q_modified"]) == 6
    assert all(isinstance(value, float) for value in body["S"])


def test_all_clusters_scenario_requires_vikor(client, session_id):
    response = client.get(
        "/api/vikor/scenario/all", params={"session_id": session_id}
    )

    assert response.status_code == 404
    assert response.json()["code"] == "result_not_ready"


def test_all_clusters_scenario_names_a_missing_sweep(client, full_session):
    response = client.get(
        "/api/vikor/scenario/all", params={"session_id": full_session}
    )

    assert response.status_code == 404
    assert response.json()["code"] == "result_not_ready"
    assert "cluster 0" in response.json()["detail"]


def test_all_clusters_scenario_merges_rankings_with_labels(client, seeded_session):
    calculate = _post_calculate(client, seeded_session, beta=0.3)
    assert calculate.status_code == 200, calculate.text

    response = client.get(
        "/api/vikor/scenario/all",
        params={"session_id": seeded_session, "v": 0.5, "beta": 0.3},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["v"] == pytest.approx(0.5)
    assert body["beta"] == pytest.approx(0.3)
    assert body["total_clusters"] == 2
    assert len(body["cluster_evaluations"]) == 2
    for index, evaluation in enumerate(body["cluster_evaluations"]):
        assert evaluation["cluster_index"] == index
        assert len(evaluation["full_ranking"]) == 6
        assert evaluation["top_1_alternative_label"]
        assert len(evaluation["strategy_distances"]) == 6
