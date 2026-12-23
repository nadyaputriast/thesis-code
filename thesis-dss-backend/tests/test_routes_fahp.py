"""FAHP route contracts (app/api/routes_fahp.py)."""

import pytest

from app.db import metadata_repo
from app.db.session_store import session_store


def _flat_request(n_criteria=2, labels=None, comparisons=None):
    return {
        "n_criteria": n_criteria,
        "criteria_labels": labels,
        "comparisons": comparisons
        or [{"i": 0, "j": 1, "intensity": 3, "preferred": "i"}],
    }


# --------------------------------------------------------------- flat calc

def test_flat_calculate_caches_and_returns_weighted_criteria(client, session_id):
    response = client.post(
        "/api/fahp/calculate",
        params={"session_id": session_id},
        json=_flat_request(labels=["A", "B"]),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["is_consistent"] is True
    assert body["optimization_converged"] is True
    assert [entry["label"] for entry in body["weights"]] == ["A", "B"]
    assert sum(entry["normalized"] for entry in body["weights"]) == pytest.approx(
        1.0, abs=1e-6
    )
    assert session_store.get(session_id, "fahp_result") == body
    # The flat result must not masquerade as the hierarchy result VIKOR reads.
    assert session_store.get(session_id, "fahp_hierarchical_result") is None


def test_flat_calculate_rejects_an_inconsistent_matrix(client, session_id):
    comparisons = [
        {"i": 0, "j": 1, "intensity": 9, "preferred": "i"},
        {"i": 0, "j": 2, "intensity": 9, "preferred": "j"},
        {"i": 1, "j": 2, "intensity": 9, "preferred": "i"},
    ]

    response = client.post(
        "/api/fahp/calculate",
        params={"session_id": session_id},
        json=_flat_request(n_criteria=3, labels=["A", "B", "C"], comparisons=comparisons),
    )

    assert response.status_code == 400
    assert response.json()["code"] == "inconsistent_matrix"
    assert "inconsistent" in response.json()["detail"].lower()
    assert session_store.get(session_id, "fahp_result") is None


def test_flat_calculate_validates_the_comparison_set_before_the_route(client, session_id):
    # Missing one of the three pairs for n=3 is a schema problem, not a
    # solver problem: Pydantic must reject it with 422.
    response = client.post(
        "/api/fahp/calculate",
        params={"session_id": session_id},
        json={
            "n_criteria": 3,
            "comparisons": [{"i": 0, "j": 1, "intensity": 2}],
        },
    )
    assert response.status_code == 422


def test_flat_calculate_requires_a_live_session(client):
    response = client.post(
        "/api/fahp/calculate",
        params={"session_id": "gone"},
        json=_flat_request(),
    )
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


def test_flat_calculate_hides_another_companys_session(client, session_id):
    other = session_store.create_session(company_id=2)
    response = client.post(
        "/api/fahp/calculate",
        params={"session_id": other},
        json=_flat_request(),
    )
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


# ---------------------------------------------------------- hierarchy calc

def test_flat_calculate_invalidates_stale_vikor_caches(
    client, sensitivity_session
):
    response = client.post(
        "/api/fahp/calculate",
        params={"session_id": sensitivity_session},
        json=_flat_request(labels=["A", "B"]),
    )

    assert response.status_code == 200, response.text
    assert session_store.get(sensitivity_session, "vikor_result") is None
    assert session_store.get(sensitivity_session, "stability_report:cluster_0") is None
    assert session_store.get(sensitivity_session, "stability_report:cluster_1") is None


def test_default_hierarchy_runs_and_is_cached(client, session_id):
    response = client.post(
        "/api/fahp/calculate-hierarchy", params={"session_id": session_id}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["criteria_labels"] == list(metadata_repo.VIKOR_CRITERIA_LABELS)
    assert set(body["weights_dict"]) == set(metadata_repo.VIKOR_CRITERIA_LABELS)
    assert len(body["vikor_weight_vector"]) == 8
    assert sum(body["vikor_weight_vector"]) == pytest.approx(1.0, abs=1e-6)
    assert set(body["consistency_log"]) == {"root", "Risiko", "Hubungan"}
    assert session_store.get(session_id, "fahp_hierarchical_result") == body


def test_hierarchy_recalculate_invalidates_stale_vikor_caches(
    client, sensitivity_session
):
    response = client.post(
        "/api/fahp/calculate-hierarchy", params={"session_id": sensitivity_session}
    )

    assert response.status_code == 200, response.text
    assert session_store.get(sensitivity_session, "fahp_hierarchical_result")
    assert session_store.get(sensitivity_session, "vikor_result") is None
    assert session_store.get(sensitivity_session, "stability_report:cluster_0") is None
    assert session_store.get(sensitivity_session, "stability_report:cluster_1") is None


def test_custom_hierarchy_uses_the_supplied_leaf_labels(client, session_id):
    root = {
        "label": "root",
        "children": [{"label": "A"}, {"label": "B"}],
        "comparisons": [{"i": 0, "j": 1, "intensity": 3}],
    }

    response = client.post(
        "/api/fahp/calculate-hierarchy",
        params={"session_id": session_id},
        json=root,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["criteria_labels"] == ["A", "B"]
    assert body["weights_dict"]["A"] > body["weights_dict"]["B"]
    assert sum(body["vikor_weight_vector"]) == pytest.approx(1.0, abs=1e-6)


def test_hierarchy_rejects_duplicate_labels(client, session_id):
    root = {
        "label": "root",
        "children": [{"label": "A"}, {"label": "A"}],
        "comparisons": [{"i": 0, "j": 1, "intensity": 2}],
    }

    response = client.post(
        "/api/fahp/calculate-hierarchy",
        params={"session_id": session_id},
        json=root,
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_hierarchy"
    assert "Duplicate criterion labels: A" in response.json()["detail"]
    assert session_store.get(session_id, "fahp_hierarchical_result") is None


def test_hierarchy_rejects_a_blank_label(client, session_id):
    root = {
        "label": "root",
        "children": [{"label": "A"}, {"label": "   "}],
        "comparisons": [{"i": 0, "j": 1, "intensity": 2}],
    }

    response = client.post(
        "/api/fahp/calculate-hierarchy",
        params={"session_id": session_id},
        json=root,
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_hierarchy"
    assert "non-empty label" in response.json()["detail"]


def test_hierarchy_rejects_a_leaf_root_with_a_route_level_400(client, session_id):
    response = client.post(
        "/api/fahp/calculate-hierarchy",
        params={"session_id": session_id},
        json={"label": "root"},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_hierarchy"
    assert "at least two child criteria" in response.json()["detail"]


def test_hierarchy_rejects_a_single_child_at_schema_level(client, session_id):
    root = {
        "label": "root",
        "children": [{"label": "A"}],
        "comparisons": [],
    }

    response = client.post(
        "/api/fahp/calculate-hierarchy",
        params={"session_id": session_id},
        json=root,
    )

    # CriteriaNode itself enforces "one child is not a hierarchy level".
    assert response.status_code == 422


def test_hierarchy_requires_a_live_session(client):
    response = client.post(
        "/api/fahp/calculate-hierarchy", params={"session_id": "gone"}
    )
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


# ---------------------------------------------------------------- GET result

def test_get_result_returns_the_cached_hierarchy(client, session_id, fahp_result):
    session_store.set(session_id, "fahp_hierarchical_result", fahp_result)

    response = client.get(
        "/api/fahp/result", params={"session_id": session_id}
    )

    assert response.status_code == 200
    assert response.json() == fahp_result


def test_get_result_is_404_before_the_hierarchy_runs(client, session_id):
    response = client.get(
        "/api/fahp/result", params={"session_id": session_id}
    )

    assert response.status_code == 404
    assert response.json()["code"] == "result_not_ready"
    assert "calculate-hierarchy" in response.json()["detail"]


def test_get_result_requires_a_live_session(client):
    response = client.get("/api/fahp/result", params={"session_id": "gone"})
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"
