"""
Global VIKOR endpoint contract.

Global VIKOR is intentionally not the cluster-aware modified VIKOR path:
  - v is fixed at 0.5;
  - beta is always 0.0 (no cluster distance);
  - the response is S_i, R_i, Q_i for the literature decision matrix;
  - no upload, clustering, target vectors, or 121-scenario sweep is required.

Run:  pytest tests/test_vikor_global.py -v
"""
import os

os.environ.setdefault("JWT_SECRET_KEY", "test-secret-" + "x" * 40)
os.environ.setdefault("ENVIRONMENT", "development")

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.vikor.modified_vikor import modified_vikor
from app.db import metadata_repo
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user
from app.main import app

COMPANY_ID = 1


@pytest.fixture()
def client():
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": 1,
        "company_id": COMPANY_ID,
        "company_name": "test",
        "email": "test@test",
    }
    yield TestClient(app)
    app.dependency_overrides.pop(get_current_user, None)


def _expected_s_r_q(weights):
    return modified_vikor(
        data=np.asarray(metadata_repo.VIKOR_DECISION_MATRIX, dtype=float),
        weights=np.asarray(weights, dtype=float),
        criteria_types=list(metadata_repo.VIKOR_CRITERIA_TYPES),
        v=0.5,
        beta=0.0,
        cluster_distances=None,
    )


def test_global_vikor_returns_pure_s_r_q(client):
    response = client.post("/api/vikor/global")
    assert response.status_code == 200, response.text

    body = response.json()
    assert body["v"] == 0.5
    assert body["beta"] == 0.0
    assert body["criteria_labels"] == list(metadata_repo.VIKOR_CRITERIA_LABELS)
    assert len(body["weights"]) == len(metadata_repo.VIKOR_CRITERIA_LABELS)
    assert sum(body["weights"]) == pytest.approx(1.0, abs=1e-6)

    n_alternatives = len(metadata_repo.VIKOR_STRATEGY_LABELS)
    assert len(body["alternatives"]) == n_alternatives
    assert len(body["S"]) == len(body["R"]) == len(body["Q"]) == n_alternatives
    assert np.all(np.isfinite(body["S"]))
    assert np.all(np.isfinite(body["R"]))
    assert np.all(np.isfinite(body["Q"]))

    expected = _expected_s_r_q(body["weights"])
    assert body["S"] == pytest.approx(expected["S"].tolist(), abs=1e-12)
    assert body["R"] == pytest.approx(expected["R"].tolist(), abs=1e-12)
    assert body["Q"] == pytest.approx(expected["Q_base"].tolist(), abs=1e-12)
    # beta=0 is the pure VIKOR baseline, so the modified index must not move.
    assert body["Q"] == pytest.approx(expected["Q_modified"].tolist(), abs=1e-12)
    assert body["compromise_solutions"] == expected["compromise_solutions"]

    rank_by_index = {
        item["alternative_index"]: item["rank"]
        for item in body["alternatives"]
    }
    expected_rank_order = np.argsort(
        np.asarray(body["Q"], dtype=float), kind="stable"
    ).tolist()
    expected_rank_by_index = {
        alternative_index: rank + 1
        for rank, alternative_index in enumerate(expected_rank_order)
    }
    assert [rank_by_index[idx] for idx in range(n_alternatives)] == [
        expected_rank_by_index[idx] for idx in range(n_alternatives)
    ]

    flagged = {
        item["alternative_index"]
        for item in body["alternatives"]
        if item["is_valid_compromise"]
    }
    assert flagged == set(body["compromise_solutions"])

    for idx, item in enumerate(body["alternatives"]):
        assert item["alternative_index"] == idx
        assert item["alternative_label"] == metadata_repo.VIKOR_STRATEGY_LABELS[idx]
        assert item["S"] == pytest.approx(body["S"][idx], abs=1e-12)
        assert item["R"] == pytest.approx(body["R"][idx], abs=1e-12)
        assert item["Q"] == pytest.approx(body["Q"][idx], abs=1e-12)


def test_global_vikor_uses_cached_session_fahp_weights(client):
    session_id = session_store.create_session(COMPANY_ID)
    try:
        custom_weights = [1.0 / 8.0] * len(metadata_repo.VIKOR_CRITERIA_LABELS)
        session_store.set(
            session_id,
            "fahp_hierarchical_result",
            {
                "criteria_labels": list(metadata_repo.VIKOR_CRITERIA_LABELS),
                "vikor_weight_vector": custom_weights,
            },
        )

        response = client.post(
            "/api/vikor/global", params={"session_id": session_id}
        )
        assert response.status_code == 200, response.text

        body = response.json()
        assert body["weights"] == pytest.approx(custom_weights, abs=1e-12)

        expected = _expected_s_r_q(custom_weights)
        assert body["S"] == pytest.approx(expected["S"].tolist(), abs=1e-12)
        assert body["R"] == pytest.approx(expected["R"].tolist(), abs=1e-12)
        assert body["Q"] == pytest.approx(expected["Q_base"].tolist(), abs=1e-12)
    finally:
        session_store.end_session(session_id)


def test_global_vikor_rejects_foreign_session(client):
    session_id = session_store.create_session(COMPANY_ID + 1)
    try:
        response = client.post(
            "/api/vikor/global", params={"session_id": session_id}
        )
        assert response.status_code == 404
        assert response.json()["code"] == "session_expired"
    finally:
        session_store.end_session(session_id)


def test_global_vikor_rejects_non_default_fahp_order(client):
    session_id = session_store.create_session(COMPANY_ID)
    try:
        session_store.set(
            session_id,
            "fahp_hierarchical_result",
            {
                "criteria_labels": list(reversed(metadata_repo.VIKOR_CRITERIA_LABELS)),
                "vikor_weight_vector": [1.0 / 8.0] * 8,
            },
        )

        response = client.post(
            "/api/vikor/global", params={"session_id": session_id}
        )
        assert response.status_code == 400
        assert response.json()["code"] == "upstream_missing"
    finally:
        session_store.end_session(session_id)


def test_global_vikor_rejects_non_normalized_session_weights(client):
    session_id = session_store.create_session(COMPANY_ID)
    try:
        session_store.set(
            session_id,
            "fahp_hierarchical_result",
            {
                "criteria_labels": list(metadata_repo.VIKOR_CRITERIA_LABELS),
                "vikor_weight_vector": [1.0] * 8,
            },
        )

        response = client.post(
            "/api/vikor/global", params={"session_id": session_id}
        )
        assert response.status_code == 400
        assert response.json()["code"] == "weights_not_normalized"
    finally:
        session_store.end_session(session_id)


def test_global_vikor_requires_auth():
    response = TestClient(app).post("/api/vikor/global")
    assert response.status_code == 401
