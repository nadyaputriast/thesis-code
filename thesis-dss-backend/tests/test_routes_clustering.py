"""Clustering route contracts (app/api/routes_clustering.py)."""

import pytest

from app.config import settings
from app.db.session_store import session_store


@pytest.fixture()
def fast_clustering(monkeypatch):
    monkeypatch.setattr(settings, "CLUSTERING_K_MIN", 2)
    monkeypatch.setattr(settings, "CLUSTERING_K_MAX", 4)
    monkeypatch.setattr(settings, "CLUSTERING_N_INIT", 1)
    monkeypatch.setattr(settings, "SILHOUETTE_SAMPLE_SIZE", 0)


def _seed_upload(session_id, records):
    session_store.set(session_id, "raw_records", records)
    session_store.set(
        session_id,
        "field_mapping",
        {
            "customer_id_field": "Customer ID",
            "date_field": "Transaction Date",
            "amount_field": "Transaction Amount",
            "transaction_id_field": "Transaction ID",
            "date_format": None,
        },
    )


def test_compare_requires_a_live_session(client):
    response = client.post(
        "/api/clustering/compare", params={"session_id": "gone"}
    )
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


def test_compare_rejects_a_session_without_uploaded_data(client, session_id):
    response = client.post(
        "/api/clustering/compare", params={"session_id": session_id}
    )

    assert response.status_code == 400
    assert response.json()["code"] == "upload_missing"
    assert "Upload a transaction file" in response.json()["detail"]


def test_compare_serialises_arrays_and_caches_the_result(
    client, session_id, make_records, fast_clustering
):
    _seed_upload(session_id, make_records(40, seed=5))

    response = client.post(
        "/api/clustering/compare", params={"session_id": session_id}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success"
    assert body["winning_model"] in {"RFM", "LRFM"}
    assert body["winning_k"] == len(body["centroids_raw"])
    assert len(body["data_min"]) == len(body["data_max"])
    assert len(body["data_min"]) == len(body["centroids_raw"][0])
    assert "data_distribution" not in body
    assert body["rfm_details"]["optimal_k"] >= 2
    assert body["lrfm_details"]["optimal_k"] >= 2
    # A JSON round-trip proves no numpy object leaked into the response.
    assert all(isinstance(value, float) for value in body["centroids_raw"][0])
    cached = session_store.get(session_id, "clustering_result")
    assert cached["winning_model"] == body["winning_model"]
    assert cached["winning_k"] == body["winning_k"]
    assert cached["centroids_raw"] == body["centroids_raw"]


def test_compare_wraps_structural_data_errors_as_a_400(
    client, session_id, fast_clustering
):
    _seed_upload(
        session_id,
        [
            {
                "Transaction ID": "T1",
                "Customer ID": "C1",
                "Transaction Date": "2025-01-01",
                "Transaction Amount": 10.0,
            }
        ],
    )

    response = client.post(
        "/api/clustering/compare", params={"session_id": session_id}
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_data"
    assert session_store.get(session_id, "clustering_result") is None


def test_get_result_returns_the_cached_payload(client, session_id, clustering_result):
    session_store.set(session_id, "clustering_result", clustering_result)

    response = client.get(
        "/api/clustering/result", params={"session_id": session_id}
    )

    assert response.status_code == 200
    assert response.json() == clustering_result


def test_get_result_is_404_before_the_comparison_runs(client, session_id):
    response = client.get(
        "/api/clustering/result", params={"session_id": session_id}
    )

    assert response.status_code == 404
    assert response.json()["code"] == "result_not_ready"
    assert "clustering comparison" in response.json()["detail"]


def test_get_result_requires_a_live_session(client):
    response = client.get("/api/clustering/result", params={"session_id": "gone"})
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"
