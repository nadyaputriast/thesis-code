"""Clustering route contracts (app/api/routes_clustering.py)."""

import time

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


def _wait_for_job(client, session_id, job_id, timeout=30.0):
    """Poll like the browser does until the background worker settles."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        response = client.get(
            f"/api/clustering/status/{job_id}",
            params={"session_id": session_id},
        )
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in {"completed", "failed"}:
            return last
        time.sleep(0.02)
    pytest.fail(f"Clustering job did not finish within {timeout}s: {last}")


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


def test_compare_returns_a_job_then_the_completed_legacy_payload(
    client, session_id, make_records, fast_clustering
):
    _seed_upload(session_id, make_records(40, seed=5))

    start = client.post(
        "/api/clustering/compare", params={"session_id": session_id}
    )

    assert start.status_code == 200, start.text
    started = start.json()
    assert started["job_id"]
    assert started["session_id"] == session_id
    assert started["status"] in {"pending", "running"}
    assert "result" not in started

    status = _wait_for_job(client, session_id, started["job_id"])

    assert status["status"] == "completed"
    assert status["progress_percent"] == 100
    assert status["error"] is None

    body = status["result"]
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

    # GET /result still serves the exact same cached payload.
    fetched = client.get(
        "/api/clustering/result", params={"session_id": session_id}
    )
    assert fetched.status_code == 200
    assert fetched.json() == body


def test_compare_invalidates_downstream_vikor_cache(
    client, sensitivity_session, make_records, fast_clustering
):
    session_store.set(sensitivity_session, "raw_records", make_records(40, seed=5))
    session_store.set(
        sensitivity_session,
        "field_mapping",
        {
            "customer_id_field": "Customer ID",
            "date_field": "Transaction Date",
            "amount_field": "Transaction Amount",
            "transaction_id_field": "Transaction ID",
            "date_format": None,
        },
    )

    start = client.post(
        "/api/clustering/compare", params={"session_id": sensitivity_session}
    )
    assert start.status_code == 200, start.text
    status = _wait_for_job(client, sensitivity_session, start.json()["job_id"])
    assert status["status"] == "completed", status

    assert session_store.get(sensitivity_session, "vikor_result") is None
    assert session_store.get(sensitivity_session, "stability_report:cluster_0") is None
    assert session_store.get(sensitivity_session, "stability_report:cluster_1") is None


def test_compare_reports_structural_errors_in_the_job(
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

    start = client.post(
        "/api/clustering/compare", params={"session_id": session_id}
    )
    assert start.status_code == 200, start.text
    job_id = start.json()["job_id"]

    status = _wait_for_job(client, session_id, job_id)

    assert status["status"] == "failed"
    assert status["error"]
    assert "customers" in status["error"]
    assert session_store.get(session_id, "clustering_result") is None


def test_active_requires_a_live_session(client):
    response = client.get(
        "/api/clustering/active",
        params={"session_id": "gone"},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


def test_active_returns_the_running_job_without_a_job_id(client, session_id):
    from app.db.clustering_job_store import clustering_job_store

    snapshot, created = clustering_job_store.start(session_id, company_id=1)
    assert created is True

    response = client.get(
        "/api/clustering/active",
        params={"session_id": session_id},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["job_id"] == snapshot["job_id"]
    assert body["session_id"] == session_id
    assert body["status"] in {"pending", "running"}
    assert 0 <= body["progress_percent"] <= 100


def test_active_is_404_when_no_job_is_running(client, session_id):
    response = client.get(
        "/api/clustering/active",
        params={"session_id": session_id},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "no_active_job"


def test_active_does_not_return_a_completed_job(client, session_id):
    from app.db.clustering_job_store import clustering_job_store

    snapshot, _ = clustering_job_store.start(session_id, company_id=1)
    clustering_job_store.complete(snapshot["job_id"], {})

    response = client.get(
        "/api/clustering/active",
        params={"session_id": session_id},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "no_active_job"


def test_active_is_scoped_to_the_authenticated_company(client, session_id):
    from app.db.clustering_job_store import clustering_job_store

    clustering_job_store.start(session_id, company_id=2)

    response = client.get(
        "/api/clustering/active",
        params={"session_id": session_id},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "no_active_job"


def test_status_rejects_an_unknown_job(client, session_id):
    response = client.get(
        "/api/clustering/status/does-not-exist",
        params={"session_id": session_id},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "job_not_found"


def test_status_rejects_a_job_from_another_session(client, session_id, make_records):
    from app.db.clustering_job_store import clustering_job_store

    snapshot, _ = clustering_job_store.start(session_id, company_id=1)

    response = client.get(
        f"/api/clustering/status/{snapshot['job_id']}",
        params={"session_id": "another-session"},
    )

    # The other session does not exist, so access fails before the job lookup.
    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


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
