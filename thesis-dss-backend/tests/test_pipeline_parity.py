"""
PipelineService (used by Colab) must return exactly what the HTTP routes
return. If this fails, the notebook and the deployed API have drifted.

Run:  pytest tests/test_pipeline_parity.py -v
"""
import os

os.environ.setdefault("JWT_SECRET_KEY", "test-secret-" + "x" * 40)
os.environ.setdefault("ENVIRONMENT", "development")

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.dependencies.auth import get_current_user
from app.db.session_store import session_store
from app.services.clustering_service import ClusteringService
from app.services.pipeline_service import PipelineService

COMPANY_ID = 1


def _synthetic_records(n_customers=300, seed=7):
    rng = np.random.default_rng(seed)
    records, tx = [], 0
    for c in range(n_customers):
        n_tx = int(rng.integers(1, 25))
        base = rng.uniform(20, 400)
        for _ in range(n_tx):
            tx += 1
            day = int(rng.integers(0, 360))
            records.append({
                "Transaction ID": f"T{tx}",
                "Customer ID": f"C{c}",
                "Transaction Date": f"2025-{1 + day // 30:02d}-{1 + day % 28:02d}",
                "Transaction Amount": round(float(base * rng.uniform(0.5, 1.5)), 2),
            })
    return records


@pytest.fixture()
def client():
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": 1, "company_id": COMPANY_ID, "company_name": "t", "email": "t@t",
    }
    yield TestClient(app)
    app.dependency_overrides.pop(get_current_user, None)


def _jsonable_clustering(result):
    # same shape routes_clustering.py caches in the session
    return {
        "winning_model": result["winning_model"],
        "centroids_raw": result["centroids_raw"].tolist(),
        "data_min": result["data_min"].tolist(),
        "data_max": result["data_max"].tolist(),
        "data_distribution": [arr.tolist() for arr in result["data_distribution"]],
    }


def test_headless_equals_http(client):
    clustering = ClusteringService.execute_pipeline(
        records=_synthetic_records(),
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field="Transaction ID",
    )
    cached = _jsonable_clustering(clustering)

    # --- headless (what Colab runs) ---
    sid_a = session_store.create_session(COMPANY_ID)
    session_store.set(sid_a, "clustering_result", cached)
    headless = PipelineService.run_fahp_vikor(sid_a)

    # --- HTTP (what the deployed web app / Postman runs) ---
    sid_b = session_store.create_session(COMPANY_ID)
    session_store.set(sid_b, "clustering_result", cached)
    r1 = client.post("/api/fahp/calculate-hierarchy", params={"session_id": sid_b})
    assert r1.status_code == 200, r1.text
    r2 = client.post("/api/vikor/calculate", params={"session_id": sid_b})
    assert r2.status_code == 200, r2.text

    assert r1.json()["vikor_weight_vector"] == pytest.approx(
        headless["fahp"]["vikor_weight_vector"], abs=1e-12
    )
    assert r2.json() == headless["vikor"]
    assert sum(headless["fahp"]["vikor_weight_vector"]) == pytest.approx(1.0, abs=1e-6)
