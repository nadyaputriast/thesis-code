"""
Shared pytest fixtures.

Everything here is deliberately side-effect free outside the test process:
the real SQLite file is replaced by a per-test tmp_path, and the in-process
session/staging singletons are cleared between tests so one test cannot make
another pass (or fail) through leaked state.

Environment variables are set BEFORE app.main is imported. app.config raises at
import time when JWT_SECRET_KEY is missing, so this must happen before any
`from app...` import in a test module.
"""

import os

os.environ.setdefault("JWT_SECRET_KEY", "test-secret-" + "x" * 40)
os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("CORS_ORIGINS", "http://localhost:5173")
# Always run the suite on SQLite, even if the developer's .env points at
# Supabase (load_dotenv never overrides a variable that is already set).
os.environ["DATABASE_URL"] = ""

import pytest
import numpy as np
from fastapi.testclient import TestClient

from app.db import analysis_db, user_db
from app.db.clustering_job_store import clustering_job_store
from app.db.session_store import session_store
from app.db.staging_store import staging_store
from app.dependencies.auth import get_current_user
from app.main import app


def _clear_session_store() -> None:
    with session_store._lock:
        session_store._sessions.clear()


def _clear_staging_store() -> None:
    with staging_store._lock:
        staging_store._items.clear()


@pytest.fixture(autouse=True)
def _isolated_in_process_stores():
    """No session/staging/job entry may leak across test boundaries."""
    _clear_session_store()
    _clear_staging_store()
    clustering_job_store.clear()
    yield
    _clear_session_store()
    _clear_staging_store()
    clustering_job_store.clear()


@pytest.fixture()
def db_path(tmp_path, monkeypatch) -> str:
    """Point the SQLite layer at a fresh file and create the schema."""
    path = str(tmp_path / "test-analysis.db")
    monkeypatch.setattr(analysis_db, "DB_PATH", path)
    analysis_db.init_db()
    user_db.init_db()
    return path


@pytest.fixture()
def current_user() -> dict:
    return {
        "user_id": 1,
        "company_id": 1,
        "company_name": "Test Bank",
        "email": "tester@testbank.com",
    }


@pytest.fixture()
def client(db_path, current_user):
    """Authenticated API client. Auth is overridden; no token juggling needed."""
    app.dependency_overrides[get_current_user] = lambda: current_user
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture()
def anon_client(db_path):
    """API client with no dependency override: exercises real auth."""
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture()
def make_records():
    """Deterministic transaction rows: n customers, 1..3 rows each."""
    def _make(n_customers: int = 30, seed: int = 11):
        rng = np.random.default_rng(seed)
        records: list[dict] = []
        tx = 0
        for customer in range(n_customers):
            for _ in range(int(rng.integers(1, 4))):
                tx += 1
                day = int(rng.integers(1, 28))
                month = int(rng.integers(1, 13))
                records.append(
                    {
                        "Transaction ID": f"T{tx}",
                        "Customer ID": f"C{customer}",
                        "Transaction Date": f"2025-{month:02d}-{day:02d}",
                        "Transaction Amount": round(float(rng.uniform(10, 500)), 2),
                    }
                )
        return records
    return _make


@pytest.fixture()
def session_id(current_user):
    sid = session_store.create_session(current_user["company_id"])
    yield sid
    session_store.end_session(sid)


@pytest.fixture()
def clustering_result():
    """Shape-compatible clustering payload (JSON form, as cached by routes)."""
    return {
        "status": "success",
        "cleaning_report": {
            "missing_required": 0,
            "invalid_date": 0,
            "non_numeric": 0,
            "non_positive": 0,
            "duplicates": 0,
            "total_rows": 6,
            "kept_rows": 6,
            "dropped_rows": 0,
            "dedupe_key": "all_columns",
            "transaction_type_filtered": 0,
            "rows_after_transaction_filter": 6,
        },
        "winning_model": "RFM",
        "winning_k": 2,
        "winning_silhouette_score": 0.5,
        "centroids_raw": [[10.0, 2.0, 100.0], [90.0, 8.0, 900.0]],
        "data_min": [10.0, 2.0, 100.0],
        "data_max": [90.0, 8.0, 900.0],
        "preprocessing": {
            "input_transaction_count": 6,
            "selected_transaction_count": 6,
            "transaction_type_filtered_count": 0,
            "transaction_filter": None,
            "valid_transaction_count": 6,
            "duplicate_transaction_count": 0,
            "unique_transaction_count": 6,
            "transaction_count_after_deduplication": 6,
            "customer_count": 6,
            "reference_date": "2025-12-31",
            "reference_date_source": "latest transaction in the file",
            "date_range": {"min": "2025-01-01", "max": "2025-12-31", "span_days": 364},
            "reduction": {
                "input_transaction_rows": 6,
                "analysis_ready_transaction_rows": 6,
                "customer_feature_rows": 6,
                "rfm_feature_count": 3,
                "lrfm_feature_count": 4,
                "row_reduction_percent": 0.0,
            },
            "feature_preview": [],
            "stages": [],
            "timings": {},
        },
        "rfm_details": {
            "optimal_k": 2,
            "elbow_k": 2,
            "k_best_silhouette": 2,
            "k_selection_rule": "silhouette",
            "silhouette_curve": [{"k": 2, "silhouette": 0.5, "sampled": False}],
            "silhouette_score": 0.5,
            "silhouette_sampled": False,
            "silhouette_sample_size": None,
            "wcss": 1.0,
            "centroids_raw": [[10.0, 2.0, 100.0], [90.0, 8.0, 900.0]],
            "labels": [0, 0, 1, 1, 0, 1],
            "cluster_sizes": [3, 3],
            "data_min": [10.0, 2.0, 100.0],
            "data_max": [90.0, 8.0, 900.0],
            "k_range": {"min": 2, "max": 5},
            "elbow_curve": [{"k": 2, "wcss": 1.0}],
            "preprocessing_trace": {
                "log_method": "log1p",
                "skewness_threshold": 1.0,
                "skewness_rule": "abs(skewness) > 1.0",
                "iqr_factor": 1.5,
                "features": [],
            },
            "feature_correlation": {"features": ["Recency"], "matrix": [[1.0]]},
        },
        "lrfm_details": {
            "optimal_k": 2,
            "elbow_k": 2,
            "k_best_silhouette": 2,
            "k_selection_rule": "silhouette",
            "silhouette_curve": [{"k": 2, "silhouette": 0.4, "sampled": False}],
            "silhouette_score": 0.4,
            "silhouette_sampled": False,
            "silhouette_sample_size": None,
            "wcss": 2.0,
            "centroids_raw": [[1.0, 10.0, 2.0, 100.0], [2.0, 90.0, 8.0, 900.0]],
            "labels": [0, 1, 0, 1, 0, 1],
            "cluster_sizes": [3, 3],
            "data_min": [1.0, 10.0, 2.0, 100.0],
            "data_max": [2.0, 90.0, 8.0, 900.0],
            "k_range": {"min": 2, "max": 5},
            "elbow_curve": [{"k": 2, "wcss": 2.0}],
            "preprocessing_trace": {
                "log_method": "log1p",
                "skewness_threshold": 1.0,
                "skewness_rule": "abs(skewness) > 1.0",
                "iqr_factor": 1.5,
                "features": [],
            },
            "feature_correlation": None,
        },
    }


@pytest.fixture()
def fahp_result():
    labels = [
        "Keuntungan",
        "Biaya",
        "Kemudahan",
        "Risiko_Finansial",
        "Risiko_Operasional",
        "Risiko_Reputasi",
        "Hubungan_NilaiEksklusif",
        "Hubungan_RetensiNasabah",
    ]
    weights = [0.125] * 8
    return {
        "weights_dict": dict(zip(labels, weights)),
        "vikor_weight_vector": weights,
        "criteria_labels": labels,
        "consistency_log": {},
    }


@pytest.fixture()
def vikor_result():
    """Per-cluster VIKOR payload with six strategies per cluster."""
    from app.db import metadata_repo

    labels = metadata_repo.VIKOR_STRATEGY_LABELS
    evaluations = []
    for cluster_index in (0, 1):
        evaluations.append(
            {
                "cluster_index": cluster_index,
                "centroid_norm": [0.25, 0.5, 0.75],
                "strategy_distances": [0.1 * (i + 1) for i in range(6)],
                "recommended_ranking": [
                    {
                        "rank": i + 1,
                        "alternative_index": i,
                        "alternative_label": labels[i],
                        "Q": 0.1 * i,
                        "is_valid_compromise": i == 0,
                    }
                    for i in range(6)
                ],
                "valid_compromise_solutions": [0],
                "sensitivity_analysis": {
                    "trs_full_percent": 90.0 - cluster_index,
                    "trs_unique_percent": 85.0 - cluster_index,
                    "baseline_v": 0.5,
                    "baseline_beta": 0.0,
                },
            }
        )
    return {
        "status": "success",
        "v": 0.5,
        "beta": 0.7,
        "total_clusters": 2,
        "cluster_evaluations": evaluations,
    }


@pytest.fixture()
def stability_report():
    """A complete 11x11 (v, beta) sweep, the shape the routes cache."""
    scenarios = []
    for i in range(11):
        for j in range(11):
            v = round(i / 10, 1)
            beta = round(j / 10, 1)
            top = (i + j) % 6
            order = list(range(6))
            order = order[top:] + order[:top]
            scenarios.append(
                {
                    "v": v,
                    "beta": beta,
                    "ranking": order,
                    "spearman_rho": 1.0 - (i + j) / 20.0,
                    "top_stable": (i + j) % 2 == 0,
                }
            )
    return {
        "baseline_v": 0.5,
        "baseline_beta": 0.0,
        "trs_full_percent": 62.5,
        "trs_unique_percent": 58.0,
        "scenarios": scenarios,
    }


@pytest.fixture()
def seeded_session(session_id, clustering_result, fahp_result):
    """A session that has completed clustering + FAHP."""
    session_store.set(session_id, "clustering_result", clustering_result)
    session_store.set(session_id, "fahp_hierarchical_result", fahp_result)
    return session_id


@pytest.fixture()
def full_session(seeded_session, vikor_result):
    """A session that has completed the whole pipeline."""
    session_store.set(seeded_session, "vikor_result", vikor_result)
    return seeded_session


@pytest.fixture()
def sensitivity_session(full_session, stability_report):
    """A full session with both clusters' 121-scenario sweeps cached."""
    session_store.set(
        full_session, "stability_report:cluster_0", stability_report
    )
    session_store.set(
        full_session, "stability_report:cluster_1", stability_report
    )
    return full_session
