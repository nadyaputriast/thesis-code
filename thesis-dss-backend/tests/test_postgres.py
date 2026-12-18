"""
Opt-in integration test for the PostgreSQL code path.

Skipped unless TEST_DATABASE_URL is set. It TRUNCATES the application tables,
so only point it at a disposable database with supabase/migrations applied.
"""

import os

import pytest

from app.db import analysis_db, connection, user_db

URL = os.getenv("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")


@pytest.fixture(autouse=True)
def _postgres(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", URL)
    with connection.connect("") as conn:
        conn.execute("TRUNCATE companies RESTART IDENTITY CASCADE")
    analysis_db.init_db()
    user_db.init_db()


def test_company_and_user_round_trip():
    company = analysis_db.create_company("Bank ABC", "bankabc.com")
    cid = company["company_id"]
    with pytest.raises(ValueError, match="already taken"):
        analysis_db.create_company("bank abc")

    assert analysis_db.get_company_by_join_code(company["join_code"])["company_id"] == cid
    assert analysis_db.get_company_name(cid) == "Bank ABC"

    uid = user_db.create_user("A@BankABC.com", "secret123", cid)
    assert user_db.email_exists("a@bankabc.com")
    with pytest.raises(ValueError, match="already registered"):
        user_db.create_user("a@bankabc.com", "secret123", cid)
    assert user_db.authenticate("a@bankabc.com", "secret123")["user_id"] == uid
    assert user_db.authenticate("a@bankabc.com", "wrong") is None
    assert user_db.get_user_by_id(uid)["company_name"] == "Bank ABC"
    assert len(user_db.list_users_by_company(cid)) == 1


def test_run_round_trip_keeps_double_precision_and_cascades(
    clustering_result, fahp_result, vikor_result
):
    cid = analysis_db.create_company("Bank ABC")["company_id"]
    precise = 123456789.123456
    clustering_result["centroids_raw"][0][2] = precise
    run_id = analysis_db.save_run(
        cid,
        {
            "clustering_result": clustering_result,
            "fahp_hierarchical_result": fahp_result,
            "vikor_result": vikor_result,
        },
        notes="pg",
    )

    detail = analysis_db.get_run_detail(run_id)
    assert detail["clusters"][0]["centroid_monetary"] == precise
    assert len(detail["rankings"]) == 12
    assert len(detail["fahp_weights"]) == 8
    assert analysis_db.list_runs(cid)[0]["company_name"] == "Bank ABC"

    assert analysis_db.delete_company(cid)
    assert analysis_db.get_run_detail(run_id) is None


def test_failed_save_is_rolled_back(clustering_result, fahp_result, vikor_result):
    cid = analysis_db.create_company("Bank ABC")["company_id"]
    ranking = vikor_result["cluster_evaluations"][1]["recommended_ranking"]
    ranking.append(dict(ranking[0]))  # duplicate primary key, late in the save
    with pytest.raises(connection.integrity_errors()):
        analysis_db.save_run(
            cid,
            {
                "clustering_result": clustering_result,
                "fahp_hierarchical_result": fahp_result,
                "vikor_result": vikor_result,
            },
        )
    assert analysis_db.list_runs(cid) == []
