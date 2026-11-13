"""SQLite persistence for companies and analysis runs (app/db/analysis_db.py)."""

import sqlite3

import pytest

from app.db import analysis_db


def _session_data(clustering_result, fahp_result):
    return {
        "clustering_result": clustering_result,
        "fahp_hierarchical_result": fahp_result,
        "vikor_result": {
            "status": "success",
            "v": 0.5,
            "beta": 0.7,
            "total_clusters": 2,
            "cluster_evaluations": [
                {
                    "cluster_index": 0,
                    "sensitivity_analysis": {
                        "trs_full_percent": 91.5,
                        "trs_unique_percent": 88.0,
                    },
                    "recommended_ranking": [
                        {
                            "rank": 1,
                            "alternative_index": 0,
                            "alternative_label": "Program Retensi Nasabah",
                            "Q": 0.12,
                            "is_valid_compromise": True,
                        }
                    ],
                },
                {
                    "cluster_index": 1,
                    "sensitivity_analysis": {
                        "trs_full_percent": 70.0,
                        "trs_unique_percent": 68.5,
                    },
                    "recommended_ranking": [
                        {
                            "rank": 1,
                            "alternative_index": 1,
                            "alternative_label": "Layanan Premium",
                            "Q": 0.34,
                            "is_valid_compromise": False,
                        }
                    ],
                },
            ],
        },
    }


def test_init_db_is_idempotent_and_creates_tables(db_path):
    analysis_db.init_db()
    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {
        "companies",
        "analysis_runs",
        "cluster_snapshots",
        "ranking_snapshots",
        "fahp_weight_snapshots",
    } <= tables


def test_create_company_normalizes_name_and_generates_join_code(db_path):
    created = analysis_db.create_company("  Bank   ABC  ", "bankabc.com")
    assert created["company_name"] == "Bank ABC"
    assert len(created["join_code"]) == 10
    assert created["company_id"] > 0

    by_code = analysis_db.get_company_by_join_code(
        "  " + created["join_code"].lower() + "  "
    )
    assert by_code == {
        "company_id": created["company_id"],
        "company_name": "Bank ABC",
        "email_domain": "bankabc.com",
    }
    assert analysis_db.get_join_code(created["company_id"]) == created["join_code"]
    assert analysis_db.get_company_name(created["company_id"]) == "Bank ABC"


@pytest.mark.parametrize("name", ["", "   "])
def test_create_company_rejects_blank_name(db_path, name):
    with pytest.raises(ValueError, match="must not be empty"):
        analysis_db.create_company(name)


def test_create_company_rejects_duplicate_case_insensitively(db_path):
    analysis_db.create_company("Bank ABC")
    with pytest.raises(ValueError, match="already taken"):
        analysis_db.create_company("bank abc")


def test_join_code_helpers_return_none_for_unknown_input(db_path):
    assert analysis_db.get_company_by_join_code("") is None
    assert analysis_db.get_company_by_join_code("NOPE") is None
    assert analysis_db.get_join_code(999) is None
    assert analysis_db.get_company_name(999) is None


def test_join_codes_are_unique(db_path):
    codes = {analysis_db.create_company(f"Bank {i}")["join_code"] for i in range(25)}
    assert len(codes) == 25


def test_save_run_persists_derived_snapshots(db_path, clustering_result, fahp_result):
    company = analysis_db.create_company("Bank ABC")
    company_id = company["company_id"]

    run_id = analysis_db.save_run(
        company_id=company_id,
        session_data=_session_data(clustering_result, fahp_result),
        notes="quarterly",
    )

    runs = analysis_db.list_runs(company_id)
    assert len(runs) == 1
    assert runs[0]["run_id"] == run_id
    assert runs[0]["company_name"] == "Bank ABC"
    assert runs[0]["notes"] == "quarterly"
    assert runs[0]["n_customers"] == 6
    assert runs[0]["winning_model"] == "RFM"
    assert runs[0]["winning_k"] == 2
    assert runs[0]["winning_silhouette"] == pytest.approx(0.5)

    detail = analysis_db.get_run_detail(run_id)
    assert detail is not None
    assert detail["run"]["run_id"] == run_id
    assert len(detail["clusters"]) == 2
    assert detail["clusters"][0]["n_customers"] == 3
    assert detail["clusters"][0]["centroid_recency"] == 10.0
    assert detail["clusters"][0]["trs_full_percent"] == 91.5
    assert len(detail["rankings"]) == 2
    assert detail["rankings"][0]["strategy_label"] == "Program Retensi Nasabah"
    assert detail["rankings"][0]["is_valid_compromise"] == 1
    assert len(detail["fahp_weights"]) == 8
    assert detail["fahp_weights"][0]["criteria_label"] in fahp_result["criteria_labels"]


def test_save_run_uses_lrfm_labels_for_lrfm_model(db_path, clustering_result, fahp_result):
    company_id = analysis_db.create_company("Bank ABC")["company_id"]
    clustering_result["winning_model"] = "LRFM"
    run_id = analysis_db.save_run(
        company_id, _session_data(clustering_result, fahp_result)
    )
    detail = analysis_db.get_run_detail(run_id)
    assert detail is not None
    assert sum(c["n_customers"] for c in detail["clusters"]) == 6


def test_save_run_tolerates_missing_optional_sections(db_path, clustering_result, fahp_result):
    company_id = analysis_db.create_company("Bank ABC")["company_id"]
    data = _session_data(clustering_result, fahp_result)
    data["vikor_result"] = {"cluster_evaluations": []}
    data["fahp_hierarchical_result"] = {}
    run_id = analysis_db.save_run(company_id, data)
    detail = analysis_db.get_run_detail(run_id)
    assert detail is not None
    assert detail["clusters"] == []
    assert detail["rankings"] == []
    assert detail["fahp_weights"] == []


def test_list_runs_filters_by_company_and_sorts_desc(db_path, clustering_result, fahp_result):
    bank_a = analysis_db.create_company("A")["company_id"]
    bank_b = analysis_db.create_company("B")["company_id"]
    data = _session_data(clustering_result, fahp_result)

    first = analysis_db.save_run(bank_a, data)
    second = analysis_db.save_run(bank_a, data)
    analysis_db.save_run(bank_b, data)

    a_runs = analysis_db.list_runs(bank_a)
    assert {run["run_id"] for run in a_runs} == {first, second}
    assert a_runs == sorted(a_runs, key=lambda run: run["saved_at"], reverse=True)
    assert analysis_db.list_runs() and len(analysis_db.list_runs()) == 3


def test_get_run_detail_unknown_returns_none(db_path):
    assert analysis_db.get_run_detail("does-not-exist") is None


def test_delete_run_cascades_snapshots(db_path, clustering_result, fahp_result):
    company_id = analysis_db.create_company("Bank ABC")["company_id"]
    run_id = analysis_db.save_run(
        company_id, _session_data(clustering_result, fahp_result)
    )

    assert analysis_db.delete_run(run_id) is True
    assert analysis_db.delete_run(run_id) is False
    assert analysis_db.get_run_detail(run_id) is None
    with sqlite3.connect(db_path) as conn:
        for table in (
            "cluster_snapshots",
            "ranking_snapshots",
            "fahp_weight_snapshots",
        ):
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", (run_id,)
            ).fetchone()[0]
            assert count == 0


def test_delete_company_cascades_runs(db_path, clustering_result, fahp_result):
    company_id = analysis_db.create_company("Bank ABC")["company_id"]
    run_id = analysis_db.save_run(
        company_id, _session_data(clustering_result, fahp_result)
    )

    assert analysis_db.delete_company(company_id) is True
    assert analysis_db.delete_company(company_id) is False
    assert analysis_db.get_run_detail(run_id) is None


def test_foreign_key_rejects_run_for_unknown_company(db_path, clustering_result, fahp_result):
    with pytest.raises(sqlite3.IntegrityError):
        analysis_db.save_run(
            company_id=999,
            session_data=_session_data(clustering_result, fahp_result),
        )
