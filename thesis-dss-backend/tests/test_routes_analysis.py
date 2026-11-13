"""Analysis-history route contracts (app/api/routes_analysis.py)."""

import pytest

from app.db import analysis_db
from app.db.session_store import session_store


def _company(name="Test Bank", domain="testbank.com"):
    return analysis_db.create_company(name, domain)


def _save_direct(company_id, session_id, notes=None):
    return analysis_db.save_run(
        company_id=company_id,
        session_data={
            "clustering_result": session_store.get(session_id, "clustering_result"),
            "fahp_hierarchical_result": session_store.get(
                session_id, "fahp_hierarchical_result"
            ),
            "vikor_result": session_store.get(session_id, "vikor_result"),
        },
        notes=notes,
    )


# ------------------------------------------------------------------- save

def test_save_requires_a_live_session(client):
    response = client.post(
        "/api/analysis/save", params={"session_id": "gone"}
    )

    assert response.status_code == 404
    assert response.json()["code"] == "session_expired"


def test_save_refuses_an_incomplete_pipeline(client, seeded_session):
    response = client.post(
        "/api/analysis/save", params={"session_id": seeded_session}
    )

    assert response.status_code == 400
    assert "vikor_result" in response.json()["detail"]
    assert "Complete the full pipeline first" in response.json()["detail"]


def test_save_round_trips_through_list_and_detail(client, full_session):
    company = _company()

    saved = client.post(
        "/api/analysis/save",
        params={"session_id": full_session, "notes": "first run"},
    )

    assert saved.status_code == 200, saved.text
    body = saved.json()
    run_id = body["run_id"]
    assert body["status"] == "success"
    assert body["company_name"] == "Test Bank"
    assert run_id in body["message"]

    listed = client.get("/api/analysis/runs")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["runs"][0]["run_id"] == run_id
    assert listed.json()["runs"][0]["notes"] == "first run"

    detail = client.get(f"/api/analysis/runs/{run_id}")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["run"]["run_id"] == run_id
    assert payload["run"]["company_id"] == company["company_id"]
    assert len(payload["clusters"]) == 2
    assert len(payload["rankings"]) == 12
    assert len(payload["fahp_weights"]) == 8

    deleted = client.delete(f"/api/analysis/runs/{run_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"status": "deleted", "run_id": run_id}
    assert client.get(f"/api/analysis/runs/{run_id}").status_code == 404


def test_save_wraps_a_db_value_error(client, full_session, monkeypatch):
    _company()

    def broken_save_run(**_kwargs):
        raise ValueError("unexpected company state")

    monkeypatch.setattr(analysis_db, "save_run", broken_save_run)

    response = client.post(
        "/api/analysis/save", params={"session_id": full_session}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "unexpected company state"


def test_save_wraps_an_unexpected_db_failure(client, full_session, monkeypatch):
    _company()

    def broken_save_run(**_kwargs):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(analysis_db, "save_run", broken_save_run)

    response = client.post(
        "/api/analysis/save", params={"session_id": full_session}
    )

    assert response.status_code == 500
    assert "history DB" in response.json()["detail"]


# -------------------------------------------------------------- list/detail

def test_list_is_scoped_to_the_callers_company(client, full_session):
    company = _company()
    other = _company("Other Bank", "otherbank.com")
    first_run = _save_direct(company["company_id"], full_session, notes="mine")
    second_run = _save_direct(other["company_id"], full_session, notes="theirs")

    listed = client.get("/api/analysis/runs")

    assert listed.status_code == 200
    assert [run["run_id"] for run in listed.json()["runs"]] == [first_run]
    assert second_run not in {run["run_id"] for run in listed.json()["runs"]}


def test_detail_and_delete_hide_another_companys_run(client, full_session):
    _company()
    other = _company("Other Bank", "otherbank.com")
    foreign_run = _save_direct(other["company_id"], full_session)

    detail = client.get(f"/api/analysis/runs/{foreign_run}")
    deleted = client.delete(f"/api/analysis/runs/{foreign_run}")

    assert detail.status_code == 404
    assert deleted.status_code == 404
    # The foreign row must still exist after the rejected delete.
    assert analysis_db.get_run_detail(foreign_run) is not None


def test_detail_and_delete_are_404_for_an_unknown_run(client):
    _company()

    assert client.get("/api/analysis/runs/nope").status_code == 404
    assert client.delete("/api/analysis/runs/nope").status_code == 404
