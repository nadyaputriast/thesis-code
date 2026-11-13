"""Export route contracts (app/api/routes_export.py)."""

import json

from app.db.session_store import session_store


def test_export_requires_authentication(anon_client):
    assert anon_client.get("/api/export/json", params={"session_id": "x"}).status_code == 401
    assert anon_client.get("/api/export/excel", params={"session_id": "x"}).status_code == 401


def test_export_rejects_an_unknown_session(client):
    for path in ("/api/export/json", "/api/export/excel"):
        response = client.get(path, params={"session_id": "gone"})
        assert response.status_code == 404
        assert response.json()["code"] == "session_expired"


def test_export_rejects_another_companys_session(client):
    other = session_store.create_session(company_id=2)

    for path in ("/api/export/json", "/api/export/excel"):
        response = client.get(path, params={"session_id": other})
        assert response.status_code == 404
        assert response.json()["code"] == "session_expired"


def test_json_export_names_the_missing_pipeline_step(client, session_id):
    response = client.get(
        "/api/export/json", params={"session_id": session_id}
    )

    assert response.status_code == 400
    assert "Complete the full pipeline first" in response.json()["detail"]


def test_excel_export_names_the_missing_pipeline_step(client, session_id):
    response = client.get(
        "/api/export/excel", params={"session_id": session_id}
    )

    assert response.status_code == 400
    assert "/api/clustering/compare" in response.json()["detail"]


def test_json_export_returns_the_full_session(client, full_session):
    response = client.get(
        "/api/export/json", params={"session_id": full_session}
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert (
        response.headers["content-disposition"]
        == f'attachment; filename="thesis-dss-export-{full_session}.json"'
    )

    body = json.loads(response.content)
    assert body["session_id"] == full_session
    assert set(body) == {"session_id", "clustering", "fahp", "vikor"}
    assert body["clustering"]["winning_model"] == "RFM"
    assert body["vikor"]["total_clusters"] == 2


def test_excel_export_returns_a_workbook(client, full_session):
    response = client.get(
        "/api/export/excel", params={"session_id": full_session}
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert (
        response.headers["content-disposition"]
        == f'attachment; filename="thesis-dss-export-{full_session}.xlsx"'
    )
    assert response.content[:2] == b"PK"
