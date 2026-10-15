"""
Auth + multi-tenant isolation tests (join-code design).

Run:  pytest tests/test_auth_tenancy.py -v
"""
import os

os.environ.setdefault("JWT_SECRET_KEY", "test-secret-" + "x" * 40)
os.environ.setdefault("ENVIRONMENT", "development")

import sqlite3
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.db import analysis_db, user_db
from app.db.session_store import session_store


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis_db, "DB_PATH", str(tmp_path / "test.db"))
    analysis_db.init_db()
    user_db.init_db()
    # No `with` -> lifespan (and its background task) is not started.
    return TestClient(app)


def _register(client, email, **kw):
    body = {"email": email, "password": "secret123"}
    body.update(kw)
    return client.post("/api/auth/register", json=body)


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _insert_run(company_id, run_id="run-A-1"):
    with sqlite3.connect(analysis_db.DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            "INSERT INTO analysis_runs (run_id, company_id, saved_at) VALUES (?, ?, ?)",
            (run_id, company_id, "2026-01-01T00:00:00"),
        )
        conn.commit()


# ---------------------------------------------------------------- register

def test_register_new_company_returns_join_code(client):
    r = _register(client, "a@bankabc.com", company_name="Bank A")
    assert r.status_code in (200, 201), r.text
    data = r.json()
    assert data["access_token"]
    assert len(data["join_code"]) == 10
    company = analysis_db.get_company_by_join_code(data["join_code"])
    assert company["email_domain"] == "bankabc.com"


def test_personal_email_cannot_create_company(client):
    r = _register(client, "a@gmail.com", company_name="Bank A")
    assert r.status_code == 400
    assert "Personal email providers (@gmail.com)" in r.json()["detail"]
    with sqlite3.connect(analysis_db.DB_PATH) as conn:
        assert conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0] == 0


def test_join_requires_matching_company_email_domain(client):
    company = _register(
        client, "admin@bankabc.com", company_name="Bank A"
    ).json()

    rejected = _register(client, "member@xyz.com", join_code=company["join_code"])
    assert rejected.status_code == 403
    assert "@bankabc.com" in rejected.json()["detail"]
    assert "(@xyz.com)" in rejected.json()["detail"]

    accepted = _register(client, "member@bankabc.com", join_code=company["join_code"])
    assert accepted.status_code == 200


def test_same_company_name_without_code_is_409_case_insensitive(client):
    assert _register(client, "a@x.com", company_name="Bank A").status_code in (200, 201)
    r = _register(client, "b@x.com", company_name="bank a")
    assert r.status_code == 409


def test_join_with_valid_code(client):
    a = _register(client, "a@x.com", company_name="Bank A").json()
    r = _register(client, "b@x.com", join_code=a["join_code"].lower())
    assert r.status_code in (200, 201), r.text
    me_a = client.get("/api/auth/me", headers=_auth(a["access_token"])).json()
    me_b = client.get("/api/auth/me", headers=_auth(r.json()["access_token"])).json()
    assert me_a["company_id"] == me_b["company_id"]
    assert r.json().get("join_code") is None


def test_wrong_join_code_400(client):
    assert _register(client, "b@x.com", join_code="ZZZZZZZZZZ").status_code == 400


def test_neither_or_both_name_and_code_422(client):
    assert _register(client, "a@x.com").status_code == 422
    assert _register(client, "a@x.com", company_name="A", join_code="ABCDEFGHJK").status_code == 422


def test_failed_register_leaves_no_orphan_company(client):
    assert _register(client, "a@x.com", company_name="Bank A").status_code in (200, 201)
    r = _register(client, "a@x.com", company_name="Bank B")  # duplicate email
    assert r.status_code in (400, 409)
    with sqlite3.connect(analysis_db.DB_PATH) as conn:
        names = [x[0] for x in conn.execute("SELECT company_name FROM companies")]
    assert names == ["Bank A"]


def test_login_and_generic_failure(client):
    _register(client, "a@x.com", company_name="Bank A")
    ok = client.post("/api/auth/login", json={"email": "a@x.com", "password": "secret123"})
    assert ok.status_code == 200
    bad_pw = client.post("/api/auth/login", json={"email": "a@x.com", "password": "nope-nope"})
    bad_user = client.post("/api/auth/login", json={"email": "no@x.com", "password": "nope-nope"})
    assert bad_pw.status_code == bad_user.status_code == 401
    assert bad_pw.json() == bad_user.json()


# ---------------------------------------------------------------- isolation

def test_no_token_is_401(client):
    assert client.get("/api/analysis/runs").status_code == 401


def test_cross_tenant_run_isolation(client):
    a = _register(client, "a@x.com", company_name="Bank A").json()
    b = _register(client, "b@x.com", company_name="Bank B").json()
    cid_a = client.get("/api/auth/me", headers=_auth(a["access_token"])).json()["company_id"]
    _insert_run(cid_a)

    ha, hb = _auth(a["access_token"]), _auth(b["access_token"])
    assert client.get("/api/analysis/runs/run-A-1", headers=hb).status_code == 404
    assert client.delete("/api/analysis/runs/run-A-1", headers=hb).status_code == 404
    assert client.get("/api/analysis/runs", headers=hb).json()["total"] == 0
    assert client.get("/api/analysis/runs/run-A-1", headers=ha).status_code == 200


def test_cross_tenant_session_isolation(client):
    a = _register(client, "a@x.com", company_name="Bank A").json()
    b = _register(client, "b@x.com", company_name="Bank B").json()
    cid_a = client.get("/api/auth/me", headers=_auth(a["access_token"])).json()["company_id"]
    sid = session_store.create_session(company_id=cid_a)

    ra = client.get("/api/clustering/result", params={"session_id": sid}, headers=_auth(a["access_token"]))
    rb = client.get("/api/clustering/result", params={"session_id": sid}, headers=_auth(b["access_token"]))
    assert "No clustering result cached" in ra.json()["detail"]
    assert rb.status_code == 404
    assert "not found or expired" in rb.json()["detail"]
