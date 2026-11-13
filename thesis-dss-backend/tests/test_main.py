"""Application wiring: health, CORS and exception handlers (app/main.py)."""

import asyncio

from fastapi.testclient import TestClient

from app.config import settings
from app.db.session_store import SessionNotFoundError
from app.main import app, session_write_after_expiry_handler


def test_health_exposes_app_metadata(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }


def test_health_needs_no_authentication(anon_client):
    assert anon_client.get("/health").status_code == 200


def test_cors_preflight_allows_the_configured_origin(client):
    response = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert response.headers["access-control-allow-credentials"] == "true"


def test_cors_does_not_echo_an_unconfigured_origin(client):
    response = client.get("/health", headers={"Origin": "https://evil.example"})

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_session_write_after_expiry_is_a_structured_410():
    response = asyncio.run(
        session_write_after_expiry_handler(None, SessionNotFoundError("expired mid-run"))
    )

    assert response.status_code == 410
    assert response.body == (
        b'{"detail":"expired mid-run","code":"session_expired"}'
    )


def test_unknown_route_is_404_and_does_not_leak_a_stack_trace(client):
    response = client.get("/api/does-not-exist")

    assert response.status_code == 404
    assert "Traceback" not in response.text


def test_lifespan_initialises_the_databases(db_path):
    # `db_path` points analysis_db at a fresh file. Entering the lifespan must
    # create both schemas without needing a live server.
    from app.db import analysis_db, user_db

    with TestClient(app) as lifespan_client:
        assert lifespan_client.get("/health").status_code == 200

    # If init_db had not run, these would raise "no such table".
    assert analysis_db.get_company_name(999) is None
    assert user_db.email_exists("nobody@example.com") is False
