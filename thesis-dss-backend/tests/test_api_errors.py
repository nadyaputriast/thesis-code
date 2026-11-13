"""Structured API error contract (app/api/errors.py)."""

import asyncio
import json

import pytest

from app.api import errors
from app.db.session_store import session_store


def _body(response) -> dict:
    return json.loads(response.body.decode("utf-8"))


def test_session_expired_is_a_404_with_stable_code():
    exc = errors.session_expired("sid-123")
    response = asyncio.run(errors.api_error_handler(None, exc))
    body = _body(response)

    assert response.status_code == 404
    assert body["code"] == "session_expired"
    assert "sid-123" in body["detail"]
    assert "not found or expired" in body["detail"]


def test_upstream_missing_is_a_400_that_names_the_step():
    exc = errors.upstream_missing("POST /api/fahp/calculate-hierarchy")
    response = asyncio.run(errors.api_error_handler(None, exc))
    body = _body(response)

    assert response.status_code == 400
    assert body["code"] == "upstream_missing"
    assert "POST /api/fahp/calculate-hierarchy" in body["detail"]


def test_assert_session_access_accepts_the_owner():
    sid = session_store.create_session(company_id=3)
    errors.assert_session_access(sid, {"company_id": 3})  # must not raise


@pytest.mark.parametrize("company_id", [2, 999])
def test_assert_session_access_rejects_a_foreign_company(company_id):
    sid = session_store.create_session(company_id=3)
    with pytest.raises(errors.ApiError) as caught:
        errors.assert_session_access(sid, {"company_id": company_id})

    assert caught.value.status_code == 404
    assert caught.value.code == "session_expired"


def test_assert_session_access_rejects_unknown_session():
    with pytest.raises(errors.ApiError) as caught:
        errors.assert_session_access("never-created", {"company_id": 1})

    assert caught.value.status_code == 404
    assert caught.value.code == "session_expired"


def test_assert_session_access_does_not_leak_ownership_details():
    """Missing and foreign sessions must produce the exact same message."""
    foreign = session_store.create_session(company_id=3)
    with pytest.raises(errors.ApiError) as foreign_exc:
        errors.assert_session_access(foreign, {"company_id": 4})
    with pytest.raises(errors.ApiError) as missing_exc:
        errors.assert_session_access("missing", {"company_id": 4})

    assert foreign_exc.value.message.replace(foreign, "X") == (
        missing_exc.value.message.replace("missing", "X")
    )
