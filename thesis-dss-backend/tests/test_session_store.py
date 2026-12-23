"""In-memory session store contract (app/db/session_store.py)."""

import time

import pytest

from app.db.session_store import SessionNotFoundError, SessionStore


def test_create_read_write_delete_roundtrip():
    store = SessionStore(timeout_seconds=60)
    sid = store.create_session(company_id=4)

    assert store.session_exists(sid) is True
    assert store.get_company_id(sid) == 4
    assert store.verify_ownership(sid, 4) is True
    assert store.verify_ownership(sid, 5) is False
    assert store.has_key(sid, "x") is False
    assert store.get(sid, "x") is None

    store.set(sid, "x", {"value": 1})
    assert store.has_key(sid, "x") is True
    assert store.get(sid, "x") == {"value": 1}

    store.delete(sid, "x")
    assert store.has_key(sid, "x") is False
    # deleting an unknown key / session is a no-op
    store.delete(sid, "never-there")

    store.end_session(sid)
    assert store.session_exists(sid) is False
    assert store.get_company_id(sid) is None


def test_delete_prefix_removes_only_matching_keys_and_reports_count():
    store = SessionStore(timeout_seconds=60)
    sid = store.create_session(1)
    store.set(sid, "stability_report:cluster_0", "a")
    store.set(sid, "stability_report:cluster_1", "b")
    store.set(sid, "vikor_result", "c")

    assert store.delete_prefix(sid, "stability_report:cluster_") == 2
    assert store.has_key(sid, "stability_report:cluster_0") is False
    assert store.has_key(sid, "stability_report:cluster_1") is False
    assert store.get(sid, "vikor_result") == "c"

    # No remaining matches / unknown session are no-ops.
    assert store.delete_prefix(sid, "stability_report:cluster_") == 0
    assert store.delete_prefix("missing", "anything") == 0


def test_delete_prefix_purges_expired_session(monkeypatch):
    store = SessionStore(timeout_seconds=10)
    now = {"value": 1000.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])
    sid = store.create_session(1)
    store.set(sid, "stability_report:cluster_0", "a")

    now["value"] += 11
    assert store.delete_prefix(sid, "stability_report:cluster_") == 0
    assert sid not in store._sessions


def test_set_on_missing_session_raises_instead_of_creating_orphan():
    store = SessionStore(timeout_seconds=60)
    with pytest.raises(SessionNotFoundError):
        store.set("missing", "k", "v")


def test_unknown_session_accessors_are_safe():
    store = SessionStore(timeout_seconds=60)
    assert store.verify_ownership("nope", 1) is False
    assert store.get("nope", "k") is None
    assert store.has_key("nope", "k") is False
    assert store.describe("nope") is None
    store.delete("nope", "k")
    store.end_session("nope")


def test_expired_session_is_purged_lazily(monkeypatch):
    store = SessionStore(timeout_seconds=10)
    now = {"value": 1000.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])

    sid = store.create_session(1)
    assert store.session_exists(sid) is True

    now["value"] += 11
    assert store.session_exists(sid) is False
    assert store.get(sid, "any") is None


def test_touch_extends_expiry_on_activity(monkeypatch):
    store = SessionStore(timeout_seconds=10)
    now = {"value": 1000.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])

    sid = store.create_session(1)
    first = store.describe(sid)
    assert first is not None

    now["value"] += 8
    store.get(sid, "missing")  # a read counts as activity
    second = store.describe(sid)
    assert second is not None
    assert second["expires_at"] > first["expires_at"]
    assert second["last_activity"] > first["last_activity"]

    # Still alive 8s after the touch, even though 16s passed since creation.
    now["value"] += 8
    assert store.session_exists(sid) is True


def test_describe_reports_cached_keys_and_time_left(monkeypatch):
    store = SessionStore(timeout_seconds=100)
    now = {"value": 500.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])

    sid = store.create_session(9)
    store.set(sid, "b", 2)
    store.set(sid, "a", 1)

    info = store.describe(sid)
    assert info is not None
    assert info["session_id"] == sid
    assert info["company_id"] == 9
    assert info["available_keys"] == ["a", "b"]
    assert info["expires_in_seconds"] == 100
    assert info["created_at"] == 500.0


def test_cleanup_expired_only_removes_expired_sessions(monkeypatch):
    store = SessionStore(timeout_seconds=10)
    now = {"value": 0.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])

    old = store.create_session(1)          # expires at t=10
    now["value"] = 5.0
    fresh = store.create_session(2)        # expires at t=15
    now["value"] = 10.0
    store.set(fresh, "still", "alive")     # touch before expiry -> expires at t=20

    now["value"] = 20.0                    # old expired; fresh is exactly at its deadline
    assert store.cleanup_expired() == 1
    assert store.session_exists(old) is False
    assert store.session_exists(fresh) is True


def test_expiry_boundary_is_not_purged_at_exact_deadline(monkeypatch):
    store = SessionStore(timeout_seconds=10)
    now = {"value": 0.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])
    sid = store.create_session(1)
    now["value"] = 10.0
    # The implementation uses `< now`, not `<= now`.
    assert store.session_exists(sid) is True
