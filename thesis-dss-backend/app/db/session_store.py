"""
Each session is: {"data": {key: value, ...}, "expires_at": float (unix ts)}

- create_session() is called once, by routes_upload.py, when a person
  starts a new pipeline run. Returns the session_id the frontend must
  send back on every later call (header, query param, wherever your
  routes layer expects it -- that wiring lives in api/, not here).
- get()/set() are used by every service (clustering_service.py,
  fahp_service.py, vikor_service.py, sensitivity_service.py) to read
  inputs produced by an earlier step and write outputs for a later one.
- Every get()/set() call ALSO refreshes that session's expiry (a "touch"),
  so a person actively working through the pipeline doesn't get logged
  out mid-flow -- the timeout is inactivity time, not a hard wall clock
  from session creation.
- Expired sessions are purged two ways: lazily (any get/set/exists call
  first checks and drops the entry if it's expired) and via a periodic
  background sweep (cleanup_expired(), scheduled from main.py's lifespan
  handler) so idle sessions don't sit in memory forever even if nobody
  happens to call get/set on them again.

Thread-safety: FastAPI can serve concurrent requests (multiple workers,
or async handlers overlapping in the event loop), so all mutations go
through a single threading.Lock. This is a plain in-process store --
if you ever run multiple backend processes/workers behind a load
balancer, sessions would NOT be shared between them. That's a real
limitation worth knowing about, not something this module can fix from
inside a single process.
"""

import threading
import time
import uuid
from typing import Any, Optional

from app.config import settings

# Fallback used only if this module is ever imported standalone/tested
# without app.config being importable. Normal runtime always goes
# through settings.SESSION_TIMEOUT_MINUTES below.
SESSION_TIMEOUT_SECONDS = 30 * 60


class SessionStore:
    def __init__(self, timeout_seconds: int = SESSION_TIMEOUT_SECONDS):
        self._timeout = timeout_seconds
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create_session(self, company_id: int) -> str:
        """
        Start a new session bound to `company_id` (required: an ownerless
        session would be unreachable by everyone). Only users of that
        company can access it -- see verify_ownership().
        """
        session_id = str(uuid.uuid4())
        with self._lock:
            self._sessions[session_id] = {
                "data": {},
                "company_id": company_id,
                "expires_at": time.time() + self._timeout,
            }
        return session_id


    def get_company_id(self, session_id: str) -> Optional[int]:
        """Return the company_id this session is bound to, or None if
        the session doesn't exist / has expired."""
        with self._lock:
            self._purge_if_expired(session_id)
            session = self._sessions.get(session_id)
            if session is None:
                return None
            self._touch(session_id)
            return session.get("company_id")

    def verify_ownership(self, session_id: str, company_id: int) -> bool:
        """True if the session exists, is not expired, and belongs to
        the given company_id."""
        owner = self.get_company_id(session_id)
        return owner is not None and owner == company_id

    def session_exists(self, session_id: str) -> bool:
        """True if the session exists and has not expired."""
        with self._lock:
            self._purge_if_expired(session_id)
            return session_id in self._sessions

    def get(self, session_id: str, key: str) -> Optional[Any]:
        """
        Retrieve a value stored under `key` for this session.

        Returns None if the session doesn't exist, has expired, or the
        key was never set -- callers (like SensitivityService's
        cache-first lookup) are expected to treat None as "not cached,
        fall back to computing it."
        """
        with self._lock:
            self._purge_if_expired(session_id)
            session = self._sessions.get(session_id)
            if session is None:
                return None
            self._touch(session_id)
            return session["data"].get(key)

    def set(self, session_id: str, key: str, value: Any) -> None:
        """
        Store a value under `key` for this session, creating the session
        if it doesn't already exist (defensive -- normally create_session()
        should have been called first via routes_upload.py, but a missing
        session_id here shouldn't silently swallow the write).
        """
        with self._lock:
            self._purge_if_expired(session_id)
            if session_id not in self._sessions:
                self._sessions[session_id] = {
                    "data": {},
                    "expires_at": time.time() + self._timeout,
                }
            self._sessions[session_id]["data"][key] = value
            self._touch(session_id)

    def delete(self, session_id: str, key: str) -> None:
        """Remove a single key from a session, if present."""
        with self._lock:
            self._purge_if_expired(session_id)
            session = self._sessions.get(session_id)
            if session is not None:
                session["data"].pop(key, None)

    def end_session(self, session_id: str) -> None:
        """Explicitly discard an entire session (all keys) immediately."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def cleanup_expired(self) -> int:
        """
        Purge every expired session. Called periodically by a background
        task scheduled at app startup (main.py's lifespan handler), so
        idle sessions get freed even without anyone calling get()/set()
        on them again.

        Returns
        -------
        int
            Number of sessions purged, for logging/monitoring.
        """
        now = time.time()
        with self._lock:
            expired = [sid for sid, s in self._sessions.items() if s["expires_at"] < now]
            for sid in expired:
                del self._sessions[sid]
        return len(expired)

    # -- internal helpers, always called while holding self._lock --

    def _touch(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            session["expires_at"] = time.time() + self._timeout

    def _purge_if_expired(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if session is not None and session["expires_at"] < time.time():
            del self._sessions[session_id]


# Module-level singleton -- every service imports THIS instance, not the
# class, so they all share the same in-memory store within one process.
# Timeout now comes from app/config.py (SESSION_TIMEOUT_MINUTES in .env),
# not the hardcoded SESSION_TIMEOUT_SECONDS constant above -- that
# constant is kept only as this class's default fallback if someone
# instantiates SessionStore() directly (e.g. in a unit test) without
# passing timeout_seconds explicitly.
session_store = SessionStore(timeout_seconds=settings.SESSION_TIMEOUT_MINUTES * 60)