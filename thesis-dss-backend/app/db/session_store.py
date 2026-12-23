"""
Each session is: {"data": {key: value, ...}, "expires_at": float (unix ts)}

- create_session() is called once, by routes_upload.py, when a person
  starts a new pipeline run. Returns the session_id the frontend must
  send back on every later call (query param).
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
  handler).

Thread-safety: FastAPI can serve concurrent requests, so all mutations go
through a single threading.Lock. This is a plain in-process store -- if you
ever run multiple backend processes/workers behind a load balancer,
sessions would NOT be shared between them. That's a real limitation worth
knowing about, not something this module can fix from inside a single
process.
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


class SessionNotFoundError(KeyError):
    """Raised when code tries to write to a session that no longer exists.

    The previous set() silently created a session WITHOUT a company_id.
    That session was unreachable (ownership always failed), so the write
    looked successful while the result became permanently orphaned, and
    the store grew one ghost session per missed lookup.
    """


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
        now = time.time()
        with self._lock:
            self._sessions[session_id] = {
                "data": {},
                "company_id": company_id,
                "created_at": now,
                "last_activity": now,
                "expires_at": now + self._timeout,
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

    def describe(self, session_id: str) -> Optional[dict]:
        """
        Cheap metadata for the frontend's session guard: whether the
        session is alive, which pipeline outputs are cached, and how long
        it has left before expiring from inactivity.
        """
        with self._lock:
            self._purge_if_expired(session_id)
            session = self._sessions.get(session_id)
            if session is None:
                return None
            self._touch(session_id)
            return {
                "session_id": session_id,
                "company_id": session.get("company_id"),
                "created_at": session["created_at"],
                "last_activity": session["last_activity"],
                "expires_at": session["expires_at"],
                "expires_in_seconds": max(0, int(session["expires_at"] - time.time())),
                "available_keys": sorted(session["data"].keys()),
            }

    def has_key(self, session_id: str, key: str) -> bool:
        with self._lock:
            self._purge_if_expired(session_id)
            session = self._sessions.get(session_id)
            if session is None:
                return False
            self._touch(session_id)
            return key in session["data"]

    def get(self, session_id: str, key: str) -> Optional[Any]:
        """
        Retrieve a value stored under `key` for this session.

        Returns None if the session doesn't exist, has expired, or the
        key was never set -- callers (like SensitivityService's
        cache-first lookup) are expected to treat None as "not cached, fall
        back to computing it."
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
        Store a value under `key` for an existing session.

        Raises SessionNotFoundError if the session is gone. Callers always
        sit behind a route that validated the session, so this only fires
        when a session expires mid-request -- and failing loudly is right:
        silently accepting the write would hand back a result nobody can
        ever read.
        """
        with self._lock:
            self._purge_if_expired(session_id)
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(
                    f"Session '{session_id}' no longer exists (expired or was "
                    f"never created). Nothing was written."
                )
            session["data"][key] = value
            self._touch(session_id)

    def delete(self, session_id: str, key: str) -> None:
        """Remove a single key from a session, if present."""
        with self._lock:
            self._purge_if_expired(session_id)
            session = self._sessions.get(session_id)
            if session is not None:
                session["data"].pop(key, None)

    def delete_prefix(self, session_id: str, prefix: str) -> int:
        """Remove every key in the session that starts with `prefix`.

        Returns the number of removed keys. Used to drop a whole family of
        downstream cache entries (e.g. all `stability_report:cluster_` keys)
        when the inputs that produced them are replaced. Unknown or expired
        sessions are a no-op.
        """
        with self._lock:
            self._purge_if_expired(session_id)
            session = self._sessions.get(session_id)
            if session is None:
                return 0
            data = session["data"]
            keys = [key for key in data if key.startswith(prefix)]
            for key in keys:
                del data[key]
            return len(keys)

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
            now = time.time()
            session["last_activity"] = now
            session["expires_at"] = now + self._timeout

    def _purge_if_expired(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if session is not None and session["expires_at"] < time.time():
            del self._sessions[session_id]


# Module-level singleton -- every service imports THIS instance, not the
# class, so they all share the same in-memory store within one process.
session_store = SessionStore(timeout_seconds=settings.SESSION_TIMEOUT_MINUTES * 60)
