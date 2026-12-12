"""
Thread-safe, in-process registry for asynchronous clustering jobs.

Why this exists
---------------
Clustering can easily exceed Cloudflare's ~100 second origin timeout (524).
The HTTP request that starts the run must therefore return almost immediately
and let the browser poll a status endpoint while the CPU-bound work continues
in a worker thread.

Scope / limitations
-------------------
Like ``session_store``, this registry lives in the memory of ONE process. If
you run uvicorn with multiple workers, a job created by worker A cannot be
polled from worker B. Run a single worker for the clustering API, or replace
this store with a shared backend (Redis/DB) before scaling horizontally. This
is the same operational constraint the existing sessions already have, so it
does not make deployment worse -- it just needs to be stated.

Retention
---------
Completed/failed jobs are kept for ``CLUSTERING_JOB_RETENTION_MINUTES`` so the
frontend can collect the result even if a poll arrives a little late. Cleanup
is lazy (on every access) and also runs from the app's periodic sweeper.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from app.config import settings

PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"

ACTIVE_STATUSES = frozenset({PENDING, RUNNING})
TERMINAL_STATUSES = frozenset({COMPLETED, FAILED})


@dataclass
class ClusteringJob:
    job_id: str
    session_id: str
    company_id: int
    status: str = PENDING
    step: str = "queued"
    progress_percent: int = 0
    message: str = "Menunggu proses clustering dimulai."
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None

    def snapshot(self) -> Dict[str, Any]:
        """Public status body. Never exposes company_id."""
        payload: Dict[str, Any] = {
            "job_id": self.job_id,
            "session_id": self.session_id,
            "status": self.status,
            "step": self.step,
            "progress_percent": self.progress_percent,
            "message": self.message,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
        }
        if self.result is not None:
            payload["result"] = self.result
        return payload


class ClusteringJobStore:
    def __init__(self, retention_seconds: int) -> None:
        self._retention_seconds = retention_seconds
        self._jobs: Dict[str, ClusteringJob] = {}
        self._active_by_session: Dict[str, str] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self, session_id: str, company_id: int) -> tuple[Dict[str, Any], bool]:
        """
        Create a job for the session, or return the job already running.

        Returning the existing job makes a double-click / page reload harmless:
        the user gets the same job_id instead of wasting CPU on a second
        identical pipeline run.
        """
        with self._lock:
            self._purge_expired_locked()

            existing_id = self._active_by_session.get(session_id)
            if existing_id is not None:
                existing = self._jobs.get(existing_id)
                if existing is not None and existing.status in ACTIVE_STATUSES:
                    return existing.snapshot(), False
                self._active_by_session.pop(session_id, None)

            job = ClusteringJob(
                job_id=uuid.uuid4().hex,
                session_id=session_id,
                company_id=company_id,
                status=RUNNING,
                step="queued",
                progress_percent=1,
                message="Proses clustering diantrekan dan akan segera dijalankan.",
            )
            self._jobs[job.job_id] = job
            self._active_by_session[session_id] = job.job_id
            return job.snapshot(), True

    def get(
        self,
        job_id: str,
        *,
        session_id: Optional[str] = None,
        company_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return a public snapshot if the job exists and the caller owns it."""
        with self._lock:
            self._purge_expired_locked()
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if session_id is not None and job.session_id != session_id:
                return None
            if company_id is not None and job.company_id != company_id:
                return None
            return job.snapshot()

    def get_active_for_session(
        self,
        session_id: str,
        *,
        company_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Return the pending/running job for a session, if one exists.

        This is what lets a second browser tab attach to a job started in
        another tab: the client may have lost its ``sessionStorage`` job id,
        but the server still knows which run is active for this session.
        """
        with self._lock:
            self._purge_expired_locked()
            job_id = self._active_by_session.get(session_id)
            if job_id is None:
                return None

            job = self._jobs.get(job_id)
            if (
                job is None
                or job.status not in ACTIVE_STATUSES
                or job.session_id != session_id
            ):
                # Self-heal a stale index (for example after an interrupted
                # completion path) instead of returning a dead job id.
                self._active_by_session.pop(session_id, None)
                return None

            if company_id is not None and job.company_id != company_id:
                return None

            return job.snapshot()

    def update_progress(
        self,
        job_id: str,
        *,
        step: str,
        progress_percent: int,
        message: str,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in TERMINAL_STATUSES:
                return
            job.status = RUNNING
            job.step = step
            job.progress_percent = max(0, min(100, int(progress_percent)))
            job.message = message
            job.updated_at = time.time()

    def complete(self, job_id: str, result: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            now = time.time()
            job.status = COMPLETED
            job.step = "completed"
            job.progress_percent = 100
            job.message = "Clustering selesai."
            job.result = result
            job.error = None
            job.updated_at = now
            job.finished_at = now
            self._release_session_locked(job)

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            now = time.time()
            job.status = FAILED
            job.step = "failed"
            job.error = error
            job.message = "Clustering gagal."
            job.updated_at = now
            job.finished_at = now
            self._release_session_locked(job)

    def cleanup_expired(self) -> int:
        with self._lock:
            return self._purge_expired_locked()

    def clear(self) -> None:
        """Test/restart helper: forget every job and active-session marker."""
        with self._lock:
            self._jobs.clear()
            self._active_by_session.clear()

    # ------------------------------------------------------------------
    # Internal helpers, called while holding self._lock
    # ------------------------------------------------------------------

    def _release_session_locked(self, job: ClusteringJob) -> None:
        if self._active_by_session.get(job.session_id) == job.job_id:
            self._active_by_session.pop(job.session_id, None)

    def _purge_expired_locked(self) -> int:
        now = time.time()
        expired = [
            job_id
            for job_id, job in self._jobs.items()
            if job.status in TERMINAL_STATUSES
            and job.finished_at is not None
            and now - job.finished_at > self._retention_seconds
        ]
        for job_id in expired:
            job = self._jobs.pop(job_id)
            self._release_session_locked(job)
        return len(expired)


clustering_job_store = ClusteringJobStore(
    retention_seconds=settings.CLUSTERING_JOB_RETENTION_MINUTES * 60
)
