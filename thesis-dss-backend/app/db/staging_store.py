"""
Short-lived cache of PARSED uploads, so a file is read exactly once.

Why this exists
---------------
The old flow was:

    POST /api/upload/preview  -> read 50 MB, parse, discard
    POST /api/upload          -> read the same 50 MB again, parse again

For a 100k-row workbook that means double the network transfer, double the
parsing time, and double the peak memory. This store keeps the parsed
DataFrame between the two calls, keyed by a random staging id bound to the
caller's company.

It is deliberately NOT a session: it holds no analytical results, it
expires quickly, it is capped in both entry count and total rows, and it is
consumed (popped) when the real session is created.
"""

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

from app.config import settings

# Hard ceiling on total staged rows across all companies. Parsed pandas
# frames are several times larger than the source bytes; without a budget a
# handful of 50 MB uploads would pin gigabytes of RAM.
MAX_TOTAL_STAGED_ROWS = 2_000_000


@dataclass
class StagedUpload:
    staging_id: str
    company_id: int
    filename: str
    df: pd.DataFrame
    created_at: float
    last_access: float
    expires_at: float


class UploadStagingStore:
    def __init__(
        self,
        ttl_seconds: int = 30 * 60,
        max_entries: int = 8,
        max_total_rows: int = MAX_TOTAL_STAGED_ROWS,
    ):
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._max_total_rows = max_total_rows
        self._items: Dict[str, StagedUpload] = {}
        self._lock = threading.Lock()

    def put(self, company_id: int, df: pd.DataFrame, filename: str) -> str:
        staging_id = str(uuid.uuid4())
        now = time.time()

        with self._lock:
            self._purge_expired_locked(now)
            self._evict_locked(extra_rows=len(df))

            self._items[staging_id] = StagedUpload(
                staging_id=staging_id,
                company_id=company_id,
                filename=filename,
                df=df,
                created_at=now,
                last_access=now,
                expires_at=now + self._ttl,
            )
        return staging_id

    def pop(self, staging_id: str, company_id: int) -> Optional[StagedUpload]:
        """Take the entry out in one step -- an upload consumes its staging."""
        now = time.time()
        with self._lock:
            self._purge_expired_locked(now)
            item = self._items.get(staging_id)
            if item is None or item.company_id != company_id:
                return None
            del self._items[staging_id]
            return item

    def peek(self, staging_id: str, company_id: int) -> Optional[StagedUpload]:
        now = time.time()
        with self._lock:
            self._purge_expired_locked(now)
            item = self._items.get(staging_id)
            if item is None or item.company_id != company_id:
                return None
            item.last_access = now
            return item

    def cleanup_expired(self) -> int:
        with self._lock:
            return self._purge_expired_locked(time.time())

    # -- internal helpers, always called while holding self._lock --

    def _purge_expired_locked(self, now: float) -> int:
        expired = [sid for sid, item in self._items.items() if item.expires_at < now]
        for sid in expired:
            del self._items[sid]
        return len(expired)

    def _evict_locked(self, extra_rows: int) -> None:
        while self._items and (
            len(self._items) + 1 > self._max_entries
            or self._total_rows_locked() + extra_rows > self._max_total_rows
        ):
            oldest = min(self._items.values(), key=lambda item: item.last_access)
            del self._items[oldest.staging_id]

    def _total_rows_locked(self) -> int:
        return sum(len(item.df) for item in self._items.values())


staging_store = UploadStagingStore(
    ttl_seconds=settings.UPLOAD_STAGING_TTL_MINUTES * 60,
    max_entries=settings.UPLOAD_STAGING_MAX_ENTRIES,
)
