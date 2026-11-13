"""Upload staging cache contract (app/db/staging_store.py)."""

import time

import pandas as pd
import pytest

from app.db.staging_store import UploadStagingStore


def _df(rows: int = 3) -> pd.DataFrame:
    return pd.DataFrame({"a": range(rows), "b": range(rows)})


def test_put_peek_pop_are_company_scoped():
    store = UploadStagingStore(ttl_seconds=60, max_entries=8)
    sid = store.put(company_id=1, df=_df(), filename="a.csv")

    assert store.peek(sid, 2) is None
    assert store.pop(sid, 2) is None

    item = store.peek(sid, 1)
    assert item is not None
    assert item.filename == "a.csv"
    assert len(item.df) == 3

    popped = store.pop(sid, 1)
    assert popped is not None
    assert popped.staging_id == sid
    # pop consumes the entry
    assert store.peek(sid, 1) is None


def test_peek_refreshes_last_access_for_lru_eviction(monkeypatch):
    # A deterministic clock: Windows' time.time() resolution is coarse enough
    # that three back-to-back calls can share a tick, making LRU order a coin
    # flip. The store must not depend on wall-clock resolution for eviction.
    now = {"value": 100.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])

    store = UploadStagingStore(ttl_seconds=60, max_entries=2)
    now["value"] = 101.0
    first = store.put(1, _df(), "first.csv")
    now["value"] = 102.0
    second = store.put(1, _df(), "second.csv")

    now["value"] = 103.0
    store.peek(first, 1)  # first becomes more recently used than second
    now["value"] = 104.0
    third = store.put(1, _df(), "third.csv")

    assert store.peek(second, 1) is None
    assert store.peek(first, 1) is not None
    assert store.peek(third, 1) is not None


def test_expired_entries_are_purged(monkeypatch):
    store = UploadStagingStore(ttl_seconds=10, max_entries=8)
    now = {"value": 100.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])

    sid = store.put(1, _df(), "a.csv")
    now["value"] = 111.0

    assert store.peek(sid, 1) is None
    assert store.cleanup_expired() == 0


def test_cleanup_expired_returns_count(monkeypatch):
    store = UploadStagingStore(ttl_seconds=10, max_entries=8)
    now = {"value": 0.0}
    monkeypatch.setattr(time, "time", lambda: now["value"])
    store.put(1, _df(), "a.csv")
    store.put(1, _df(), "b.csv")
    now["value"] = 11.0
    assert store.cleanup_expired() == 2


def test_max_entries_evicts_least_recently_used():
    store = UploadStagingStore(ttl_seconds=60, max_entries=1)
    first = store.put(1, _df(), "a.csv")
    second = store.put(1, _df(), "b.csv")
    assert store.peek(first, 1) is None
    assert store.peek(second, 1) is not None


def test_total_row_budget_evicts_entries():
    store = UploadStagingStore(ttl_seconds=60, max_entries=8, max_total_rows=10)
    first = store.put(1, _df(6), "a.csv")
    second = store.put(1, _df(4), "b.csv")
    # 6 + 4 fits exactly
    assert store.peek(first, 1) is not None
    assert store.peek(second, 1) is not None

    third = store.put(1, _df(5), "c.csv")
    assert store.peek(first, 1) is None
    assert store.peek(second, 1) is not None
    assert store.peek(third, 1) is not None


def test_staging_ids_are_unique():
    store = UploadStagingStore(ttl_seconds=60, max_entries=100)
    ids = {store.put(1, _df(), "a.csv") for _ in range(20)}
    assert len(ids) == 20
