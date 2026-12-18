"""
Database connection factory.

- DATABASE_URL set   -> PostgreSQL (Supabase). Schema is owned by the SQL files
                        in supabase/migrations/; the app never creates tables.
- DATABASE_URL empty -> local SQLite file (development and tests).

Queries in app/db/ are written once with `?` placeholders; the Postgres
wrapper translates them to psycopg's `%s`.
"""

import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import app.config  # noqa: F401  (loads .env before DATABASE_URL is read)


def database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def is_postgres() -> bool:
    return bool(database_url())


def integrity_errors() -> tuple[type[Exception], ...]:
    if is_postgres():
        import psycopg

        return (psycopg.IntegrityError,)
    return (sqlite3.IntegrityError,)


class _PostgresConnection:
    def __init__(self, conn: Any):
        self._conn = conn

    def execute(self, query: str, params: Sequence[Any] = ()):
        return self._conn.execute(query.replace("?", "%s"), params)


@contextmanager
def connect(sqlite_path: str) -> Iterator[Any]:
    """Yield a connection. Commits on success, rolls back on any exception."""
    if is_postgres():
        import psycopg
        from psycopg.rows import dict_row

        # prepare_threshold=None disables server-side prepared statements,
        # which Supabase's transaction pooler (port 6543) does not support.
        conn = psycopg.connect(
            database_url(),
            row_factory=dict_row,
            prepare_threshold=None,
            connect_timeout=10,
        )
        handle: Any = _PostgresConnection(conn)
    else:
        conn = sqlite3.connect(sqlite_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        handle = conn

    try:
        yield handle
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def assert_schema_ready() -> None:
    """Fail at startup with a clear message if migrations were not applied."""
    import psycopg

    try:
        with connect("") as conn:
            for table in (
                "companies", "users", "analysis_runs", "cluster_snapshots",
                "ranking_snapshots", "fahp_weight_snapshots",
            ):
                conn.execute(f"SELECT 1 FROM {table} LIMIT 0")
    except psycopg.errors.UndefinedTable as exc:
        raise RuntimeError(
            "Database tables are missing. Apply the migrations first: "
            "`npx supabase db push --remote` (see supabase/migrations/)."
        ) from exc
