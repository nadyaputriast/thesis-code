"""
One-off migration: SQLite (analysis_history.db) -> Supabase PostgreSQL.

Run from thesis-dss-backend/ after applying supabase/migrations/:

    .\\venv\\Scripts\\pip install -r requirements.txt
    .\\venv\\Scripts\\python.exe scripts\\migrate_sqlite_to_supabase.py --dry-run
    .\\venv\\Scripts\\python.exe scripts\\migrate_sqlite_to_supabase.py
    .\\venv\\Scripts\\python.exe scripts\\migrate_sqlite_to_supabase.py --truncate
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")

# FK order: parents before children.
TABLES = [
    ("companies", ["company_id", "company_name", "join_code", "email_domain", "created_at"]),
    ("users", ["user_id", "email", "password_hash", "company_id", "display_name", "created_at"]),
    ("analysis_runs", ["run_id", "company_id", "notes", "saved_at", "n_customers", "winning_model", "winning_k", "winning_silhouette"]),
    ("cluster_snapshots", ["run_id", "cluster_index", "n_customers", "centroid_recency", "centroid_frequency", "centroid_monetary", "trs_full_percent", "trs_unique_percent"]),
    ("ranking_snapshots", ["run_id", "cluster_index", "rank", "alternative_index", "strategy_label", "q_modified", "is_valid_compromise"]),
    ("fahp_weight_snapshots", ["run_id", "criteria_label", "weight"]),
]

IDENTITY_COLUMNS = [("companies", "company_id"), ("users", "user_id")]


def read_sqlite(path: Path) -> dict[str, list[tuple]]:
    if not path.is_file():
        raise SystemExit(f"SQLite file not found: {path}")
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        present = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        missing = [t for t, _ in TABLES if t not in present]
        if missing:
            raise SystemExit(f"SQLite is missing tables: {missing}")

        out = {}
        for table, cols in TABLES:
            col_sql = ", ".join(f'"{c}"' for c in cols)
            out[table] = [tuple(r) for r in conn.execute(f'SELECT {col_sql} FROM "{table}"')]
        return out
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=str(BACKEND_DIR / "analysis_history.db"))
    parser.add_argument("--database-url", default=os.getenv("DATABASE_URL", ""))
    parser.add_argument("--truncate", action="store_true", help="wipe Postgres tables first")
    parser.add_argument("--dry-run", action="store_true", help="only compare counts, write nothing")
    args = parser.parse_args()

    url = args.database_url.strip()
    if not url:
        raise SystemExit("DATABASE_URL is empty; set it in .env or pass --database-url")

    try:
        import psycopg
    except ImportError:
        raise SystemExit("psycopg is not installed. Run: pip install -r requirements.txt")

    data = read_sqlite(Path(args.sqlite))
    print("SQLite rows:")
    for table, _ in TABLES:
        print(f"  {table:<24} {len(data[table])}")

    with psycopg.connect(url, prepare_threshold=None, connect_timeout=15) as conn:
        with conn.cursor() as cur:
            try:
                for table, _ in TABLES:
                    cur.execute(f"SELECT 1 FROM public.{table} LIMIT 0")
            except psycopg.errors.UndefinedTable as exc:
                raise SystemExit(
                    "Postgres tables are missing. Apply the schema first:\n"
                    "  npx supabase db push --remote\n"
                    "(or run supabase/migrations/20261217000000_initial_schema.sql manually)"
                ) from exc

            existing = {}
            for table, _ in TABLES:
                cur.execute(f"SELECT count(*) FROM public.{table}")
                existing[table] = cur.fetchone()[0]

            print("Postgres rows before:")
            for table, _ in TABLES:
                print(f"  {table:<24} {existing[table]}")

            if any(existing.values()) and not args.truncate:
                raise SystemExit(
                    "Target tables are not empty. Re-run with --truncate to replace "
                    "their contents with the SQLite data."
                )

            if args.dry_run:
                print("Dry run: no changes written.")
                conn.rollback()
                return

            if args.truncate and any(existing.values()):
                tables_sql = ", ".join(f"public.{t}" for t, _ in reversed(TABLES))
                cur.execute(f"TRUNCATE TABLE {tables_sql} RESTART IDENTITY CASCADE")

            for table, cols in TABLES:
                rows = data[table]
                if not rows:
                    continue
                col_sql = ", ".join(f'"{c}"' for c in cols)
                placeholders = ", ".join(["%s"] * len(cols))
                cur.executemany(
                    f'INSERT INTO public."{table}" ({col_sql}) VALUES ({placeholders})',
                    rows,
                )

            for table, col in IDENTITY_COLUMNS:
                cur.execute(f'SELECT COALESCE(MAX("{col}"), 0) FROM public."{table}"')
                max_id = cur.fetchone()[0]
                cur.execute(
                    "SELECT setval(pg_get_serial_sequence(%s, %s), %s, %s)",
                    (f"public.{table}", col, max(max_id, 1), max_id > 0),
                )

            for table, _ in TABLES:
                cur.execute(f"SELECT count(*) FROM public.{table}")
                pg_count = cur.fetchone()[0]
                if pg_count != len(data[table]):
                    raise RuntimeError(
                        f"Row count mismatch for {table}: "
                        f"sqlite={len(data[table])}, postgres={pg_count}"
                    )

    print("Migration committed successfully.")


if __name__ == "__main__":
    main()