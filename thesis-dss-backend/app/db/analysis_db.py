"""
What IS persisted:
    - Cluster centroids (aggregate statistics -- not identifiable)
    - Customer counts per cluster (aggregate)
    - TRS / Spearman metrics (derived scores)
    - Strategy rankings per cluster (derived)
    - FAHP criterion weights (derived from literature, not user data)
    - Optional user-supplied company_label and notes

What is NOT persisted:
    - Raw transaction rows
    - Customer IDs
    - Individual transaction dates or amounts
    - Any field that could identify an individual customer
"""

import os
import secrets
import sqlite3
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# Join codes: no 0/O/1/I so they survive being read aloud or retyped.
_JOIN_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _generate_join_code(length: int = 10) -> str:
    return "".join(secrets.choice(_JOIN_CODE_ALPHABET) for _ in range(length))


_DEFAULT_DB_PATH = os.path.join(os.getcwd(), "analysis_history.db")
DB_PATH = os.getenv("ANALYSIS_DB_PATH", _DEFAULT_DB_PATH)


@contextmanager
def _connect():
    """Yield a SQLite connection with row-factory and rollback semantics."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """
    Create tables if they don't exist. Idempotent -- safe to call on
    every app startup (see main.py's lifespan handler).
    """
    with _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS companies (
                company_id    INTEGER PRIMARY KEY,
                company_name  TEXT NOT NULL UNIQUE COLLATE NOCASE,
                join_code     TEXT,
                email_domain  TEXT,
                created_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_runs (
                run_id              TEXT PRIMARY KEY,
                company_id          INTEGER NOT NULL,
                notes               TEXT,
                saved_at            TEXT NOT NULL,
                n_customers         INTEGER,
                winning_model       TEXT,
                winning_k           INTEGER,
                winning_silhouette  REAL,
                FOREIGN KEY (company_id) REFERENCES companies(company_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS cluster_snapshots (
                run_id              TEXT NOT NULL,
                cluster_index       INTEGER NOT NULL,
                n_customers         INTEGER,
                centroid_recency    REAL,
                centroid_frequency  REAL,
                centroid_monetary   REAL,
                trs_full_percent    REAL,
                trs_unique_percent  REAL,
                PRIMARY KEY (run_id, cluster_index),
                FOREIGN KEY (run_id) REFERENCES analysis_runs(run_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ranking_snapshots (
                run_id              TEXT NOT NULL,
                cluster_index       INTEGER NOT NULL,
                rank                INTEGER NOT NULL,
                alternative_index   INTEGER,
                strategy_label      TEXT,
                q_modified          REAL,
                is_valid_compromise INTEGER,
                PRIMARY KEY (run_id, cluster_index, rank),
                FOREIGN KEY (run_id) REFERENCES analysis_runs(run_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS fahp_weight_snapshots (
                run_id          TEXT NOT NULL,
                criteria_label  TEXT NOT NULL,
                weight          REAL,
                PRIMARY KEY (run_id, criteria_label),
                FOREIGN KEY (run_id) REFERENCES analysis_runs(run_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_runs_company
                ON analysis_runs (company_id, saved_at DESC);
        """)

        # Migration for DBs created before join codes existed:
        # CREATE TABLE IF NOT EXISTS does not add columns to an old table.
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(companies)")}
        if "join_code" not in cols:
            conn.execute("ALTER TABLE companies ADD COLUMN join_code TEXT")
        if "email_domain" not in cols:
            conn.execute("ALTER TABLE companies ADD COLUMN email_domain TEXT")
        for r in conn.execute(
            "SELECT company_id FROM companies WHERE join_code IS NULL"
        ).fetchall():
            conn.execute(
                "UPDATE companies SET join_code = ? WHERE company_id = ?",
                (_generate_join_code(), r["company_id"]),
            )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_companies_join_code "
            "ON companies (join_code)"
        )


def create_company(company_name: str, email_domain: Optional[str] = None) -> Dict[str, Any]:
    """
    Create a NEW company and return {company_id, company_name, join_code}.

    Raises ValueError if the name is empty or already taken
    (case-insensitive). Deliberately does NOT "get or create": joining an
    existing company must go through its join code, never through its name.
    """
    name = " ".join(company_name.split())
    if not name:
        raise ValueError("company_name must not be empty.")

    join_code = _generate_join_code()
    try:
        with _connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM companies WHERE company_name = ? COLLATE NOCASE",
                (name,),
            ).fetchone()
            if exists:
                raise ValueError(f"Company name '{name}' is already taken.")
            cur = conn.execute(
                "INSERT INTO companies (company_name, join_code, email_domain, created_at) "
                "VALUES (?, ?, ?, ?)",
                (name, join_code, email_domain,
                 datetime.now(timezone.utc).isoformat(timespec="seconds")),
            )
            return {
                "company_id": int(cur.lastrowid),
                "company_name": name,
                "join_code": join_code,
            }
    except sqlite3.IntegrityError:
        # lost a race on the UNIQUE name (or, astronomically unlikely, the code)
        raise ValueError(f"Company name '{name}' is already taken.")


def get_company_by_join_code(code: str) -> Optional[Dict[str, Any]]:
    code = (code or "").strip().upper()
    if not code:
        return None
    with _connect() as conn:
        row = conn.execute(
            "SELECT company_id, company_name, email_domain FROM companies WHERE join_code = ?",
            (code,),
        ).fetchone()
    return dict(row) if row else None


def get_join_code(company_id: int) -> Optional[str]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT join_code FROM companies WHERE company_id = ?", (company_id,)
        ).fetchone()
    return row["join_code"] if row else None


def save_run(
    company_id: int,
    session_data: Dict[str, Any],
    notes: Optional[str] = None,
) -> str:
    """
    Persist derived results from a completed pipeline run.

    Parameters
    ----------
    company_id : int
        Owning company (taken from the authenticated user, never from
        client input).
    session_data : dict
        Must contain 'clustering_result', 'fahp_hierarchical_result',
        and 'vikor_result' -- the same dicts stored in session_store.
    notes : str, optional
        Free-text note attached to this run.

    Returns
    -------
    run_id : str
        Short identifier for the newly-created run.
    """
    clustering = session_data["clustering_result"]
    fahp = session_data["fahp_hierarchical_result"]
    vikor = session_data["vikor_result"]

    winning_model = clustering["winning_model"]
    detail_key = "rfm_details" if winning_model == "RFM" else "lrfm_details"
    labels = (clustering.get(detail_key) or {}).get("labels") or []
    cluster_counts = Counter(int(lbl) for lbl in labels)
    n_customers = len(labels)

    centroids = clustering["centroids_raw"]
    cluster_evals = vikor.get("cluster_evaluations", [])

    run_id = str(uuid.uuid4())[:12]

    with _connect() as conn:
        # --- Main run row ---
        conn.execute("""
            INSERT INTO analysis_runs
            (run_id, company_id, notes, saved_at,
             n_customers, winning_model, winning_k, winning_silhouette)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run_id,
            company_id,
            notes,
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            n_customers,
            winning_model,
            clustering["winning_k"],
            clustering["winning_silhouette_score"],
        ))

        # --- Cluster snapshots + ranking snapshots ---
        for eval_entry in cluster_evals:
            c_idx = int(eval_entry["cluster_index"])
            centroid = centroids[c_idx]
            sens = eval_entry.get("sensitivity_analysis", {}) or {}

            conn.execute("""
                INSERT INTO cluster_snapshots
                (run_id, cluster_index, n_customers,
                 centroid_recency, centroid_frequency, centroid_monetary,
                 trs_full_percent, trs_unique_percent)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id, c_idx, cluster_counts.get(c_idx, 0),
                float(centroid[0]), float(centroid[1]), float(centroid[2]),
                sens.get("trs_full_percent"),
                sens.get("trs_unique_percent"),
            ))

            for item in eval_entry.get("recommended_ranking", []):
                conn.execute("""
                    INSERT INTO ranking_snapshots
                    (run_id, cluster_index, rank, alternative_index,
                     strategy_label, q_modified, is_valid_compromise)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    run_id, c_idx, int(item["rank"]),
                    int(item["alternative_index"]),
                    item.get("alternative_label"),
                    float(item["Q"]),
                    int(bool(item.get("is_valid_compromise", False))),
                ))

        # --- FAHP leaf-criterion weights ---
        for label, weight in (fahp.get("weights_dict") or {}).items():
            conn.execute("""
                INSERT INTO fahp_weight_snapshots
                (run_id, criteria_label, weight)
                VALUES (?, ?, ?)
            """, (run_id, label, float(weight)))

    return run_id


def list_runs(company_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Return runs sorted by saved_at descending, with company_name joined
    in so the frontend doesn't need a second lookup per row.
    """
    with _connect() as conn:
        if company_id is not None:
            rows = conn.execute("""
                SELECT r.*, c.company_name
                FROM analysis_runs r
                JOIN companies c ON c.company_id = r.company_id
                WHERE r.company_id = ?
                ORDER BY r.saved_at DESC
            """, (company_id,)).fetchall()
        else:
            rows = conn.execute("""
                SELECT r.*, c.company_name
                FROM analysis_runs r
                JOIN companies c ON c.company_id = r.company_id
                ORDER BY r.saved_at DESC
            """).fetchall()
        return [dict(r) for r in rows]


def get_run_detail(run_id: str) -> Optional[Dict[str, Any]]:
    """Return full detail (run row + cluster + ranking + fahp snapshots)."""
    with _connect() as conn:
        run = conn.execute("""
            SELECT r.*, c.company_name
            FROM analysis_runs r
            JOIN companies c ON c.company_id = r.company_id
            WHERE r.run_id = ?
        """, (run_id,)).fetchone()
        if run is None:
            return None

        clusters = conn.execute(
            "SELECT * FROM cluster_snapshots WHERE run_id = ? "
            "ORDER BY cluster_index",
            (run_id,)
        ).fetchall()

        rankings = conn.execute(
            "SELECT * FROM ranking_snapshots WHERE run_id = ? "
            "ORDER BY cluster_index, rank",
            (run_id,)
        ).fetchall()

        weights = conn.execute(
            "SELECT * FROM fahp_weight_snapshots WHERE run_id = ? "
            "ORDER BY criteria_label",
            (run_id,)
        ).fetchall()

        return {
            "run": dict(run),
            "clusters": [dict(r) for r in clusters],
            "rankings": [dict(r) for r in rankings],
            "fahp_weights": [dict(r) for r in weights],
        }


def delete_run(run_id: str) -> bool:
    """Delete a run and cascade-delete its snapshots. Returns True if
    the run existed and was deleted."""
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM analysis_runs WHERE run_id = ?", (run_id,)
        )
        return cur.rowcount > 0


def delete_company(company_id: int) -> bool:
    """
    Delete a company and cascade-delete all its runs and their snapshots.
    Returns True if the company existed and was deleted.
    """
    with _connect() as conn:
        cur = conn.execute(
            "DELETE FROM companies WHERE company_id = ?", (company_id,)
        )
        return cur.rowcount > 0
    
def get_company_name(company_id: int) -> Optional[str]:
    """Return the canonical company_name for a given company_id, or None."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT company_name FROM companies WHERE company_id = ?",
            (company_id,)
        ).fetchone()
    return row["company_name"] if row else None