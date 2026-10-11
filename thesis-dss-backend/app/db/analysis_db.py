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
import sqlite3
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional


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


def get_or_create_company(company_name: str) -> int:
    """
    Look up a company by name (case-insensitive). Create it if missing.
    Returns the company_id.

    Name is normalized: stripped of leading/trailing whitespace, and
    internal whitespace is collapsed to single spaces. Empty names are
    rejected -- 'which company is this?' has no safe default.
    """
    name = " ".join(company_name.split())
    if not name:
        raise ValueError("company_name must not be empty.")

    with _connect() as conn:
        row = conn.execute(
            "SELECT company_id FROM companies WHERE company_name = ? COLLATE NOCASE",
            (name,)
        ).fetchone()
        if row is not None:
            return int(row["company_id"])

        cur = conn.execute(
            "INSERT INTO companies (company_name, created_at) VALUES (?, ?)",
            (name, datetime.utcnow().isoformat(timespec="seconds")),
        )
        return int(cur.lastrowid)


def list_companies() -> List[Dict[str, Any]]:
    """
    Return all registered companies with their saved-run counts.
    Frontend uses this to populate a company dropdown on the Save
    dialog, so users pick an existing company rather than retyping a
    name and creating near-duplicates.
    """
    with _connect() as conn:
        rows = conn.execute("""
            SELECT c.company_id,
                   c.company_name,
                   c.created_at,
                   COUNT(r.run_id) AS n_runs
            FROM companies c
            LEFT JOIN analysis_runs r ON r.company_id = c.company_id
            GROUP BY c.company_id
            ORDER BY c.company_name
        """).fetchall()
        return [dict(r) for r in rows]


def save_run(
    company_name: str,
    session_data: Dict[str, Any],
    notes: Optional[str] = None,
) -> str:
    """
    Persist derived results from a completed pipeline run.

    Parameters
    ----------
    company_name : str
        Company label. Looked up case-insensitively; created if new.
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
    company_id = get_or_create_company(company_name)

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
            datetime.utcnow().isoformat(timespec="seconds"),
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