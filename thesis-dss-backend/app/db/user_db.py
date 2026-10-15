"""
User table for authentication and tenant membership.

A user belongs to exactly one company (company_id FK). Multiple users
can share the same company_id (multi-user per tenant). No cross-
company access: user A (company 1) cannot see user B's data (company 2).

PASSWORDS: stored only as bcrypt hashes. The plaintext is never
persisted anywhere. See security.hash_password().

This module extends the same SQLite DB file used by analysis_db.py.
init_db() here is idempotent and safe to call alongside
analysis_db.init_db() at startup.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.core.auth.security import hash_password, verify_password, verify_dummy


_DEFAULT_DB_PATH = None  # resolved lazily from analysis_db

def _get_db_path() -> str:
    # Import here to avoid circular dependency at module load time
    from app.db import analysis_db
    return analysis_db.DB_PATH


@contextmanager
def _connect():
    conn = sqlite3.connect(_get_db_path())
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
    Create the users table if it doesn't exist. Idempotent.
    Depends on `companies` from analysis_db.init_db() -- call
    analysis_db.init_db() FIRST.
    """
    with _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                user_id        INTEGER PRIMARY KEY,
                email          TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash  TEXT NOT NULL,
                company_id     INTEGER NOT NULL,
                display_name   TEXT,
                created_at     TEXT NOT NULL,
                FOREIGN KEY (company_id) REFERENCES companies(company_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_users_email
                ON users (email);

            CREATE INDEX IF NOT EXISTS idx_users_company
                ON users (company_id);
        """)
        conn.execute("""
            UPDATE companies
            SET email_domain = lower(substr(
                (SELECT email FROM users
                 WHERE users.company_id = companies.company_id
                 ORDER BY user_id
                 LIMIT 1),
                instr(
                    (SELECT email FROM users
                     WHERE users.company_id = companies.company_id
                     ORDER BY user_id
                     LIMIT 1),
                    '@'
                ) + 1
            ))
            WHERE email_domain IS NULL
              AND EXISTS (
                SELECT 1 FROM users
                WHERE users.company_id = companies.company_id
                  AND instr(email, '@') > 0
              )
        """)


def create_user(
    email: str,
    password: str,
    company_id: int,
    display_name: Optional[str] = None,
) -> int:
    """
    Insert a new user. Returns the new user_id.

    Raises ValueError on duplicate email (case-insensitive) or empty
    inputs. Password must be non-empty; hashing happens here so the
    plaintext never leaves this function.
    """
    email = email.strip().lower()
    if not email or "@" not in email:
        raise ValueError("Invalid email address.")
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    password_hash = hash_password(password)

    with _connect() as conn:
        existing = conn.execute(
            "SELECT user_id FROM users WHERE email = ? COLLATE NOCASE",
            (email,),
        ).fetchone()
        if existing is not None:
            raise ValueError(f"Email '{email}' is already registered.")

        cur = conn.execute(
            """
            INSERT INTO users
            (email, password_hash, company_id, display_name, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                email,
                password_hash,
                company_id,
                display_name,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
        return int(cur.lastrowid)


def email_exists(email: str) -> bool:
    email = email.strip().lower()
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM users WHERE email = ? COLLATE NOCASE", (email,)
        ).fetchone()
    return row is not None


def authenticate(email: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Verify email + password. Returns the user dict on success, None on
    any failure.

    Deliberately returns None (not a specific error) for both
    'user not found' and 'wrong password' cases, to avoid leaking
    which one it was -- standard practice for login endpoints.
    """
    email = email.strip().lower()

    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ? COLLATE NOCASE",
            (email,),
        ).fetchone()

    if row is None:
        # Still run a real bcrypt verify (against a valid dummy hash) so
        # response timing doesn't reveal whether the email exists.
        verify_dummy(password)
        return None

    user = dict(row)
    if not verify_password(password, user["password_hash"]):
        return None

    # Do not return the password hash to callers
    user.pop("password_hash", None)
    return user


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("""
            SELECT u.user_id,
                   u.email,
                   u.company_id,
                   u.display_name,
                   u.created_at,
                   c.company_name
            FROM users u
            JOIN companies c ON c.company_id = u.company_id
            WHERE u.user_id = ?
        """, (user_id,)).fetchone()

    if row is None:
        return None
    user = dict(row)
    user.pop("password_hash", None)
    return user


def list_users_by_company(company_id: int) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM users WHERE company_id = ? ORDER BY email",
            (company_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d.pop("password_hash", None)
        out.append(d)
    return out