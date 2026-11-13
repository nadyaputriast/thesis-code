"""User/tenant persistence (app/db/user_db.py)."""

import sqlite3

import pytest

from app.db import analysis_db, user_db


@pytest.fixture()
def company_id(db_path):
    return analysis_db.create_company("Bank ABC", "bankabc.com")["company_id"]


def test_create_user_normalizes_email_and_hashes_password(company_id):
    user_id = user_db.create_user(
        "  Alice@BankABC.com ",
        "secret123",
        company_id,
        display_name="Alice",
    )
    assert user_id > 0

    with sqlite3.connect(analysis_db.DB_PATH) as conn:
        row = conn.execute(
            "SELECT email, password_hash FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
    assert row[0] == "alice@bankabc.com"
    assert row[1] != "secret123"
    assert row[1].startswith("$2")


@pytest.mark.parametrize("email", ["", "no-at-sign", "   "])
def test_create_user_rejects_invalid_email(company_id, email):
    with pytest.raises(ValueError, match="Invalid email"):
        user_db.create_user(email, "secret123", company_id)


@pytest.mark.parametrize("password", ["", "12345"])
def test_create_user_rejects_short_password(company_id, password):
    with pytest.raises(ValueError, match="at least 6"):
        user_db.create_user("a@bankabc.com", password, company_id)


def test_duplicate_email_is_case_insensitive(company_id):
    user_db.create_user("a@bankabc.com", "secret123", company_id)
    with pytest.raises(ValueError, match="already registered"):
        user_db.create_user("A@BANKABC.COM", "secret123", company_id)


def test_email_exists(company_id):
    assert user_db.email_exists("missing@bankabc.com") is False
    user_db.create_user("a@bankabc.com", "secret123", company_id)
    assert user_db.email_exists("  A@bankabc.com ") is True


def test_authenticate_success_and_failure(company_id):
    user_id = user_db.create_user("a@bankabc.com", "secret123", company_id)

    ok = user_db.authenticate("A@BankABC.com", "secret123")
    assert ok is not None
    assert ok["user_id"] == user_id
    assert ok["email"] == "a@bankabc.com"
    assert "password_hash" not in ok

    assert user_db.authenticate("a@bankabc.com", "wrong") is None
    # Unknown user takes the dummy-verify path and must also return None.
    assert user_db.authenticate("nobody@bankabc.com", "secret123") is None


def test_get_user_by_id_joins_company_and_hides_hash(company_id):
    user_id = user_db.create_user("a@bankabc.com", "secret123", company_id)
    user = user_db.get_user_by_id(user_id)
    assert user is not None
    assert user["company_name"] == "Bank ABC"
    assert user["company_id"] == company_id
    assert "password_hash" not in user
    assert user_db.get_user_by_id(9999) is None


def test_list_users_by_company_is_scoped_and_sorted(company_id):
    other = analysis_db.create_company("Other Bank")["company_id"]
    user_db.create_user("z@bankabc.com", "secret123", company_id)
    user_db.create_user("a@bankabc.com", "secret123", company_id)
    user_db.create_user("x@other.com", "secret123", other)

    members = user_db.list_users_by_company(company_id)
    assert [m["email"] for m in members] == ["a@bankabc.com", "z@bankabc.com"]
    assert all("password_hash" not in m for m in members)


def test_user_requires_existing_company(db_path):
    with pytest.raises(sqlite3.IntegrityError):
        user_db.create_user("a@bankabc.com", "secret123", 999)


def test_init_db_backfills_company_email_domain(db_path):
    # Simulate an old DB: company created without a domain, user added later.
    company = analysis_db.create_company("Legacy Bank")
    user_db.create_user("owner@legacy.com", "secret123", company["company_id"])

    user_db.init_db()

    with sqlite3.connect(analysis_db.DB_PATH) as conn:
        domain = conn.execute(
            "SELECT email_domain FROM companies WHERE company_id = ?",
            (company["company_id"],),
        ).fetchone()[0]
    assert domain == "legacy.com"
