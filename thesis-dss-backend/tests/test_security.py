"""Password hashing and JWT helpers (app/core/auth/security.py)."""

import pytest

from app.config import settings
from app.core.auth import security


def test_hash_password_verifies_and_never_returns_plaintext():
    hashed = security.hash_password("hunter2-secret")
    assert hashed != "hunter2-secret"
    assert hashed.startswith("$2")
    assert security.verify_password("hunter2-secret", hashed) is True
    assert security.verify_password("wrong", hashed) is False


def test_verify_password_returns_false_for_malformed_hash():
    assert security.verify_password("anything", "not-a-bcrypt-hash") is False


def test_passwords_longer_than_72_bytes_are_truncated_consistently():
    prefix = "a" * 72
    hashed = security.hash_password(prefix + "IGNORED")
    assert security.verify_password(prefix + "DIFFERENT", hashed) is True


def test_verify_dummy_does_not_raise():
    assert security.verify_dummy("whatever") is None


def test_access_token_round_trip():
    token = security.create_access_token(user_id=7, company_id=3, email="a@b.com")
    payload = security.decode_access_token(token)
    assert payload is not None
    assert payload["sub"] == "7"
    assert payload["company_id"] == 3
    assert payload["email"] == "a@b.com"
    assert payload["exp"]


def test_tampered_token_is_rejected():
    token = security.create_access_token(1, 1, "a@b.com")
    header, payload, signature = token.split(".")
    # Flip the first signature character. The trailing base64url character can
    # encode only padding bits, so tampering with it is not guaranteed to
    # change the decoded signature bytes.
    tampered_signature = ("A" if signature[0] != "A" else "B") + signature[1:]
    assert security.decode_access_token(f"{header}.{payload}.{tampered_signature}") is None


def test_expired_token_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "JWT_EXPIRE_HOURS", -1)
    token = security.create_access_token(1, 1, "a@b.com")
    assert security.decode_access_token(token) is None


def test_token_signed_with_another_secret_is_rejected(monkeypatch):
    token = security.create_access_token(1, 1, "a@b.com")
    monkeypatch.setattr(settings, "JWT_SECRET_KEY", "a-different-secret-" + "q" * 40)
    assert security.decode_access_token(token) is None


def test_garbage_token_is_rejected():
    assert security.decode_access_token("not.a.jwt") is None
