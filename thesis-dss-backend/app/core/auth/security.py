"""
Password hashing (bcrypt) and JWT issue/verify.

NOTE on placement: this lives under core/ only because that is where it
was first written. It is infrastructure (reads settings, no math), so it
breaks the "core/ is pure" rule -- consider moving it to app/auth/.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from jose import jwt, JWTError

from app.config import settings

ALGORITHM = "HS256"


def hash_password(plain: str) -> str:
    """Hash a plaintext password with bcrypt (input truncated to bcrypt's 72-byte limit)."""
    pw_bytes = plain.encode("utf-8")[:72]
    return bcrypt.hashpw(pw_bytes, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8")[:72], hashed.encode("utf-8"))
    except Exception:
        return False


# A VALID bcrypt hash computed once at import. authenticate() verifies
# against it when the email is unknown, so unknown-email and wrong-password
# take about the same time (a malformed dummy hash makes bcrypt raise
# immediately, which defeats the purpose).
_DUMMY_HASH = hash_password("dummy-password-for-timing-equalization")


def verify_dummy(password: str) -> None:
    verify_password(password, _DUMMY_HASH)


def create_access_token(user_id: int, company_id: int, email: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(hours=settings.JWT_EXPIRE_HOURS)
    payload = {
        "sub": str(user_id),
        "company_id": company_id,
        "email": email,
        "exp": expire,
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """Return the payload, or None if the token is invalid, tampered or expired."""
    try:
        return jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        return None
