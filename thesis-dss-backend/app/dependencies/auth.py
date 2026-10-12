from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.auth.security import decode_access_token
from app.db import user_db


_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> dict:
    """
    Resolve the current user from the Authorization: Bearer <JWT> header.

    Returns {"user_id", "company_id", "company_name", "email"}. company_id
    and company_name come from the DATABASE, not from the token payload,
    so a stale/forged claim cannot move a user to another tenant.

    Raises 401 on missing/invalid/expired token, or if the user no longer
    exists.
    """
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated. Provide Authorization: Bearer <token>.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(credentials.credentials)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        user_id = int(payload.get("sub", 0))
    except (TypeError, ValueError):
        user_id = 0

    user = user_db.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "user_id": user["user_id"],
        "company_id": user["company_id"],
        "company_name": user["company_name"],
        "email": user["email"],
    }
