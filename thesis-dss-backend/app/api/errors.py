"""
Structured API errors.

Every error body keeps FastAPI's conventional `detail` string (so existing
clients, tests and Postman examples keep working) and adds a machine-readable
`code` sibling:

    {"detail": "Session '...' not found or expired. ...",
     "code": "session_expired"}

The frontend needs that distinction: a 404 from /api/clustering/result means
"this session has no cached result yet" (normal), while a 404 from a session
validation call means "your session is gone, upload again". Before this,
both were indistinguishable 404s and the UI kept calling a dead session.
"""

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from app.db.session_store import session_store


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message, "code": exc.code},
    )


def session_expired(session_id: str) -> ApiError:
    """
    One message for 'never existed', 'expired', and 'belongs to another
    company' -- deliberately indistinguishable so the endpoint cannot be
    used to probe for other tenants' sessions.
    """
    return ApiError(
        status_code=404,
        code="session_expired",
        message=(
            f"Session '{session_id}' not found or expired. "
            f"Upload a transaction file to start a new analysis session."
        ),
    )


def assert_session_access(session_id: str, user: dict) -> None:
    """
    Single authoritative session check: exists, not expired, owned by the
    caller's company.

    Replaces the old `session_exists(...) and verify_ownership(...)` pair,
    which took the store lock twice and touched the expiry twice for the
    same fact.
    """
    owner = session_store.get_company_id(session_id)
    if owner is None or owner != user["company_id"]:
        raise session_expired(session_id)


def upstream_missing(step: str) -> ApiError:
    return ApiError(
        status_code=400,
        code="upstream_missing",
        message=(
            f"Missing upstream data. Run {step} for this session first."
        ),
    )
