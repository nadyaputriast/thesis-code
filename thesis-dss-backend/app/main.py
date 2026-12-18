"""
FastAPI application entry point.

Registers routers, configures CORS, initializes the SQLite databases
(analysis history + users), and runs a periodic background sweep of
expired sessions.
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.errors import ApiError, api_error_handler
from app.config import settings
from app.db.clustering_job_store import clustering_job_store
from app.db.session_store import SessionNotFoundError, session_store
from app.db.staging_store import staging_store
from app.services.clustering_job_service import shutdown_clustering_jobs

from app.api import routes_upload
from app.api import routes_fahp
from app.api import routes_clustering
from app.api import routes_vikor
from app.api import routes_sensitivity
from app.api import routes_export
from app.api import routes_analysis
from app.api import routes_auth
from app.api import routes_company

from app.db.analysis_db import init_db as init_analysis_db
from app.db.user_db import init_db as init_user_db


async def _periodic_session_cleanup(interval_seconds: int = 300):
    """
    Background loop: purge expired sessions every 5 minutes.

    session_store.cleanup_expired() also runs lazily on every get/set
    call, but that only catches sessions someone is still actively
    touching. A session abandoned mid-pipeline (person closes the tab
    right after /upload and never comes back) would otherwise sit in
    memory until the process restarts.
    """
    while True:
        await asyncio.sleep(interval_seconds)
        purged = session_store.cleanup_expired()
        staged = staging_store.cleanup_expired()
        jobs = clustering_job_store.cleanup_expired()
        if purged or staged or jobs:
            print(
                f"[session_store] Purged {purged} expired sessions, "
                f"{staged} staged uploads and {jobs} finished clustering jobs."
            )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.ENVIRONMENT == "production" and not settings.DATABASE_URL:
        raise RuntimeError(
            "ENVIRONMENT=production but DATABASE_URL is not set. Refusing to "
            "fall back to a local SQLite file that would be lost on redeploy."
        )
    init_analysis_db()   # must run first: users.company_id references companies
    init_user_db()
    cleanup_task = asyncio.create_task(_periodic_session_cleanup())
    try:
        yield
    finally:
        cleanup_task.cancel()
        shutdown_clustering_jobs()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_exception_handler(ApiError, api_error_handler)


@app.exception_handler(SessionNotFoundError)
async def session_write_after_expiry_handler(
    _request: Request, exc: SessionNotFoundError
) -> JSONResponse:
    """
    410 Gone: the request was valid but the session disappeared while it was
    being processed. Nothing was cached, so the client must re-run the step.
    """
    return JSONResponse(
        status_code=410,
        content={
            "detail": str(exc.args[0]) if exc.args else str(exc),
            "code": "session_expired",
        },
    )

app.include_router(routes_auth.router)
app.include_router(routes_company.router)
app.include_router(routes_upload.router)
app.include_router(routes_fahp.router)
app.include_router(routes_clustering.router)
app.include_router(routes_vikor.router)
app.include_router(routes_sensitivity.router)
app.include_router(routes_export.router)
app.include_router(routes_analysis.router)


@app.get("/health")
async def health_check():
    """Simple health check endpoint to verify that the backend is running."""
    return {"status": "ok", "app": settings.APP_NAME, "version": settings.APP_VERSION}
