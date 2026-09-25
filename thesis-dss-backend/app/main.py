"""
FastAPI application entry point.
 
Registers routers, configures CORS (frontend and backend are two
separate origins/repos per project_folder_structure.md), and runs a
periodic background sweep of expired sessions (app/db/session_store.py)
so idle sessions don't sit in memory forever between requests.
 
IMPORTANT: only routers that actually exist and export a `router`
object are registered below. routes_clustering.py, routes_vikor.py,
routes_sensitivity.py, and routes_export.py are still empty stub files
right now -- importing them here would crash the app at startup with
an ImportError (no `router` attribute defined), not fail gracefully.
Uncomment each import + include_router line as that route file gets
implemented.
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db.session_store import session_store

from app.api import routes_upload
from app.api import routes_fahp
from app.api import routes_clustering
# from app.api import routes_vikor        # TODO: uncomment once implemented
# from app.api import routes_sensitivity  # TODO: uncomment once implemented
# from app.api import routes_export       # TODO: uncomment once implemented
 
async def _periodic_session_cleanup(interval_seconds: int = 300):
    """
    Background loop: purge expired sessions every 5 minutes.
 
    session_store.cleanup_expired() also runs lazily on every get/set
    call, but that only catches sessions someone is still actively
    touching. A session abandoned mid-pipeline (person closes the tab
    right after /upload and never comes back) would otherwise sit in
    memory until the process restarts -- this loop is the "periodic
    background sweep" that session_store.py's module docstring already
    assumes main.py schedules.
    """
    while True:
        await asyncio.sleep(interval_seconds)
        purged = session_store.cleanup_expired()
        if purged:
            print(f"[session_store] Purged {purged} expired sessions.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_task = asyncio.create_task(_periodic_session_cleanup())
    yield
    cleanup_task.cancel()
   
    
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

app.include_router(routes_upload.router)
app.include_router(routes_fahp.router)
app.include_router(routes_clustering.router)
# app.include_router(routes_vikor.router)        # TODO
# app.include_router(routes_sensitivity.router)  # TODO
# app.include_router(routes_export.router)       # TODO

@app.get("/health")
async def health_check():
	"""
	Simple health check endpoint to verify that the backend is running.
	"""
	return {"status": "ok", "app": settings.APP_NAME, "version": settings.APP_VERSION}