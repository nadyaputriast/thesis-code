from pydantic import BaseModel, Field
from typing import List, Dict, Any


class UploadPreviewResponse(BaseModel):
    """Returned by POST /api/upload/preview before column mapping."""

    n_rows: int = Field(..., description="Number of transaction rows in the uploaded file.")
    n_columns: int = Field(..., description="Number of columns in the uploaded file.")
    columns: List[str] = Field(..., description="Actual column names found in the uploaded file.")
    preview: List[Dict[str, Any]] = Field(..., description="First 5 rows, for a frontend preview table.")


class UploadResponse(UploadPreviewResponse):
    """
    Returned by POST /api/upload.
 
    session_id must be stored by the frontend and sent on every
    subsequent call (/api/clustering/compare, /api/fahp/calculate, ...)
    -- see app/db/session_store.py for the session lifecycle (30-minute
    inactivity timeout, refreshed on every get/set).
    """
    status: str = Field(..., description="'success' if parsing and column mapping succeeded, 'error' otherwise.")
    session_id: str = Field(..., description="Session ID to use for every subsequent pipeline call.")