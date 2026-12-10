from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class ColumnProfile(BaseModel):
    """Per-column quality signal used by the mapping screen."""
    name: str
    dtype: str
    sample_size: int
    non_null: int
    null_percent: float
    unique: int
    looks_like: str = Field(..., description="'date', 'number' or 'text'.")
    parse_rate: float = Field(..., description="Share of sampled values that fit the detected type.")
    sample_values: List[str] = Field(default_factory=list)


class SuggestedMapping(BaseModel):
    customer_id_field: Optional[str] = None
    date_field: Optional[str] = None
    amount_field: Optional[str] = None
    transaction_id_field: Optional[str] = None
    transaction_type_field: Optional[str] = None


class UploadPreviewResponse(BaseModel):
    """Base shape shared by /preview, /inspect and /upload."""
    n_rows: int = Field(..., description="Number of transaction rows in the uploaded file.")
    n_columns: int = Field(..., description="Number of columns in the uploaded file.")
    columns: List[str] = Field(..., description="Actual column names found in the uploaded file.")
    preview: List[Dict[str, Any]] = Field(..., description="First 5 rows, for a frontend preview table.")


class UploadInspectResponse(UploadPreviewResponse):
    """
    Returned by POST /api/upload/inspect.

    The parsed file is cached under `staging_id`; POST /api/upload can then
    be called with only the mapping, without re-sending the file.
    """
    staging_id: str = Field(..., description="Token for the cached parse. Send it to POST /api/upload.")
    filename: str
    column_profiles: List[ColumnProfile] = Field(default_factory=list)
    suggested_mapping: SuggestedMapping = Field(default_factory=SuggestedMapping)
    transaction_type_values: List[str] = Field(
        default_factory=list,
        description="Distinct values of the suggested transaction-type column, so the "
                    "mapping screen can offer them (e.g. Purchase / Refund / Withdrawal).",
    )
    date_format_detected: Optional[str] = Field(
        default=None, description="Detected format label for the suggested date column."
    )
    date_format_ambiguous: bool = Field(
        default=False,
        description="True when DD/MM/YYYY and MM/DD/YYYY both parse every sampled value.",
    )
    supported_date_formats: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class UploadQuality(BaseModel):
    date_parse_rate: float
    amount_valid_rate: float
    distinct_customers_in_sample: int
    sample_rows: int
    kept_columns: List[str] = Field(default_factory=list)


class UploadResponse(UploadPreviewResponse):
    """
    Returned by POST /api/upload.

    session_id must be stored by the frontend and sent on every subsequent
    call (/api/clustering/compare, /api/fahp/calculate-hierarchy, ...) --
    see app/db/session_store.py for the lifecycle.
    """
    status: str = Field(..., description="'success' if parsing and column mapping succeeded.")
    session_id: str = Field(..., description="Session ID for every subsequent pipeline call.")
    filename: str = Field(default="", description="Name of the analysed file.")
    field_mapping: Dict[str, Any] = Field(
        default_factory=dict, description="Mapping stored in the session, including date_format."
    )
    quality: UploadQuality
    warnings: List[str] = Field(default_factory=list)


class SessionInfoResponse(BaseModel):
    """Returned by GET /api/session/{session_id} (frontend session guard)."""
    session_id: str
    valid: bool
    created_at: float
    last_activity: float
    expires_in_seconds: int
    stages: Dict[str, bool] = Field(
        default_factory=dict,
        description="Which pipeline outputs are already cached in this session.",
    )
    upload: Optional[UploadResponse] = None
