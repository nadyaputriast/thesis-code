from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.api.errors import ApiError, assert_session_access
from app.config import settings
from app.db.session_store import session_store
from app.db.staging_store import staging_store
from app.dependencies.auth import get_current_user
from app.schemas.upload_schema import (
    SessionInfoResponse,
    UploadInspectResponse,
    UploadResponse,
)
from app.services.upload_service import UploadService

MAX_UPLOAD_BYTES = settings.MAX_UPLOAD_MB * 1024 * 1024

router = APIRouter(
    prefix="/api",
    tags=["Upload"]
)


def _split_csv(raw: Optional[str]) -> Optional[List[str]]:
    """'Purchase, Refund' -> ['Purchase', 'Refund']; None/blank -> None."""
    if not raw:
        return None
    values = [value.strip() for value in raw.split(",") if value.strip()]
    return values or None


def _read_upload_bytes(file: Optional[UploadFile]) -> bytes:
    if file is None:
        raise ApiError(
            status_code=400,
            code="file_required",
            message="No file was uploaded. Attach a CSV or Excel file.",
        )

    file_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ApiError(
            status_code=413,
            code="file_too_large",
            message=(
                f"File too large. Maximum allowed size is "
                f"{settings.MAX_UPLOAD_MB} MB."
            ),
        )
    if not file_bytes:
        raise ApiError(
            status_code=400,
            code="empty_file",
            message="The uploaded file is empty.",
        )
    return file_bytes


@router.post("/upload/inspect", response_model=UploadInspectResponse)
def inspect_transaction_file(
    file: UploadFile = File(...),
    user=Depends(get_current_user),
):
    """
    Parse the file ONCE and return everything the mapping screen needs:
    columns, preview, per-column quality, suggested mapping, date-format
    detection and warnings.

    The parsed DataFrame is cached under `staging_id`; POST /api/upload can
    then be called with the mapping only.
    """
    return _inspect(file, user)


@router.post("/upload/preview", response_model=UploadInspectResponse)
def preview_transaction_file(
    file: UploadFile = File(...),
    user=Depends(get_current_user),
):
    """Backwards-compatible alias of /api/upload/inspect."""
    return _inspect(file, user)


def _inspect(file: UploadFile, user: dict) -> dict:
    try:
        return UploadService.inspect_file(
            file_bytes=_read_upload_bytes(file),
            filename=file.filename or "",
            company_id=user["company_id"],
        )
    except ValueError as e:
        raise ApiError(status_code=400, code="invalid_file", message=str(e)) from e


@router.post("/upload", response_model=UploadResponse)
def upload_transaction_file(
    file: Optional[UploadFile] = File(
        None, description="CSV/Excel file. Omit when sending staging_id."
    ),
    staging_id: Optional[str] = Form(
        None, description="staging_id from /api/upload/inspect (avoids re-uploading the file)."
    ),
    customer_id_field: str = Form(..., description="Column name for customer ID."),
    date_field: str = Form(..., description="Column name for transaction date."),
    amount_field: str = Form(..., description="Column name for transaction amount."),
    transaction_id_field: Optional[str] = Form(
        None,
        description="Optional unique transaction identifier. If omitted, "
                    "duplicate detection falls back to identical rows.",
    ),
    date_format: Optional[str] = Form(
        None,
        description="Date format label (e.g. 'DD/MM/YYYY'). Omit or 'auto' to detect.",
    ),
    transaction_type_field: Optional[str] = Form(
        None,
        description="Optional column that labels the transaction type. When mapped, "
                    "only rows whose value is listed in transaction_type_values are analysed.",
    ),
    transaction_type_values: Optional[str] = Form(
        None,
        description="Comma-separated values to keep for the transaction type column. "
                    "Defaults to 'Purchase' when a type column is mapped.",
    ),
    user=Depends(get_current_user),
):
    """
    Create the analysis session from an inspected (staged) upload.

    Cleaning and transformation are NOT applied here -- they run in
    /api/clustering/compare so the cleaning report is reproducible and the
    user sees exactly what was dropped.
    """
    if staging_id:
        # Peek, do not pop: a rejected mapping must leave the parse intact so
        # the user can correct the column selection without re-uploading.
        staged = staging_store.peek(staging_id, user["company_id"])
        if staged is None:
            raise ApiError(
                status_code=404,
                code="staging_expired",
                message=(
                    "This parsed upload has expired or was never created. "
                    "Read the file again to continue."
                ),
            )
    else:
        # Legacy path: file sent in this request. Parse + stage + consume
        # so both paths share one implementation.
        try:
            file_bytes = _read_upload_bytes(file)
            parsed = UploadService.inspect_file(
                file_bytes=file_bytes,
                filename=file.filename or "",
                company_id=user["company_id"],
            )
        except ValueError as e:
            raise ApiError(status_code=400, code="invalid_file", message=str(e)) from e

        staged = staging_store.pop(parsed["staging_id"], user["company_id"])
        if staged is None:  # pragma: no cover - eviction race only
            raise ApiError(
                status_code=409,
                code="staging_evicted",
                message="The server evicted the parsed upload before it could be used. Try again.",
            )

    try:
        records, summary, quality, warnings = UploadService.build_session_payload(
            staged,
            customer_id_field=customer_id_field,
            date_field=date_field,
            amount_field=amount_field,
            transaction_id_field=transaction_id_field,
            date_format=date_format,
            transaction_type_field=transaction_type_field,
            transaction_type_values=_split_csv(transaction_type_values),
        )
    except ValueError as e:
        raise ApiError(status_code=400, code="invalid_mapping", message=str(e)) from e

    if staging_id and staging_store.pop(staging_id, user["company_id"]) is None:
        # Two requests raced for the same staging_id; only one may win.
        raise ApiError(
            status_code=409,
            code="staging_evicted",
            message=(
                "This parsed upload was already used by another request. "
                "Read the file again to continue."
            ),
        )

    session_id = session_store.create_session(company_id=user["company_id"])

    field_mapping = summary["field_mapping"]
    upload_meta = {
        "status": "success",
        "session_id": session_id,
        "n_rows": summary["n_rows"],
        "n_columns": summary["n_columns"],
        "columns": summary["columns"],
        "preview": summary["preview"],
        "filename": summary["filename"],
        "field_mapping": field_mapping,
        "quality": quality,
        "warnings": warnings,
    }

    session_store.set(session_id, "raw_records", records)
    session_store.set(session_id, "field_mapping", field_mapping)
    session_store.set(session_id, "upload_meta", upload_meta)

    return upload_meta


@router.get("/session/{session_id}", response_model=SessionInfoResponse)
def get_session_info(
    session_id: str,
    user=Depends(get_current_user),
):
    """
    Frontend session guard.

    Call this before requesting clustering results. It distinguishes
    "this session has no result yet" from "this session no longer exists",
    which two identical 404s previously made impossible -- the UI kept
    asking the backend for a session the server had already discarded
    (process reload, 30-minute inactivity, or never created).
    """
    assert_session_access(session_id, user)

    info = session_store.describe(session_id)
    if info is None:  # pragma: no cover - assert_session_access already checked
        assert_session_access(session_id, user)
        raise AssertionError("unreachable")

    keys = set(info["available_keys"])
    upload_meta = session_store.get(session_id, "upload_meta")

    return {
        "session_id": session_id,
        "valid": True,
        "created_at": info["created_at"],
        "last_activity": info["last_activity"],
        "expires_in_seconds": info["expires_in_seconds"],
        "stages": {
            "upload": "raw_records" in keys,
            "clustering": "clustering_result" in keys,
            "fahp": "fahp_hierarchical_result" in keys,
            "vikor": "vikor_result" in keys,
            "sensitivity": any(
                key.startswith("stability_report:cluster_")
                for key in keys
            ),
        },
        "upload": upload_meta,
    }
