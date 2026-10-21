from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from typing import Optional

from app.schemas.upload_schema import UploadPreviewResponse, UploadResponse
from app.services.upload_service import UploadService
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB

router = APIRouter(
    prefix="/api",
    tags=["Upload"]
)


def _read_upload_bytes(file: UploadFile) -> bytes:
    file_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum allowed size is "
                   f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    return file_bytes


@router.post("/upload/preview", response_model=UploadPreviewResponse)
def preview_transaction_file(
    file: UploadFile = File(...),
    _user=Depends(get_current_user),
):
    """Return file headers and sample rows so the user can map columns."""
    try:
        return UploadService.preview_transaction_file(
            file_bytes=_read_upload_bytes(file),
            filename=file.filename or "",
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")


@router.post("/upload", response_model=UploadResponse)
def upload_transaction_file(
    file: UploadFile = File(...),
    customer_id_field: str = Form(..., description="Column name for customer ID in the uploaded file."),
    date_field: str = Form(..., description="Column name for transaction date in the uploaded file."),
    amount_field: str = Form(..., description="Column name for transaction amount in the uploaded file."),
    transaction_id_field: Optional[str] = Form(
        None,
        description="Optional. Column name for a unique transaction identifier. "
                    "If provided, deduplication uses this column; if omitted, "
                    "only rows identical in ALL columns are treated as duplicates.",
    ),
    user = Depends(get_current_user),
):
    """
    Entry point of the pipeline. Creates a brand-new session bound to the
    caller's company, parses the uploaded CSV/Excel transaction file, and
    stores the RAW (uncleaned) records in that session under "raw_records"
    for /api/clustering/compare to consume later.

    Cleaning (removed_invalid_records, IQR capping) deliberately does NOT
    happen here -- see upload_service.py's module docstring for why.
    """
    # Sync endpoint -> use the underlying file object. Read at most
    # MAX+1 bytes so an oversized upload is rejected without buffering it all.
    try:
        records, summary = UploadService.parse_transaction_file(
            file_bytes=_read_upload_bytes(file),
            filename=file.filename or "",
            customer_id_field=customer_id_field,
            date_field=date_field,
            amount_field=amount_field,
            transaction_id_field=transaction_id_field,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")

    session_id = session_store.create_session(company_id=user["company_id"])
    session_store.set(session_id, "raw_records", records)
    session_store.set(session_id, "field_mapping", {
        "customer_id_field": customer_id_field,
        "date_field": date_field,
        "amount_field": amount_field,
        "transaction_id_field": transaction_id_field,
    })

    return UploadResponse(
        status="success",
        session_id=session_id,
        **summary,
    )
