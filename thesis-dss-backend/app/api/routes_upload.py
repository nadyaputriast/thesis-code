from fastapi import APIRouter, HTTPException, UploadFile, File, Form

from app.schemas.upload_schema import UploadResponse
from app.services.upload_service import UploadService
from app.db.session_store import session_store

router = APIRouter(
	prefix="/api",
	tags=["Upload"]
)

@router.post("/upload", response_model=UploadResponse)
async def upload_transaction_file(
    file: UploadFile = File(...),
    customer_id_field: str = Form(..., description="Column name for customer ID in the uploaded file."),
    date_field: str = Form(..., description="Column name for transaction date in the uploaded file."),
    amount_field: str = Form(..., description="Column name for transaction amount in the uploaded file."),
):
    """
    Entry point of the pipeline. Creates a brand-new session, parses the
    uploaded CSV/Excel transaction file, and stores the RAW (uncleaned)
    records in that session under "raw_records" for
    /api/clustering/compare to consume later.
 
    Cleaning (removed_invalid_records, IQR capping) deliberately does NOT
    happen here -- see upload_service.py's module docstring for why.
    """
    file_bytes = await file.read()
    
    try:
        records, summary = UploadService.parse_transaction_file(
			file_bytes=file_bytes,
			filename=file.filename,
			customer_id_field=customer_id_field,
			date_field=date_field,
			amount_field=amount_field,
		)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")
    
    session_id = session_store.create_session()
    session_store.set(session_id, "raw_records", records)
    session_store.set(session_id, "field_mapping", {
		"customer_id_field": customer_id_field,
		"date_field": date_field,
		"amount_field": amount_field,
	})
    
    return UploadResponse(
		status="success",
		session_id=session_id,
		**summary,
	)