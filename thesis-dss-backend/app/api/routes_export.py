import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from app.services.export_service import ExportService
from app.db.session_store import session_store
from app.api.errors import assert_session_access
from app.dependencies.auth import get_current_user


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/export",
    tags=["Export"]
)

_EXCEL_MIME = (
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)


def _check_session(session_id: str, user: dict) -> None:
    """404 for both 'missing' and 'someone else's' (no existence leak)."""
    assert_session_access(session_id, user)


@router.get("/excel")
def export_excel(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user = Depends(get_current_user)
):
    """
    Download the full pipeline result as a multi-sheet Excel workbook.

    Every data range is wrapped as a real Excel Table
    (tbl_dim_cluster, tbl_vikor_rankings, ...) so Power BI / Tableau's
    Navigator discovers each block as a structured Table.

    Raises
    ------
    404 : session missing, expired or not owned by the caller's company
    400 : upstream step missing (e.g. VIKOR not run yet)
    500 : unexpected build failure
    """
    _check_session(session_id, user)

    try:
        data = ExportService.to_excel_bytes(session_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Excel export failed for session %s", session_id)
        raise HTTPException(
            status_code=500,
            detail="Excel export failed. Check server logs.",
        ) from e

    headers = {
        "Content-Disposition":
            f'attachment; filename="thesis-dss-export-{session_id}.xlsx"',
    }
    return Response(content=data, media_type=_EXCEL_MIME, headers=headers)


@router.get("/json")
def export_json(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user = Depends(get_current_user)
):
    """
    Download the full session state (clustering + FAHP + VIKOR) as JSON.
    """
    _check_session(session_id, user)

    try:
        data = ExportService.to_json_bytes(session_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("JSON export failed for session %s", session_id)
        raise HTTPException(
            status_code=500,
            detail="JSON export failed. Check server logs.",
        ) from e

    headers = {
        "Content-Disposition":
            f'attachment; filename="thesis-dss-export-{session_id}.json"',
    }
    return Response(
        content=data, media_type="application/json", headers=headers
    )
