from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from app.db import analysis_db
from app.db.session_store import session_store


router = APIRouter(
    prefix="/api/analysis",
    tags=["Analysis History"]
)


@router.post("/save")
def save_current_analysis(
    session_id: str = Query(..., description="Session ID of the completed pipeline run."),
    company_name: str = Query(..., description="Company name (case-insensitive). Created if new."),
    notes: Optional[str] = Query(None, description="Optional free-text note."),
):
    if not session_store.session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired."
        )

    clustering = session_store.get(session_id, "clustering_result")
    fahp = session_store.get(session_id, "fahp_hierarchical_result")
    vikor = session_store.get(session_id, "vikor_result")

    missing = [
        name for name, val in [
            ("clustering_result", clustering),
            ("fahp_hierarchical_result", fahp),
            ("vikor_result", vikor),
        ] if val is None
    ]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot save: session is missing {missing}. "
                   f"Complete the full pipeline first."
        )

    try:
        run_id = analysis_db.save_run(
            company_name=company_name,
            session_data={
                "clustering_result": clustering,
                "fahp_hierarchical_result": fahp,
                "vikor_result": vikor,
            },
            notes=notes,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save analysis to history DB: {e}"
        )

    return {
        "status": "success",
        "run_id": run_id,
        "company_name": company_name,
        "message": (
            f"Analysis saved as run_id='{run_id}'. "
            f"Retrieve with GET /api/analysis/runs/{run_id}."
        ),
    }


@router.get("/companies")
def list_companies():
    """
    List all registered companies with their run counts.
    Frontend uses this to populate a company dropdown on the Save
    dialog, so users pick an existing company rather than retyping a
    name and creating near-duplicates.
    """
    return {"companies": analysis_db.list_companies()}


@router.get("/runs")
def list_analysis_runs(
    company_id: Optional[int] = Query(
        None, description="Filter by company_id. Omit to list all runs."
    ),
):
    """List saved runs, newest first. Optionally filtered by company."""
    runs = analysis_db.list_runs(company_id=company_id)
    return {"total": len(runs), "runs": runs}


@router.get("/runs/{run_id}")
def get_run_detail(run_id: str):
    """Full detail of a saved run: cluster snapshots, rankings, weights."""
    detail = analysis_db.get_run_detail(run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return detail


@router.delete("/runs/{run_id}")
def delete_run(run_id: str):
    """Delete a saved run and all its associated snapshots."""
    if not analysis_db.delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return {"status": "deleted", "run_id": run_id}


@router.delete("/companies/{company_id}")
def delete_company(company_id: int):
    """
    Delete a company and cascade-delete ALL its runs and snapshots.
    Use with care -- there is no undo.
    """
    if not analysis_db.delete_company(company_id):
        raise HTTPException(
            status_code=404, detail=f"Company id={company_id} not found."
        )
    return {"status": "deleted", "company_id": company_id}