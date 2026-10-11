from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Depends

from app.db import analysis_db
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user


router = APIRouter(
    prefix="/api/analysis",
    tags=["Analysis History"]
)


@router.post("/save")
def save_current_analysis(
    session_id: str = Query(
        ..., description="Session ID of the completed pipeline run."
    ),
    notes: Optional[str] = Query(
        None, description="Optional free-text note."
    ),
    user=Depends(get_current_user),
):
    if not session_store.session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired."
        )

    if not session_store.verify_ownership(session_id, user["company_id"]):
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
            company_id=user["company_id"],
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
        "company_name": user["company_name"],
        "message": (
            f"Analysis saved as run_id='{run_id}'. "
            f"Retrieve with GET /api/analysis/runs/{run_id}."
        ),
    }


@router.get("/runs")
def list_analysis_runs(
    user=Depends(get_current_user),
):
    """
    List saved runs for the CALLER'S COMPANY ONLY.

    Cross-tenant isolation is enforced server-side: the query is
    always filtered by the company_id resolved from the DB for the
    authenticated user. There is no query parameter that lets a client
    request another company's runs.
    """
    runs = analysis_db.list_runs(company_id=user["company_id"])
    return {"total": len(runs), "runs": runs}


@router.get("/runs/{run_id}")
def get_run_detail(
    run_id: str,
    user=Depends(get_current_user),
):
    detail = analysis_db.get_run_detail(run_id)
    if detail is None:
        raise HTTPException(
            status_code=404, detail=f"Run '{run_id}' not found."
        )

    # TENANT GUARD
    if detail["run"]["company_id"] != user["company_id"]:
        raise HTTPException(
            status_code=404, detail=f"Run '{run_id}' not found."
        )

    return detail


@router.delete("/runs/{run_id}")
def delete_run(
    run_id: str,
    user=Depends(get_current_user),
):
    detail = analysis_db.get_run_detail(run_id)
    if detail is None or detail["run"]["company_id"] != user["company_id"]:
        raise HTTPException(
            status_code=404, detail=f"Run '{run_id}' not found."
        )

    analysis_db.delete_run(run_id)
    return {"status": "deleted", "run_id": run_id}
