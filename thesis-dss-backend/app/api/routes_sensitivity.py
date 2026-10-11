from fastapi import APIRouter, Depends, HTTPException, Query
from app.schemas.sensitivity_schema import SensitivityResponse
from app.services.sensitivity_service import SensitivityService
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user

router = APIRouter(
    prefix="/api/sensitivity",
    tags=["Sensitivity Analysis"]
)

@router.get("/report", response_model=SensitivityResponse)
def get_sensitivity_report(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    cluster_index: int = Query(..., description="The cluster index to fetch the sensitivity heatmap for (e.g., 0)."),
    user = Depends(get_current_user)
):
    """
    Retrieves the 121-scenario sensitivity sweep (v and beta) for a specific cluster.
    Assumes POST /api/vikor/calculate has already been run for this session,
    which caches the heavy calculations automatically.
    """
    if not session_store.session_exists(session_id) or \
            not session_store.verify_ownership(session_id, user["company_id"]):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )

    clustering_result = session_store.get(session_id, "clustering_result")
    if clustering_result is not None:
        winning_k = clustering_result.get("winning_k")
        if winning_k is not None and not (0 <= cluster_index < winning_k):
            raise HTTPException(
                status_code=400,
                detail=f"cluster_index={cluster_index} out of range for "
                       f"this session (winning_k={winning_k}, valid range "
                       f"[0, {winning_k - 1}])."
            )

    try:
        # The SensitivityService handles cache retrieval internally
        result = SensitivityService.get_sensitivity_report(
            session_id=session_id,
            cluster_index=cluster_index
        )
        return result

    except ValueError as e:
        # Triggers if the cache is missing (e.g., /api/vikor/calculate wasn't run yet)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")
