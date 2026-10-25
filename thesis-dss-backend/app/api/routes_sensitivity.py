import logging

from fastapi import APIRouter, Depends, Query

from app.api.errors import ApiError, assert_session_access
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user
from app.schemas.sensitivity_schema import SensitivityResponse
from app.services.sensitivity_service import SensitivityService

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/sensitivity",
    tags=["Sensitivity Analysis"]
)

@router.get("/report", response_model=SensitivityResponse)
def get_sensitivity_report(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    cluster_index: int = Query(
        ..., description="Cluster index to fetch the sensitivity heatmap for (e.g. 0)."
    ),
    user=Depends(get_current_user),
):
    """
    Return the cached 121-scenario (v, beta) sweep for one cluster.

    This endpoint is a pure cache read: the sweep is computed by
    POST /api/vikor/calculate. Requiring `vikor_result` up front turns
    "you skipped a step" into a precise 404 instead of a generic 400 that
    blames a missing cache.
    """
    assert_session_access(session_id, user)

    if session_store.get(session_id, "vikor_result") is None:
        raise ApiError(
            status_code=404,
            code="result_not_ready",
            message=(
                f"No VIKOR result cached for session '{session_id}', so there is "
                f"no sensitivity sweep to read. Run POST /api/vikor/calculate first."
            ),
        )

    clustering_result = session_store.get(session_id, "clustering_result") or {}
    winning_k = clustering_result.get("winning_k")
    if winning_k is not None and not (0 <= cluster_index < winning_k):
        raise ApiError(
            status_code=400,
            code="cluster_out_of_range",
            message=(
                f"cluster_index={cluster_index} is out of range for this session "
                f"(winning_k={winning_k}, valid range [0, {winning_k - 1}])."
            ),
        )

    try:
        return SensitivityService.get_sensitivity_report(
            session_id=session_id,
            cluster_index=cluster_index,
        )
    except ValueError as exc:
        # Cache present for the session but not for this cluster, or the
        # service was asked to recompute without the data to do so.
        raise ApiError(
            status_code=400,
            code="invalid_input",
            message=str(exc),
        ) from exc
    except Exception as exc:  # noqa: BLE001 - converted to a stable contract
        logger.exception(
            "Sensitivity report failed for session %s cluster %s",
            session_id,
            cluster_index,
        )
        raise ApiError(
            status_code=500,
            code="internal_error",
            message=(
                "Failed to build the sensitivity report. This is a server-side "
                "failure; check the server log for the traceback."
            ),
        ) from exc
