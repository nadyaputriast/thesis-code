from fastapi import APIRouter, Depends, Query

from app.api.errors import ApiError, assert_session_access
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user
from app.schemas.clustering_schema import (
    ClusteringJobStartResponse,
    ClusteringJobStatusResponse,
    ClusteringResponse,
)
from app.services.clustering_job_service import (
    get_active_clustering_job,
    get_clustering_job,
    start_clustering_job,
)

router = APIRouter(
    prefix="/api/clustering",
    tags=["Clustering"]
)


@router.post("/compare", response_model=ClusteringJobStartResponse)
def compare_clustering(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user=Depends(get_current_user),
):
    """
    Start the RFM vs LRFM K-Means++ comparison and return immediately.

    The preprocessing, RFM/LRFM extraction, k sweep and K-Means++ run in a
    background worker thread. The response is a job handle, not the result:
    poll GET /api/clustering/status/{job_id} until `status` is "completed"
    (then the full legacy payload is in `result`) or "failed" (then `error`
    explains why).

    This split exists because Cloudflare cuts synchronous origin requests at
    ~100 seconds with a 524, and this pipeline can take longer than that.
    """
    assert_session_access(session_id, user)

    raw_records = session_store.get(session_id, "raw_records")
    field_mapping = session_store.get(session_id, "field_mapping")

    if not raw_records or not field_mapping:
        raise ApiError(
            status_code=400,
            code="upload_missing",
            message=(
                "No uploaded data found for this session. Upload a transaction "
                "file before running the clustering comparison."
            ),
        )

    return start_clustering_job(
        session_id=session_id,
        company_id=user["company_id"],
        raw_records=raw_records,
        field_mapping=field_mapping,
    )


@router.get("/active", response_model=ClusteringJobStatusResponse)
def get_active_clustering_job_status(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user=Depends(get_current_user),
):
    """
    Return the pending/running job for this session, if any.

    A browser tab can attach to a run started in another tab without knowing
    the job id first. The id remains the polling handle; this endpoint only
    resolves it from the authenticated session.
    """
    assert_session_access(session_id, user)

    snapshot = get_active_clustering_job(
        session_id=session_id,
        company_id=user["company_id"],
    )
    if snapshot is None:
        raise ApiError(
            status_code=404,
            code="no_active_job",
            message=(
                "No clustering job is currently running for this session. "
                "Start the comparison first."
            ),
        )

    return snapshot


@router.get("/status/{job_id}", response_model=ClusteringJobStatusResponse)
def get_clustering_job_status(
    job_id: str,
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user=Depends(get_current_user),
):
    """Return the current job state, and the full result once completed."""
    assert_session_access(session_id, user)

    snapshot = get_clustering_job(
        job_id,
        session_id=session_id,
        company_id=user["company_id"],
    )
    if snapshot is None:
        raise ApiError(
            status_code=404,
            code="job_not_found",
            message=(
                f"Clustering job '{job_id}' was not found for this session. "
                f"It may have expired; start the comparison again."
            ),
        )

    return snapshot


@router.get("/result", response_model=ClusteringResponse)
def get_clustering_result(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user=Depends(get_current_user),
):
    """Retrieve the cached clustering result without re-running the pipeline."""
    assert_session_access(session_id, user)

    cached = session_store.get(session_id, "clustering_result")
    if cached is None:
        raise ApiError(
            status_code=404,
            code="result_not_ready",
            message=(
                f"No clustering result cached for session '{session_id}'. "
                f"Run the clustering comparison first."
            ),
        )

    return cached
