from fastapi import APIRouter, Depends, HTTPException, Query

from app.schemas.clustering_schema import ClusteringResponse
from app.services.clustering_service import ClusteringService
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user

router = APIRouter(
    prefix="/api/clustering",
    tags=["Clustering"]
)


def _feature_detail_to_json(detail: dict) -> dict:
    """
    ClusteringService returns centroids_raw and labels as np.ndarray.
    Pydantic response models cannot serialize numpy arrays directly --
    FastAPI raises a validation error at RESPONSE time (after your
    service already did all the work), not at request time, which is a
    confusing place to discover this. Convert explicitly here.
    """
    return {
        "optimal_k": int(detail["optimal_k"]),
        "silhouette_score": float(detail["silhouette_score"]),
        "wcss": float(detail["wcss"]),
        "centroids_raw": detail["centroids_raw"].tolist(),
        "labels": detail["labels"].tolist(),
        "data_min": detail["data_min"].tolist(),
        "data_max": detail["data_max"].tolist(),
        "elbow_curve": [
            {"k": int(point["k"]), "wcss": float(point["wcss"])}
            for point in detail["elbow_curve"]
        ],
    }


@router.post("/compare", response_model=ClusteringResponse)
def compare_clustering(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user = Depends(get_current_user),
):
    """
    Runs the RFM vs LRFM K-Means++ comparison on the raw records stored
    by /api/upload, and caches the winner's centroids/labels in the
    session under "clustering_result" so routes_vikor.py can pull
    `centroids_raw` from there directly (per
    backend_roadmap_implementation.md A2.4), instead of the frontend
    having to re-send the full centroid matrix on every later call.
    """
    if not session_store.session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )

    if not session_store.verify_ownership(session_id, user["company_id"]):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )

    raw_records = session_store.get(session_id, "raw_records")
    field_mapping = session_store.get(session_id, "field_mapping")

    if raw_records is None or field_mapping is None:
        raise HTTPException(
            status_code=400,
            detail="No uploaded data found for this session. Call /api/upload before "
                   "/api/clustering/compare."
        )

    try:
        result = ClusteringService.execute_pipeline(
            records=raw_records,
            customer_id_field=field_mapping["customer_id_field"],
            date_field=field_mapping["date_field"],
            amount_field=field_mapping["amount_field"],
            transaction_id_field=field_mapping.get("transaction_id_field")
        )

        response_payload = {
            "status": "success",
            "cleaning_report": result["cleaning_report"],
            "winning_model": result["winning_model"],
            "winning_k": result["winning_k"],
            "winning_silhouette_score": result["winning_silhouette_score"],
            "centroids_raw": result["centroids_raw"].tolist(),
            "data_min": result["data_min"].tolist(),
            "data_max": result["data_max"].tolist(),
            "preprocessing": result["preprocessing"],
            "rfm_details": _feature_detail_to_json(result["rfm_details"]),
            "lrfm_details": _feature_detail_to_json(result["lrfm_details"]),
        }

        # Cache the JSON-safe (list-based) version. Downstream services
        # (vikor_service.py) call np.asarray(...) on whatever they pull
        # out of the session anyway, so plain lists work fine there --
        # no need to keep a separate numpy copy around in memory.
        session_store.set(session_id, "clustering_result", response_payload)

        return response_payload

    except ValueError as e:
        # Covers: "Insufficient data to perform meaningful clustering"
        # (< 10 rows after cleaning), "No valid records remain after
        # cleaning", and any other structural input problem.
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")


@router.get("/result", response_model=ClusteringResponse)
def get_clustering_result(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user = Depends(get_current_user)
):
    """Retrieve the cached clustering result without re-running the pipeline."""
    if not session_store.session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )

    if not session_store.verify_ownership(session_id, user["company_id"]):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or expired. Call /api/upload first."
        )
            
    cached = session_store.get(session_id, "clustering_result")
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail=f"No clustering result cached for session '{session_id}'. "
                   f"Call POST /api/clustering/compare first."
        )

    return cached