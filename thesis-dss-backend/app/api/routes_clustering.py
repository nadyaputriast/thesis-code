from fastapi import APIRouter, Depends, Query

from app.api.errors import ApiError, assert_session_access
from app.db.session_store import session_store
from app.dependencies.auth import get_current_user
from app.schemas.clustering_schema import ClusteringResponse
from app.services.clustering_service import ClusteringService

router = APIRouter(
    prefix="/api/clustering",
    tags=["Clustering"]
)


def _feature_detail_to_json(detail: dict) -> dict:
    """
    ClusteringService returns numpy arrays. Pydantic/FastAPI cannot serialize
    those, and the failure happens at RESPONSE time -- after the whole
    pipeline has already run. Convert explicitly here.
    """
    sample_size = detail.get("silhouette_sample_size")
    return {
        "optimal_k": int(detail["optimal_k"]),
        "elbow_k": int(detail.get("elbow_k", detail["optimal_k"])),
        "k_best_silhouette": int(detail.get("k_best_silhouette", detail["optimal_k"])),
        "k_selection_rule": str(detail.get("k_selection_rule", "elbow")),
        "silhouette_score": float(detail["silhouette_score"]),
        "silhouette_sampled": bool(detail.get("silhouette_sampled", False)),
        "silhouette_sample_size": int(sample_size) if sample_size is not None else None,
        "silhouette_curve": [
            {
                "k": int(point["k"]),
                "silhouette": float(point["silhouette"]),
                "sampled": bool(point.get("sampled", False)),
            }
            for point in detail.get("silhouette_curve", [])
        ],
        "wcss": float(detail["wcss"]),
        "centroids_raw": detail["centroids_raw"].tolist(),
        "labels": detail["labels"].tolist(),
        "cluster_sizes": [int(n) for n in detail.get("cluster_sizes", [])],
        "data_min": detail["data_min"].tolist(),
        "data_max": detail["data_max"].tolist(),
        "k_range": {
            "min": int(detail["k_range"]["min"]),
            "max": int(detail["k_range"]["max"]),
        },
        "elbow_curve": [
            {"k": int(point["k"]), "wcss": float(point["wcss"])}
            for point in detail["elbow_curve"]
        ],
        "preprocessing_trace": detail["preprocessing_trace"],
        # _correlation_matrix() already returns plain Python floats/None, so
        # this is JSON-serializable. Dropping it here would silently remove
        # the Data profile correlation on every fresh run.
        "feature_correlation": detail.get("feature_correlation"),
    }


@router.post("/compare", response_model=ClusteringResponse)
def compare_clustering(
    session_id: str = Query(..., description="Session ID returned by /api/upload."),
    user=Depends(get_current_user),
):
    """
    Run the RFM vs LRFM K-Means++ comparison on the raw records stored by
    /api/upload, and cache the winner's centroids/labels in the session for
    /api/vikor/calculate.

    Stages executed here: cleaning -> reduction -> transformation ->
    clustering. Data integration is not applicable (single input source)
    and is reported as such in `preprocessing.stages`.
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

    try:
        result = ClusteringService.execute_pipeline(
            records=raw_records,
            customer_id_field=field_mapping["customer_id_field"],
            date_field=field_mapping["date_field"],
            amount_field=field_mapping["amount_field"],
            transaction_id_field=field_mapping.get("transaction_id_field"),
            date_format=field_mapping.get("date_format"),
            transaction_type_field=field_mapping.get("transaction_type_field"),
            transaction_type_values=field_mapping.get("transaction_type_values"),
        )
    except ValueError as e:
        # Structural input problems the user can act on: too few customers,
        # nothing left after cleaning, unmappable dates, etc.
        raise ApiError(status_code=400, code="invalid_data", message=str(e)) from e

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

    session_store.set(session_id, "clustering_result", response_payload)
    return response_payload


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