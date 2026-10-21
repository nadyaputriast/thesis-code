from pydantic import BaseModel, Field
from typing import List, Dict


class CleaningReport(BaseModel):
    """
    Mirrors the `report` dict returned by
    app/core/preprocessing/data_cleaning.py's removed_invalid_records(),
    plus the duplicates count added by ClusteringService.execute_pipeline.
    Field names must match exactly -- see fahp_schema.py's docstring note
    on why response_model mismatches fail as an opaque 500, not a 400.
    """
    missing_required: int = Field(..., description="Rows dropped for a missing customer_id/date/amount.")
    non_numeric: int = Field(..., description="Rows dropped because amount_field could not be parsed as a number.")
    non_positive: int = Field(..., description="Rows dropped because amount_field was <= 0.")
    duplicates: int = Field(
        default=0,
        description="Duplicate row dropped, keeping the first occurence. Counted after invalid-record removal, before feature extraction."
    )

class ElbowPoint(BaseModel):
    k: int = Field(..., description="Number of clusters evaluated.")
    wcss: float = Field(..., description="Within-cluster sum of squares at k.")


class FeatureSetDetail(BaseModel):
    """
    One RFM or LRFM candidate's full result, as returned by
    ClusteringService._evaluate_feature_set().

    NOTE on `labels`: this is ONE entry PER CUSTOMER (cluster assignment
    index), not per cluster. For a large uploaded dataset this array can
    get long. It's included here because vikor_service.py's cluster-by-
    cluster loop needs to know which customers belong to which cluster,
    but if you find the /clustering/compare response getting unwieldy in
    testing, consider splitting labels out into its own endpoint later --
    that's a product decision, not something wired up here.
    """
    optimal_k: int = Field(..., description="k chosen by the elbow-point detector for this feature set.")
    silhouette_score: float = Field(..., description="Mean silhouette score at optimal_k.")
    wcss: float = Field(..., description="Within-cluster sum of squares at optimal_k.")
    centroids_raw: List[List[float]] = Field(
        ..., description="Cluster centroids, inverse-transformed back to raw business-scale units."
    )
    labels: List[int] = Field(
        ..., description="Cluster assignment (0..k-1) for every customer, in the same order as the "
                          "customer_ids this feature set was built from."
    )
    data_min: List[float] = Field(..., description="Global minimums of the raw features.")
    data_max: List[float] = Field(..., description="Global maximums of the raw features.")
    elbow_curve: List[ElbowPoint] = Field(default_factory=list)


class FeaturePreview(BaseModel):
    rfm: List[float]
    lrfm: List[float]


class PreprocessingSummary(BaseModel):
    input_transaction_count: int
    valid_transaction_count: int
    unique_transaction_count: int
    customer_count: int
    feature_preview: List[FeaturePreview] = Field(default_factory=list)


class ClusteringResponse(BaseModel):
    """
    Returned by POST /api/clustering/compare.

    Field names here must match the keys returned by
    ClusteringService.execute_pipeline() exactly (app/services/clustering_service.py).
    """
    status: str = Field(default="success")
    cleaning_report: CleaningReport = Field(..., description="Row-drop counts from pre-clustering data cleaning.")
    winning_model: str = Field(..., description="'RFM' or 'LRFM' -- whichever feature set scored higher silhouette. "
                                                  "Ties are broken in favor of RFM (see clustering_service.py).")
    winning_k: int = Field(..., description="Optimal k for the winning feature set.")
    winning_silhouette_score: float = Field(..., description="Silhouette score of the winning feature set.")
    centroids_raw: List[List[float]] = Field(
        ..., description="Centroids of the WINNING feature set only, in raw business-scale units "
                          "(this is a duplicate of rfm_details/lrfm_details' matching centroids_raw, "
                          "surfaced at the top level since vikor_service.py consumes exactly this)."
    )
    data_min: List[float] = Field(..., description="Global minimums for the winning model.")
    data_max: List[float] = Field(..., description="Global maximums for the winning model.")
    preprocessing: PreprocessingSummary
    rfm_details: FeatureSetDetail
    lrfm_details: FeatureSetDetail