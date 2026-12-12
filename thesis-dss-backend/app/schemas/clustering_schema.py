from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Union


class HistogramSummary(BaseModel):
    """Compact distribution payload for the preprocessing charts."""
    bin_edges: List[float]
    counts: List[int]
    mean: float
    std: float
    n: int


class DateRange(BaseModel):
    """Cleaned transaction-date span. Dates are ISO `YYYY-MM-DD` strings."""
    min: Optional[str] = None
    max: Optional[str] = None
    span_days: Optional[int] = Field(
        default=None,
        description="max - min in days. Zero means every transaction falls on one day.",
    )


class FeatureCorrelation(BaseModel):
    """
    Pearson correlation matrix of the raw feature values.

    `matrix[i][j]` is the correlation between `features[i]` and
    `features[j]`. An entry is None when the correlation is undefined, which
    happens when a feature is constant (0/0). The UI renders those as "—"
    instead of pretending the correlation is zero.
    """
    features: List[str]
    matrix: List[List[Optional[float]]]


class FeaturePreprocessingTrace(BaseModel):
    """
    Per-feature record of the transformation stage, in pipeline order:
    skewness -> optional log1p -> IQR winsorizing -> z-score.
    """
    feature: str
    skewness_before: float
    log1p_applied: bool
    skewness_after: float
    iqr_lower: Optional[float] = None
    iqr_upper: Optional[float] = None
    capped_count: int
    capped_percent: float
    mean_before_zscore: float
    std_before_zscore: float
    raw_min: float
    raw_max: float
    raw_mean: float
    histogram_before: Optional[HistogramSummary] = None
    histogram_after: Optional[HistogramSummary] = None


class PreprocessingTrace(BaseModel):
    log_method: str
    skewness_threshold: float
    skewness_rule: str
    iqr_factor: float
    features: List[FeaturePreprocessingTrace]


class CleaningReport(BaseModel):
    """
    Row-drop counts from the cleaning stage.

    `invalid_date` exists because unparseable dates used to escape cleaning
    and abort the run mid-feature-extraction. They are now dropped and
    counted here, like every other invalid row.
    """
    missing_required: int = Field(..., description="Rows dropped for a missing customer_id/date/amount.")
    invalid_date: int = Field(default=0, description="Rows dropped because the date could not be parsed.")
    non_numeric: int = Field(..., description="Rows dropped because amount_field was not a finite number.")
    non_positive: int = Field(..., description="Rows dropped because amount_field was <= 0.")
    duplicates: int = Field(
        default=0,
        description="Duplicate rows dropped, keeping the first occurrence. Counted BEFORE "
                    "row-level validation (the thesis notebook deduplicates first).",
    )
    transaction_type_filtered: int = Field(
        default=0,
        description="Rows excluded by the transaction-type selection (e.g. Refund/Withdrawal "
                    "when only Purchase is analysed). Zero when no type column was mapped.",
    )
    rows_after_transaction_filter: Optional[int] = Field(
        default=None,
        description="Rows left after the transaction-type selection, i.e. the input to "
                    "deduplication and validation.",
    )
    total_rows: int = Field(default=0, description="Rows received from the session (before cleaning).")
    kept_rows: int = Field(default=0, description="Rows that survived row-level validation.")
    dropped_rows: int = Field(default=0, description="Rows rejected by row-level validation.")
    dedupe_key: str = Field(default="all_columns", description="Column used for duplicate detection.")


class ElbowPoint(BaseModel):
    k: int = Field(..., description="Number of clusters evaluated.")
    wcss: float = Field(..., description="Within-cluster sum of squares at k.")


class KRange(BaseModel):
    min: int
    max: int


class SilhouettePoint(BaseModel):
    k: int = Field(..., description="Number of clusters.")
    silhouette: float = Field(..., description="Mean silhouette score of that partition.")
    sampled: bool = Field(
        default=False, description="True when scored on a stratified sample."
    )


class FeatureSetDetail(BaseModel):
    """
    One RFM or LRFM candidate's full result, as returned by
    ClusteringService._evaluate_feature_set().

    NOTE on `labels`: one entry per customer (cluster assignment index),
    not per cluster. It is required by vikor_service.py and the Excel
    export, which count customers per cluster.
    """
    optimal_k: int = Field(
        ...,
        description="k used by this feature set: the silhouette maximum by default "
                    "(CLUSTERING_K_SELECTION), else the elbow k. centroids_raw, labels "
                    "and cluster_sizes all refer to this k.",
    )
    elbow_k: Optional[int] = Field(
        default=None, description="k chosen by the chord-distance elbow detector (reported, not necessarily used)."
    )
    k_best_silhouette: Optional[int] = Field(
        default=None, description="k with the highest mean silhouette across the searched range."
    )
    k_selection_rule: Optional[str] = Field(
        default=None, description="'silhouette' or 'elbow' -- which rule produced optimal_k."
    )
    silhouette_score: float = Field(..., description="Mean silhouette score at optimal_k.")
    silhouette_curve: List[SilhouettePoint] = Field(
        default_factory=list,
        description="Mean silhouette per k, so the elbow and silhouette criteria can be compared "
                    "the way the thesis reports them.",
    )
    silhouette_sampled: bool = Field(
        default=False,
        description="True when the silhouette score was estimated on a stratified sample "
                    "(customer count above SILHOUETTE_SAMPLE_SIZE).",
    )
    silhouette_sample_size: Optional[int] = Field(
        default=None, description="Number of customers used for the silhouette evaluation."
    )
    wcss: float = Field(..., description="Within-cluster sum of squares at optimal_k.")
    centroids_raw: List[List[float]] = Field(
        ..., description="Cluster centroids, inverse-transformed back to raw business-scale units."
    )
    labels: List[int] = Field(
        ..., description="Cluster assignment (0..k-1) for every customer, in the same order as the "
                          "customer_ids this feature set was built from."
    )
    cluster_sizes: List[int] = Field(default_factory=list, description="Customer count per cluster.")
    data_min: List[float] = Field(..., description="Global minimums of the raw features.")
    data_max: List[float] = Field(..., description="Global maximums of the raw features.")
    k_range: KRange = Field(default_factory=lambda: KRange(min=3, max=10))
    elbow_curve: List[ElbowPoint] = Field(default_factory=list)
    preprocessing_trace: PreprocessingTrace
    feature_correlation: Optional[FeatureCorrelation] = Field(
        default=None,
        description="Pearson correlation of the raw feature values. Optional so cached "
                    "results produced before this field existed still validate.",
    )


class FeaturePreview(BaseModel):
    customer_id: Optional[str] = None
    rfm: List[float]
    lrfm: List[float]


class StageMetric(BaseModel):
    label: str
    value: Any


class StageReport(BaseModel):
    """
    One preprocessing stage, described generically so the UI does not need
    a bespoke component per step.
    """
    key: str
    title: str
    applied: bool
    summary: str
    rows_before: Optional[int] = None
    rows_after: Optional[int] = None
    metrics: List[StageMetric] = Field(default_factory=list)
    models: Optional[Dict[str, Any]] = None


class PreprocessingSummary(BaseModel):
    input_transaction_count: int
    selected_transaction_count: Optional[int] = Field(
        default=None,
        description="Rows that survived the transaction-type selection. Equals "
                    "input_transaction_count when no type column was mapped.",
    )
    transaction_type_filtered_count: int = Field(
        default=0, description="Rows removed by the transaction-type selection."
    )
    transaction_filter: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Selection report: field, allowed values, rows before/after and the "
                    "value distribution found in the file.",
    )
    valid_transaction_count: int

    duplicate_transaction_count: int = 0
    unique_transaction_count: int
    transaction_count_after_deduplication: int
    customer_count: int
    reference_date: Optional[str] = Field(
        default=None,
        description="Anchor date for Recency, i.e. the latest transaction date in the file.",
    )
    reference_date_source: Optional[str] = Field(
        default=None, description="'explicit' or 'latest transaction in the file'."
    )
    date_range: Optional[DateRange] = Field(
        default=None,
        description="Min/max transaction dates after cleaning. Optional for cached results.",
    )
    reduction: Dict[str, Union[int, float]] = Field(
        default_factory=dict,
        description="Counts of rows/features at each stage of the pipeline.",
    )
    feature_preview: List[FeaturePreview] = Field(default_factory=list)
    stages: List[StageReport] = Field(default_factory=list)
    timings: Dict[str, float] = Field(
        default_factory=dict,
        description="Server-side wall-clock milliseconds per pipeline stage.",
    )


class ClusteringResponse(BaseModel):
    """
    The completed clustering payload.

    Returned under ``result`` by GET /api/clustering/status/{job_id}, and
    directly by GET /api/clustering/result. Field names must match the keys
    returned by ClusteringService.execute_pipeline() exactly.
    """
    status: str = Field(default="success")
    cleaning_report: CleaningReport = Field(..., description="Row-drop counts from pre-clustering data cleaning.")
    winning_model: str = Field(..., description="'RFM' or 'LRFM' -- whichever feature set scored higher silhouette. "
                                                  "Ties are broken in favor of RFM (see clustering_service.py).")
    winning_k: int = Field(..., description="Optimal k for the winning feature set.")
    winning_silhouette_score: float = Field(..., description="Silhouette score of the winning feature set.")
    centroids_raw: List[List[float]] = Field(
        ..., description="Centroids of the WINNING feature set only, in raw business-scale units "
                          "(consumed by vikor_service.py)."
    )
    data_min: List[float] = Field(
        ..., description="Raw population minimum per winning-model feature. "
                        "VIKOR min-max scales centroids with these (POP_MIN in the thesis notebook)."
    )
    data_max: List[float] = Field(
        ..., description="Raw population maximum per winning-model feature. "
                        "VIKOR min-max scales centroids with these (POP_MAX in the thesis notebook)."
    )
    preprocessing: PreprocessingSummary
    rfm_details: FeatureSetDetail
    lrfm_details: FeatureSetDetail


class ClusteringJobStartResponse(BaseModel):
    """Immediate response from POST /api/clustering/compare.

    The run itself continues in a worker thread; `job_id` is the handle the
    browser polls through GET /api/clustering/status/{job_id}.
    """

    job_id: str
    session_id: str
    status: str = Field(
        ..., description="'pending' or 'running' when the job was accepted."
    )
    step: str = Field(..., description="Current pipeline stage identifier.")
    progress_percent: int = Field(..., ge=0, le=100)
    message: str
    created_at: float
    updated_at: float


class ClusteringJobStatusResponse(ClusteringJobStartResponse):
    """Polled status. `result` is present only once status is 'completed'."""

    error: Optional[str] = Field(
        default=None, description="Human-readable failure reason when status is 'failed'."
    )
    result: Optional[ClusteringResponse] = Field(
        default=None,
        description="The exact legacy clustering payload, returned once complete.",
    )
    finished_at: Optional[float] = None
