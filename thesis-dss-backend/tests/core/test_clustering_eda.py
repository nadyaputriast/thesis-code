"""
Validation checkpoint — clustering EDA payload.

Covers the read-only Data profile additions:
  * Pearson correlations are symmetric, bounded, and have a unit diagonal.
  * A constant feature has an undefined correlation; it must become None,
    not a fabricated 0.0, so the UI can render "—".
  * Degenerate inputs return an empty matrix instead of raising.
  * The schema accepts None matrix entries and validates the date range.
"""

import os
import sys

import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.schemas.clustering_schema import DateRange, FeatureCorrelation
from app.services.clustering_service import _correlation_matrix

def test_correlation_matrix_is_symmetric_with_unit_diagonal():
    # Column 1 is an exact linear transform of column 0, so r == 1.
    values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    matrix = _correlation_matrix(values)

    assert matrix[0][0] == 1.0
    assert matrix[1][1] == 1.0
    assert matrix[0][1] == matrix[1][0] == 1.0


def test_correlation_matrix_marks_constant_feature_as_none():
    # Column 0 is constant: every correlation involving it is 0/0.
    values = np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])
    matrix = _correlation_matrix(values)

    assert matrix[0][0] is None
    assert matrix[0][1] is None
    assert matrix[1][0] is None
    assert matrix[1][1] == 1.0


def test_correlation_matrix_rejects_degenerate_inputs():
    assert _correlation_matrix(np.empty((0, 3))) == []
    assert _correlation_matrix(np.array([[1.0, 2.0]])) == []


def test_correlation_schema_accepts_none_entries():
    payload = FeatureCorrelation(
        features=["Recency", "Frequency"],
        matrix=[[1.0, None], [None, 1.0]],
    )

    assert payload.matrix[0][1] is None
    assert payload.matrix[1][0] is None


def test_date_range_schema():
    payload = DateRange(min="2024-01-01", max="2024-01-31", span_days=30)

    assert payload.min == "2024-01-01"
    assert payload.max == "2024-01-31"
    assert payload.span_days == 30


def test_feature_detail_serializer_keeps_feature_correlation():
    """
    Regression guard: _feature_detail_to_json() whitelists fields, so a new
    response field is silently dropped unless it is added there. The route
    builds the cached payload with this function, and a drop would make the
    Data profile show "unavailable" on every fresh run.
    """
    from app.services.clustering_job_service import _feature_detail_to_json

    correlation = {
        "features": ["Recency", "Frequency"],
        "matrix": [[1.0, None], [None, 1.0]],
    }
    detail = {
        "optimal_k": 2,
        "silhouette_score": 0.5,
        "silhouette_sampled": False,
        "silhouette_sample_size": None,
        "wcss": 10.0,
        "centroids_raw": np.array([[1.0, 2.0]]),
        "labels": np.array([0]),
        "cluster_sizes": [1],
        "data_min": np.array([0.0, 0.0]),
        "data_max": np.array([1.0, 1.0]),
        "k_range": {"min": 2, "max": 3},
        "elbow_curve": [{"k": 2, "wcss": 10.0}],
        "preprocessing_trace": {"features": []},
        "feature_correlation": correlation,
    }

    payload = _feature_detail_to_json(detail)

    assert payload["feature_correlation"] == correlation
