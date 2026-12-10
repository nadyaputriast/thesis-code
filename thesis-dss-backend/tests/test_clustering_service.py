"""Clustering orchestration (app/services/clustering_service.py).

The mathematics is covered by tests/core/. These tests assert the service
contract: input validation, stage reporting, and the shape of the payload the
routes and VIKOR consume.
"""

import numpy as np
import pytest

from app.config import settings
from app.services.clustering_service import (
    FEATURE_NAMES,
    MIN_CUSTOMERS,
    ClusteringService,
    _correlation_matrix,
    _histogram,
)


@pytest.fixture()
def fast_clustering(monkeypatch):
    """Small, deterministic search so full-pipeline tests stay quick."""
    monkeypatch.setattr(settings, "CLUSTERING_K_MIN", 2)
    monkeypatch.setattr(settings, "CLUSTERING_K_MAX", 4)  # elbow needs >= 3 k's
    monkeypatch.setattr(settings, "CLUSTERING_N_INIT", 1)
    monkeypatch.setattr(settings, "SILHOUETTE_SAMPLE_SIZE", 0)


# ------------------------------------------------------------------ helpers

def test_histogram_summarises_finite_values():
    values = np.array([1.0, 1.0, 2.0, 2.0, 3.0, np.nan, np.inf])
    histogram = _histogram(values, bins=5)

    assert sum(histogram["counts"]) == 5
    assert histogram["n"] == 5
    assert histogram["mean"] == pytest.approx(1.8)
    assert histogram["std"] == pytest.approx(np.std([1, 1, 2, 2, 3]))


def test_histogram_of_all_non_finite_values_is_empty():
    histogram = _histogram(np.array([np.nan, np.inf, -np.inf]))
    assert histogram == {
        "bin_edges": [],
        "counts": [],
        "mean": 0.0,
        "std": 0.0,
        "n": 0,
    }


def test_correlation_matrix_of_independent_features():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(20, 3))
    correlation = _correlation_matrix(values)

    assert len(correlation) == 3
    assert all(len(row) == 3 for row in correlation)
    for i in range(3):
        assert correlation[i][i] == pytest.approx(1.0)


def test_correlation_matrix_marks_constant_features_as_undefined():
    values = np.column_stack(
        [np.ones(10), np.arange(10, dtype=float)]
    )
    correlation = _correlation_matrix(values)

    # Every pair involving the constant feature is undefined, including its
    # own diagonal. The non-constant feature still correlates 1.0 with itself.
    assert correlation[0] == [None, None]
    assert correlation[1][0] is None
    assert correlation[1][1] == pytest.approx(1.0)


def test_correlation_matrix_rejects_degenerate_input():
    assert _correlation_matrix(np.array([1.0, 2.0])) == []
    assert _correlation_matrix(np.array([[1.0]])) == []


def test_transformation_summary_whitelists_the_ui_fields():
    summary = ClusteringService._transformation_summary(
        {
            "k_range": {"min": 2, "max": 4},
            "silhouette_sampled": True,
            "silhouette_sample_size": 500,
            "preprocessing_trace": {"features": [{"feature": "Recency"}]},
            "something_else": "ignored",
        }
    )
    assert summary == {
        "k_range": {"min": 2, "max": 4},
        "silhouette_sampled": True,
        "silhouette_sample_size": 500,
        "features": [{"feature": "Recency"}],
    }


# --------------------------------------------------------- feature-set stage

def test_evaluate_feature_set_rejects_too_few_customers():
    with pytest.raises(ValueError, match=f"At least {MIN_CUSTOMERS}"):
        ClusteringService._evaluate_feature_set(
            np.arange(MIN_CUSTOMERS - 1, dtype=float).reshape(-1, 1),
            ["Only"],
        )


def test_evaluate_feature_set_rejects_feature_name_mismatch():
    with pytest.raises(ValueError, match="Feature names length"):
        ClusteringService._evaluate_feature_set(
            np.arange(20, dtype=float).reshape(10, 2),
            ["One"],
        )


def test_evaluate_feature_set_returns_a_complete_feature_detail(fast_clustering):
    rng = np.random.default_rng(4)
    X_raw = rng.uniform(1.0, 100.0, size=(15, 3))

    result = ClusteringService._evaluate_feature_set(X_raw, FEATURE_NAMES["RFM"])

    assert 2 <= result["optimal_k"] <= 4
    assert isinstance(result["silhouette_score"], float)
    assert result["silhouette_sampled"] is False
    assert result["silhouette_sample_size"] is None
    assert np.isfinite(result["wcss"])

    assert np.asarray(result["centroids_raw"]).shape == (result["optimal_k"], 3)
    assert len(result["labels"]) == 15
    assert sum(result["cluster_sizes"]) == 15
    assert np.asarray(result["data_min"]).shape == (3,)
    assert np.asarray(result["data_max"]).shape == (3,)
    # VIKOR scales centroids with the RAW population bounds (POP_MIN/POP_MAX
    # in the notebook), not the IQR-capped extremes.
    np.testing.assert_allclose(result["data_min"], X_raw.min(axis=0))
    np.testing.assert_allclose(result["data_max"], X_raw.max(axis=0))
    assert "data_distribution" not in result

    assert result["k_range"] == {"min": 2, "max": 4}
    assert len(result["elbow_curve"]) == 3
    assert len(result["silhouette_curve"]) == 3
    assert result["elbow_k"] in {2, 3, 4}
    assert result["k_best_silhouette"] in {2, 3, 4}
    trace = result["preprocessing_trace"]
    assert trace["log_method"] == "log1p"
    assert [entry["feature"] for entry in trace["features"]] == FEATURE_NAMES["RFM"]
    for entry in trace["features"]:
        assert set(entry) >= {
            "skewness_before",
            "log1p_applied",
            "skewness_after",
            "iqr_lower",
            "iqr_upper",
            "capped_count",
            "capped_percent",
            "mean_before_zscore",
            "std_before_zscore",
            "raw_min",
            "raw_max",
            "raw_mean",
            "histogram_before",
            "histogram_after",
        }
    assert result["feature_correlation"]["features"] == FEATURE_NAMES["RFM"]


def test_evaluate_both_models_respects_the_parallel_switch(monkeypatch):
    calls: list[str] = []

    def fake_evaluate(matrix, names):
        calls.append(names[0])
        return {"names": list(names)}

    monkeypatch.setattr(
        ClusteringService, "_evaluate_feature_set", staticmethod(fake_evaluate)
    )

    monkeypatch.setattr(settings, "CLUSTERING_PARALLEL_MODELS", False)
    rfm, lrfm = ClusteringService._evaluate_both_models(
        np.zeros((12, 3)), np.zeros((12, 4))
    )
    assert rfm["names"] == FEATURE_NAMES["RFM"]
    assert lrfm["names"] == FEATURE_NAMES["LRFM"]
    assert calls == ["Recency", "Length"]

    calls.clear()
    monkeypatch.setattr(settings, "CLUSTERING_PARALLEL_MODELS", True)
    rfm, lrfm = ClusteringService._evaluate_both_models(
        np.zeros((12, 3)), np.zeros((12, 4))
    )
    assert rfm["names"] == FEATURE_NAMES["RFM"]
    assert lrfm["names"] == FEATURE_NAMES["LRFM"]
    assert sorted(calls) == sorted(["Recency", "Length"])


# ------------------------------------------------------------ full pipeline

def test_execute_pipeline_rejects_no_records():
    with pytest.raises(ValueError, match="no transaction rows"):
        ClusteringService.execute_pipeline(
            records=[],
            customer_id_field="Customer ID",
            date_field="Transaction Date",
            amount_field="Transaction Amount",
        )


def test_execute_pipeline_rejects_too_few_customers(make_records):
    with pytest.raises(ValueError, match="At least 10 customers"):
        ClusteringService.execute_pipeline(
            records=make_records(5),
            customer_id_field="Customer ID",
            date_field="Transaction Date",
            amount_field="Transaction Amount",
            transaction_id_field="Transaction ID",
        )


def test_execute_pipeline_returns_the_route_payload(fast_clustering, make_records):
    records = make_records(20)

    result = ClusteringService.execute_pipeline(
        records=records,
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field="Transaction ID",
    )

    assert result["winning_model"] in {"RFM", "LRFM"}
    assert result["winning_k"] >= 2
    assert set(result) >= {
        "cleaning_report",
        "preprocessing",
        "winning_model",
        "winning_k",
        "winning_silhouette_score",
        "centroids_raw",
        "data_min",
        "data_max",
        "rfm_details",
        "lrfm_details",
    }

    cleaning = result["cleaning_report"]
    assert cleaning["dedupe_key"] == "Transaction ID"
    assert cleaning["total_rows"] == len(records)
    assert (
        cleaning["missing_required"]
        + cleaning["invalid_date"]
        + cleaning["non_numeric"]
        + cleaning["non_positive"]
        == cleaning["dropped_rows"]
    )

    preprocessing = result["preprocessing"]
    assert preprocessing["input_transaction_count"] == len(records)
    assert preprocessing["customer_count"] == 20
    assert preprocessing["reduction"]["customer_feature_rows"] == 20
    assert preprocessing["reduction"]["rfm_feature_count"] == 3
    assert preprocessing["reduction"]["lrfm_feature_count"] == 4
    assert len(preprocessing["feature_preview"]) == 10
    assert [stage["key"] for stage in preprocessing["stages"]] == [
        "cleaning",
        "integration",
        "reduction",
        "transformation",
    ]
    integration = preprocessing["stages"][1]
    assert integration["applied"] is False
    assert integration["metrics"] == []
    assert set(preprocessing["timings"]) == {
        "selection_ms",
        "cleaning_ms",
        "feature_extraction_ms",
        "clustering_ms",
        "total_ms",
    }

    winning = result[result["winning_model"].lower() + "_details"]
    assert len(winning["labels"]) == 20
    assert sum(winning["cluster_sizes"]) == 20
    assert np.asarray(result["centroids_raw"]).shape[1] == (
        3 if result["winning_model"] == "RFM" else 4
    )


def test_k_selection_follows_the_configured_rule(fast_clustering, monkeypatch):
    """Default: silhouette maximum. CLUSTERING_K_SELECTION=elbow: chord detector."""
    rng = np.random.default_rng(7)
    X_raw = rng.uniform(1.0, 100.0, size=(40, 3))

    result = ClusteringService._evaluate_feature_set(X_raw, FEATURE_NAMES["RFM"])
    assert result["optimal_k"] == result["k_best_silhouette"]
    assert result["k_selection_rule"] == "silhouette"
    assert [point["k"] for point in result["silhouette_curve"]] == [2, 3, 4]
    assert result["silhouette_score"] == pytest.approx(
        max(point["silhouette"] for point in result["silhouette_curve"])
    )

    monkeypatch.setattr(settings, "CLUSTERING_K_SELECTION", "elbow")
    elbow_result = ClusteringService._evaluate_feature_set(X_raw, FEATURE_NAMES["RFM"])
    assert elbow_result["optimal_k"] == elbow_result["elbow_k"]
    assert elbow_result["k_selection_rule"] == "elbow"


# --------------------------------------------------- transaction-type filter

def _typed_records(make_records, types=("Purchase", "Refund", "Withdrawal")):
    records = make_records(20)
    for index, row in enumerate(records):
        row["Transaction Type"] = types[index % len(types)]
    return records


def test_execute_pipeline_keeps_only_the_selected_transaction_type(
    fast_clustering, make_records
):
    records = _typed_records(make_records)
    purchases = [row for row in records if row["Transaction Type"] == "Purchase"]

    result = ClusteringService.execute_pipeline(
        records=records,
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field="Transaction ID",
        transaction_type_field="Transaction Type",
        transaction_type_values=["Purchase"],
    )

    cleaning = result["cleaning_report"]
    assert cleaning["transaction_type_filtered"] == len(records) - len(purchases)
    assert cleaning["rows_after_transaction_filter"] == len(purchases)
    assert cleaning["total_rows"] == len(purchases)

    preprocessing = result["preprocessing"]
    assert preprocessing["input_transaction_count"] == len(records)
    assert preprocessing["selected_transaction_count"] == len(purchases)
    assert preprocessing["transaction_type_filtered_count"] == (
        len(records) - len(purchases)
    )
    transaction_filter = preprocessing["transaction_filter"]
    assert transaction_filter["field"] == "Transaction Type"
    assert transaction_filter["allowed_values"] == ["Purchase"]
    assert transaction_filter["value_counts"]["Purchase"] == len(purchases)
    assert transaction_filter["value_counts"]["Refund"] > 0

    assert [stage["key"] for stage in preprocessing["stages"]] == [
        "selection",
        "cleaning",
        "integration",
        "reduction",
        "transformation",
    ]
    selection = preprocessing["stages"][0]
    assert selection["rows_before"] == len(records)
    assert selection["rows_after"] == len(purchases)

    # Only purchases reach the customer aggregate, so the customer count is the
    # number of distinct customers that have at least one purchase.
    expected_customers = len({row["Customer ID"] for row in purchases})
    assert preprocessing["customer_count"] == expected_customers


def test_execute_pipeline_without_a_type_column_keeps_every_row(
    fast_clustering, make_records
):
    records = make_records(20)
    result = ClusteringService.execute_pipeline(
        records=records,
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field="Transaction ID",
    )
    assert result["preprocessing"]["transaction_filter"] is None
    assert result["preprocessing"]["selected_transaction_count"] == len(records)
    assert [stage["key"] for stage in result["preprocessing"]["stages"]][0] == "cleaning"


def test_execute_pipeline_rejects_a_type_filter_that_matches_nothing(
    fast_clustering, make_records
):
    records = _typed_records(make_records)
    for row in records:
        row["Transaction Type"] = "Refund"

    with pytest.raises(ValueError, match="No row has Transaction Type"):
        ClusteringService.execute_pipeline(
            records=records,
            customer_id_field="Customer ID",
            date_field="Transaction Date",
            amount_field="Transaction Amount",
            transaction_id_field="Transaction ID",
            transaction_type_field="Transaction Type",
            transaction_type_values=["Purchase"],
        )


def test_execute_pipeline_deduplicates_before_validating(fast_clustering, make_records):
    """Notebook order: remove_duplicates -> removed_invalid_records.

    A duplicated row with an unparseable date must be reported as ONE duplicate,
    not as two invalid rows, or the cleaning table stops reconciling.
    """
    records = make_records(12)
    broken = dict(records[0])
    broken["Transaction ID"] = "BAD-1"
    broken["Transaction Date"] = "not-a-date"
    records.extend([broken, dict(broken)])

    result = ClusteringService.execute_pipeline(
        records=records,
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field="Transaction ID",
    )
    cleaning = result["cleaning_report"]
    assert cleaning["duplicates"] == 1
    assert cleaning["invalid_date"] == 1
    assert cleaning["rows_after_transaction_filter"] == len(records)
    assert (
        cleaning["missing_required"]
        + cleaning["invalid_date"]
        + cleaning["non_numeric"]
        + cleaning["non_positive"]
        == cleaning["dropped_rows"]
    )


def test_rfm_wins_a_silhouette_tie(make_records, monkeypatch, fast_clustering):
    """Occam's razor: equal scores must not prefer the extra LRFM dimension."""
    real_evaluate = ClusteringService._evaluate_feature_set

    def same_score(matrix, names):
        result = real_evaluate(matrix, names)
        result["silhouette_score"] = 0.42
        return result

    monkeypatch.setattr(
        ClusteringService, "_evaluate_feature_set", staticmethod(same_score)
    )

    result = ClusteringService.execute_pipeline(
        records=make_records(20),
        customer_id_field="Customer ID",
        date_field="Transaction Date",
        amount_field="Transaction Amount",
        transaction_id_field="Transaction ID",
    )
    assert result["winning_model"] == "RFM"
    assert result["winning_k"] == result["rfm_details"]["optimal_k"]
