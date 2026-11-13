"""Modified VIKOR orchestration (app/services/vikor_service.py)."""

import numpy as np
import pytest

from app.db import metadata_repo
from app.db.session_store import session_store
from app.services.vikor_service import (
    BASE_BETA,
    BASE_V,
    VikorService,
    _percentile_rank_normalize,
)


def _fixture_inputs(clustering_result, fahp_result):
    centroids = np.asarray(clustering_result["centroids_raw"], dtype=float)
    distribution = [
        np.asarray(values, dtype=float)
        for values in clustering_result["data_distribution"]
    ]
    return (
        np.asarray(metadata_repo.VIKOR_DECISION_MATRIX, dtype=float),
        np.asarray(fahp_result["vikor_weight_vector"], dtype=float),
        list(metadata_repo.VIKOR_CRITERIA_TYPES),
        centroids,
        np.asarray(metadata_repo.get_target_vectors_matrix("RFM"), dtype=float),
        np.asarray(clustering_result["data_min"], dtype=float),
        np.asarray(clustering_result["data_max"], dtype=float),
        distribution,
        list(metadata_repo.VIKOR_STRATEGY_LABELS),
    )


# ------------------------------------------------------- percentile transform

def test_percentile_rank_normalize_is_an_empirical_cdf():
    centroids = np.array([[10.0], [20.0], [35.0]])
    distribution = [[10.0, 20.0, 30.0, 40.0]]

    out = _percentile_rank_normalize(centroids, distribution)

    assert out.shape == (3, 1)
    assert out[:, 0].tolist() == pytest.approx([0.25, 0.5, 0.75])


def test_percentile_rank_normalize_counts_ties_with_side_right():
    out = _percentile_rank_normalize(
        np.array([[10.0]]), [[10.0, 10.0, 20.0]]
    )
    assert out[0, 0] == pytest.approx(2.0 / 3.0)


def test_percentile_rank_normalize_handles_multiple_features():
    centroids = np.array([[10.0, 2.0], [90.0, 8.0]])
    distribution = [[10.0, 50.0, 90.0], [2.0, 5.0, 8.0]]

    out = _percentile_rank_normalize(centroids, distribution)
    np.testing.assert_allclose(out, [[1 / 3, 1 / 3], [1.0, 1.0]])


def test_percentile_rank_normalize_rejects_bad_shapes():
    with pytest.raises(ValueError, match="2-D"):
        _percentile_rank_normalize(np.array([1.0, 2.0]), [[1.0], [2.0]])
    with pytest.raises(ValueError, match="NaN or Inf"):
        _percentile_rank_normalize(np.array([[np.nan]]), [[1.0]])
    with pytest.raises(ValueError, match="length must match"):
        _percentile_rank_normalize(np.array([[1.0, 2.0]]), [[1.0]])


def test_percentile_rank_normalize_empty_reference_yields_zero():
    out = _percentile_rank_normalize(np.array([[5.0]]), [[np.nan]])
    assert out[0, 0] == 0.0


# --------------------------------------------------------------- global VIKOR

def test_calculate_global_returns_a_full_ranking():
    matrix = np.asarray(metadata_repo.VIKOR_DECISION_MATRIX, dtype=float)
    weights = np.full(8, 0.125)
    labels = list(metadata_repo.VIKOR_STRATEGY_LABELS)

    result = VikorService.calculate_global(
        matrix, weights, metadata_repo.VIKOR_CRITERIA_TYPES, labels
    )

    assert result["v"] == BASE_V == 0.5
    assert result["beta"] == 0.0
    assert len(result["alternatives"]) == 6
    assert len(result["S"]) == len(result["R"]) == len(result["Q"]) == 6
    assert sorted(item["rank"] for item in result["alternatives"]) == list(
        range(1, 7)
    )
    assert set(result["compromise_solutions"]) <= set(range(6))

    for index, item in enumerate(result["alternatives"]):
        assert item["alternative_index"] == index
        assert item["alternative_label"] == labels[index]
        assert item["Q"] == pytest.approx(result["Q"][index])
        assert np.isfinite(item["S"])
        assert np.isfinite(item["R"])
        assert item["is_valid_compromise"] == (
            index in result["compromise_solutions"]
        )


def _valid_global_args():
    return (
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([0.5, 0.5]),
        ["benefit", "cost"],
        ["A", "B"],
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda a: (np.array([[1.0, 2.0]]), a[1], a[2], a[3]), "at least two"),
        (lambda a: (np.zeros((2, 0)), a[1], a[2], a[3]), "at least one criterion"),
        (
            lambda a: (np.array([[1.0, np.nan], [2.0, 1.0]]), a[1], a[2], a[3]),
            "NaN or Inf",
        ),
        (
            lambda a: (a[0], np.array([0.5]), a[2], a[3]),
            "weights must be a 1-D vector",
        ),
        (
            lambda a: (a[0], np.array([0.5, -0.5]), a[2], a[3]),
            "non-negative",
        ),
        (
            lambda a: (a[0], np.array([0.4, 0.4]), a[2], a[3]),
            "sum to",
        ),
        (
            lambda a: (a[0], a[1], ["benefit"], a[3]),
            "criteria_types has",
        ),
        (
            lambda a: (a[0], a[1], ["benefit", "profit"], a[3]),
            "only 'benefit' and 'cost'",
        ),
        (
            lambda a: (a[0], a[1], a[2], ["A"]),
            "alternative_labels has",
        ),
    ],
)
def test_calculate_global_validates_its_inputs(mutate, message):
    args = mutate(_valid_global_args())
    with pytest.raises(ValueError, match=message):
        VikorService.calculate_global(*args)


# --------------------------------------------------------------- pipeline

def test_execute_pipeline_ranks_every_cluster_and_caches_the_sweep(
    session_id, clustering_result, fahp_result
):
    (
        decision_matrix,
        weights,
        criteria_types,
        centroids,
        targets,
        data_min,
        data_max,
        distribution,
        labels,
    ) = _fixture_inputs(clustering_result, fahp_result)

    result = VikorService.execute_pipeline(
        session_id=session_id,
        decision_matrix=decision_matrix,
        weights=weights,
        criteria_types=criteria_types,
        centroids_raw=centroids,
        target_vectors=targets,
        data_min=data_min,
        data_max=data_max,
        data_distribution=distribution,
        alternative_labels=labels,
    )

    assert result["status"] == "success"
    assert result["v"] == BASE_V
    assert result["beta"] == BASE_BETA
    assert result["total_clusters"] == 2
    assert len(result["cluster_evaluations"]) == 2

    for cluster in result["cluster_evaluations"]:
        assert 0.0 <= min(cluster["centroid_norm"]) <= 1.0
        assert 0.0 <= max(cluster["centroid_norm"]) <= 1.0
        assert len(cluster["strategy_distances"]) == 6
        assert len(cluster["recommended_ranking"]) == 6
        assert sorted(
            item["rank"] for item in cluster["recommended_ranking"]
        ) == list(range(1, 7))
        for item in cluster["recommended_ranking"]:
            assert item["alternative_label"] == labels[item["alternative_index"]]

        sensitivity = cluster["sensitivity_analysis"]
        assert 0.0 <= sensitivity["trs_full_percent"] <= 100.0
        assert 0.0 <= sensitivity["trs_unique_percent"] <= 100.0
        assert sensitivity["baseline_v"] == 0.5
        assert sensitivity["baseline_beta"] == 0.0

    # The full 121-scenario sweep is cached for the sensitivity page.
    assert session_store.get(session_id, "stability_report:cluster_0")
    assert session_store.get(session_id, "stability_report:cluster_1")
    report = session_store.get(session_id, "stability_report:cluster_0")
    assert len(report["scenarios"]) == 121


def test_execute_pipeline_accepts_boundary_betas_and_labels_shorter_than_alternatives(
    session_id, clustering_result, fahp_result
):
    (
        decision_matrix,
        weights,
        criteria_types,
        centroids,
        targets,
        data_min,
        data_max,
        distribution,
        _,
    ) = _fixture_inputs(clustering_result, fahp_result)

    for beta in (0.0, 1.0):
        result = VikorService.execute_pipeline(
            session_id=session_id,
            decision_matrix=decision_matrix,
            weights=weights,
            criteria_types=criteria_types,
            centroids_raw=centroids,
            target_vectors=targets,
            data_min=data_min,
            data_max=data_max,
            data_distribution=distribution,
            alternative_labels=["Only one"],
            beta=beta,
        )
        assert result["beta"] == beta
        ranking = result["cluster_evaluations"][0]["recommended_ranking"]
        # The ranking is sorted by Q, so look the labelled alternative up by
        # index rather than assuming it came first.
        labelled = {item["alternative_index"]: item["alternative_label"] for item in ranking}
        assert labelled[0] == "Only one"
        assert all(label is None for index, label in labelled.items() if index > 0)


@pytest.mark.parametrize(
    ("beta", "message"),
    [
        ("not-a-number", "multiple of 0.1"),
        (float("nan"), "finite"),
        (float("inf"), "finite"),
        (1.5, "multiple of 0.1"),
        (-0.1, "multiple of 0.1"),
        (0.25, "multiple of 0.1"),
    ],
)
def test_execute_pipeline_rejects_off_grid_beta(
    session_id, clustering_result, fahp_result, beta, message
):
    (
        decision_matrix,
        weights,
        criteria_types,
        centroids,
        targets,
        data_min,
        data_max,
        distribution,
        labels,
    ) = _fixture_inputs(clustering_result, fahp_result)

    with pytest.raises(ValueError, match=message):
        VikorService.execute_pipeline(
            session_id=session_id,
            decision_matrix=decision_matrix,
            weights=weights,
            criteria_types=criteria_types,
            centroids_raw=centroids,
            target_vectors=targets,
            data_min=data_min,
            data_max=data_max,
            data_distribution=distribution,
            alternative_labels=labels,
            beta=beta,
        )
