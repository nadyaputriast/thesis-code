"""Literature constants and the FAHP hierarchy (app/db/metadata_repo.py).

These values are the contract between FAHP, VIKOR, the export workbook and the
frontend. A silent reorder here would attach weights to the wrong criteria, so
the tests assert structural invariants rather than duplicating the numbers.
"""

import numpy as np
import pytest

from app.db import metadata_repo as repo


def test_strategy_and_criteria_orders_stay_aligned():
    assert len(repo.VIKOR_STRATEGY_LABELS) == 6
    assert len(repo.VIKOR_DECISION_MATRIX) == 6
    assert len(repo.VIKOR_CRITERIA_LABELS) == 8
    assert len(repo.VIKOR_CRITERIA_TYPES) == 8
    assert all(
        len(row) == len(repo.VIKOR_CRITERIA_LABELS)
        for row in repo.VIKOR_DECISION_MATRIX
    )


def test_decision_matrix_is_in_rank_scale():
    matrix = np.asarray(repo.VIKOR_DECISION_MATRIX, dtype=float)
    # Rank scale 1..6: rank 1 is best for benefit and most dangerous for cost.
    assert matrix.min() >= 1.0
    assert matrix.max() <= 6.0
    assert np.all(matrix == np.round(matrix))
    assert len(set(repo.VIKOR_STRATEGY_LABELS)) == 6
    assert len(set(repo.VIKOR_CRITERIA_LABELS)) == 8


def test_criteria_types_are_only_benefit_or_cost():
    assert set(repo.VIKOR_CRITERIA_TYPES) <= {"benefit", "cost"}
    assert repo.VIKOR_CRITERIA_TYPES[:3] == ["benefit", "benefit", "benefit"]
    assert repo.VIKOR_CRITERIA_TYPES[3:6] == ["cost", "cost", "cost"]


@pytest.mark.parametrize(
    ("model", "n_features"),
    [("RFM", 3), ("LRFM", 4)],
)
def test_target_vectors_have_one_row_per_strategy(model, n_features):
    rows = repo.get_target_vectors_matrix(model)
    assert len(rows) == len(repo.VIKOR_STRATEGY_LABELS)
    assert all(len(row) == n_features for row in rows)
    assert all(0.0 <= value <= 1.0 for row in rows for value in row)


def test_target_vectors_follow_strategy_label_order():
    rfm = repo.get_target_vectors_matrix("RFM")
    for index, label in enumerate(repo.VIKOR_STRATEGY_LABELS):
        assert rfm[index] == repo.VIKOR_TARGET_VECTORS_RFM[label]

    lrfm = repo.get_target_vectors_matrix("LRFM")
    for index, label in enumerate(repo.VIKOR_STRATEGY_LABELS):
        assert lrfm[index] == repo.VIKOR_TARGET_VECTORS_LRFM[label]


@pytest.mark.parametrize("model", ["rfm", "LRFM ", "", "KMEANS", None])
def test_unknown_winning_model_is_rejected(model):
    with pytest.raises(ValueError, match="'RFM' or 'LRFM'"):
        repo.get_target_vectors_matrix(model)


def _leaf_labels(node: dict) -> list[str]:
    children = node.get("children") or []
    if not children:
        return [node["label"]]
    labels: list[str] = []
    for child in children:
        labels.extend(_leaf_labels(child))
    return labels


def test_hierarchy_leaves_match_vikor_columns_exactly():
    leaves = _leaf_labels(repo.FAHP_HIERARCHY_ROOT)
    assert sorted(leaves) == sorted(repo.VIKOR_CRITERIA_LABELS)
    assert len(leaves) == 8


def test_hierarchy_internal_nodes_have_square_reciprocal_matrices():
    def walk(node: dict) -> None:
        children = node.get("children") or []
        if not children:
            assert "matrix" not in node
            assert "comparisons" not in node
            return

        matrix = node["matrix"]
        n = len(children)
        assert len(matrix) == n
        assert all(len(row) == n for row in matrix)
        for i in range(n):
            assert matrix[i][i] == pytest.approx(1.0)
            for j in range(i + 1, n):
                assert matrix[i][j] > 0
                assert matrix[j][i] == pytest.approx(1.0 / matrix[i][j])
        for child in children:
            walk(child)

    walk(repo.FAHP_HIERARCHY_ROOT)


def test_hierarchy_has_five_main_criteria_and_named_subgroups():
    assert repo.FAHP_MAIN_CRITERIA_LABELS == [
        "Risiko",
        "Biaya",
        "Keuntungan",
        "Kemudahan",
        "Hubungan",
    ]
    assert len(repo.FAHP_RISIKO_SUBCRITERIA_LABELS) == 3
    assert len(repo.FAHP_HUBUNGAN_SUBCRITERIA_LABELS) == 2
    assert len(repo.FAHP_MAIN_CRITERIA_MATRIX) == 5
    assert len(repo.FAHP_RISIKO_SUBCRITERIA_MATRIX) == 3
    assert len(repo.FAHP_HUBUNGAN_SUBCRITERIA_MATRIX) == 2
