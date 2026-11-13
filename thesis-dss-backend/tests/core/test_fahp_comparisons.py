"""
Contract tests for the live pairwise-comparison input path.

Why this file exists
--------------------
PairwiseComparison enforces i < j, so a frontend form can only ever submit
the upper triangle. Before `preferred` existed, `intensity` was an integer
1..9 with no direction, which made "criterion j is MORE important than i"
inexpressible -- even though the default matrices are full of 1/3, 1/5 and
1/7. The hierarchy route only worked because it sends a crisp `matrix`
instead of `comparisons`.

These tests pin the fixed contract:
    preferred="i" (default) -> a_ij = intensity
    preferred="j"           -> a_ij = 1 / intensity
and prove the comparisons path produces the same weights as the equivalent
crisp matrix.
"""

import os
import sys

import numpy as np
import pytest
from pydantic import ValidationError

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.api.errors import ApiError
from app.api.routes_fahp import _validate_hierarchy_labels
from app.core.fahp.tfn_conversion import build_tfn_matrix
from app.schemas.fahp_schema import CriteriaNode, PairwiseComparison
from app.services.fahp_service import FAHPService


def test_preferred_j_builds_reciprocal_entry():
    comparisons = [
        PairwiseComparison(i=0, j=1, intensity=3, preferred="j"),
        PairwiseComparison(i=0, j=2, intensity=5, preferred="i"),
        PairwiseComparison(i=1, j=2, intensity=2),
    ]

    matrix = FAHPService.build_intensity_matrix_from_comparison(3, comparisons)

    assert matrix[0][1] == 1.0 / 3.0
    assert matrix[1][0] == 1.0  # placeholder; build_tfn_matrix fills it
    assert matrix[0][2] == 5.0
    assert matrix[1][2] == 2.0


def test_comparison_dicts_honor_preferred():
    comparisons = [
        {"i": 0, "j": 1, "intensity": 3, "preferred": "j"},
        {"i": 0, "j": 2, "intensity": 5, "preferred": "i"},
        {"i": 1, "j": 2, "intensity": 2},  # omitted -> defaults to "i"
    ]

    matrix = FAHPService.build_intensity_matrix_from_comparison_dicts(3, comparisons)

    assert matrix[0][1] == 1.0 / 3.0
    assert matrix[0][2] == 5.0
    assert matrix[1][2] == 2.0


def test_fractional_upper_entry_builds_reciprocal_tfn():
    # a_01 = 1/3 means "criterion 1 is 3x more important than criterion 0".
    # The TFN for 1/3 is the reciprocal of the TFN for 3: (1/2, 1/1.5, 1/1).
    intensity = [
        [1.0, 1.0 / 3.0],
        [1.0, 1.0],
    ]

    l, m, u = build_tfn_matrix(intensity, 2, fill_lower=True)

    assert np.isclose(l[0, 1], 0.5)
    assert np.isclose(m[0, 1], 1.0 / 1.5)
    assert np.isclose(u[0, 1], 1.0)

    # Lower triangle is the reciprocal, i.e. the TFN for intensity 3.
    assert np.isclose(l[1, 0], 1.0)
    assert np.isclose(m[1, 0], 1.5)
    assert np.isclose(u[1, 0], 2.0)


def test_comparisons_path_matches_crisp_path_with_reversed_preference():
    # Perfectly consistent ratios from weights (0.3, 0.6, 0.1):
    #   a_01 = 0.3/0.6 = 0.5, a_02 = 0.3/0.1 = 3, a_12 = 0.6/0.1 = 6
    comparisons = [
        PairwiseComparison(i=0, j=1, intensity=2, preferred="j"),  # 0.5
        PairwiseComparison(i=0, j=2, intensity=3, preferred="i"),  # 3
        PairwiseComparison(i=1, j=2, intensity=6, preferred="i"),  # 6
    ]
    built = FAHPService.build_intensity_matrix_from_comparison(3, comparisons)

    crisp = np.array([
        [1.0,       0.5, 3.0],
        [2.0,       1.0, 6.0],
        [1.0 / 3.0, 1.0 / 6.0, 1.0],
    ])

    from_comparisons = FAHPService.execute_pipeline(
        built, ["A", "B", "C"], matrix_format="comparisons"
    )
    from_crisp = FAHPService.execute_pipeline(
        crisp, ["A", "B", "C"], matrix_format="crisp"
    )

    by_label_a = {w["label"]: w["normalized"] for w in from_comparisons["weights"]}
    by_label_b = {w["label"]: w["normalized"] for w in from_crisp["weights"]}

    for label in ("A", "B", "C"):
        assert np.isclose(by_label_a[label], by_label_b[label], atol=1e-9)

    assert np.isclose(
        from_comparisons["consistency_ratio"],
        from_crisp["consistency_ratio"],
        atol=1e-12,
    )


def test_single_child_group_is_rejected():
    # A one-criterion pairwise matrix is undefined. The SLSQP solver fails with
    # a confusing RuntimeError if this reaches the service, so the schema must
    # reject it at the API boundary.
    with pytest.raises(ValidationError, match="only one child"):
        CriteriaNode(
            label="A",
            comparisons=[],
            children=[{"label": "A1", "children": []}],
        )


def test_duplicate_hierarchy_labels_are_rejected():
    # The frontend blocks this, but the API is the contract: duplicate labels
    # would overwrite each other in run_full_pipeline's weights_dict.
    root = CriteriaNode(
        label="root",
        comparisons=[PairwiseComparison(i=0, j=1, intensity=1)],
        children=[
            {"label": "A", "children": []},
            {"label": "A", "children": []},
        ],
    )

    with pytest.raises(ApiError) as exc:
        _validate_hierarchy_labels(root)

    assert exc.value.code == "invalid_hierarchy"


def test_more_than_ten_children_is_rejected():
    # The RI table stops at n=10. Reject at the schema boundary instead of
    # letting the consistency check run out of table.
    with pytest.raises(ValidationError, match="Saaty RI"):
        CriteriaNode(
            label="A",
            comparisons=[],
            children=[{"label": f"C{i}", "children": []} for i in range(11)],
        )
