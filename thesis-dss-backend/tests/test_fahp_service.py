"""FAHP orchestration, hierarchy flattening and pairwise assembly (app/services/fahp_service.py)."""

import pytest

from app.db import metadata_repo
from app.schemas.fahp_schema import PairwiseComparison
from app.services.fahp_service import FAHPService


# ------------------------------------------------------- pairwise assembly

def test_build_intensity_matrix_from_comparison_objects():
    comparisons = [
        PairwiseComparison(i=0, j=1, intensity=3),
        PairwiseComparison(i=0, j=2, intensity=5, preferred="j"),
        PairwiseComparison(i=1, j=2, intensity=2),
    ]

    matrix = FAHPService.build_intensity_matrix_from_comparison(3, comparisons)

    assert matrix == [
        [1.0, 3.0, 1.0 / 5.0],
        [1.0, 1.0, 2.0],
        [1.0, 1.0, 1.0],
    ]


def test_build_intensity_matrix_defaults_preferred_to_i():
    comparison = PairwiseComparison(i=0, j=1, intensity=7)
    matrix = FAHPService.build_intensity_matrix_from_comparison(2, [comparison])
    assert matrix[0][1] == 7.0


def test_build_intensity_matrix_from_dicts():
    comparisons = [
        {"i": 0, "j": 1, "intensity": 4},
        {"i": 0, "j": 2, "intensity": 2, "preferred": "j"},
        {"i": 1, "j": 2, "intensity": 3, "preferred": "i"},
    ]

    matrix = FAHPService.build_intensity_matrix_from_comparison_dicts(3, comparisons)

    assert matrix[0][1] == 4.0
    assert matrix[0][2] == 0.5
    assert matrix[1][2] == 3.0
    assert matrix[1][0] == 1.0  # placeholder, never read by build_tfn_matrix


# ------------------------------------------------------------ flat pipeline

def test_execute_pipeline_returns_normalized_weights_in_input_order():
    result = FAHPService.execute_pipeline(
        intensity_matrix=metadata_repo.FAHP_MAIN_CRITERIA_MATRIX,
        criteria_labels=metadata_repo.FAHP_MAIN_CRITERIA_LABELS,
        matrix_format="crisp",
    )

    assert result["is_consistent"] is True
    assert result["consistency_ratio"] <= 0.1
    assert result["optimization_converged"] is True
    assert len(result["weights"]) == 5
    assert sum(entry["normalized"] for entry in result["weights"]) == pytest.approx(
        1.0, abs=1e-6
    )
    assert sorted(
        entry["criteria_index"] for entry in result["weights"]
    ) == list(range(5))
    assert sorted(entry["rank"] for entry in result["weights"]) == list(range(1, 6))
    for entry in result["weights"]:
        assert entry["label"] in metadata_repo.FAHP_MAIN_CRITERIA_LABELS
        # The ranked list must carry its original index; zipping it back to
        # the input labels would otherwise mis-attach weights.
        assert entry["label"] == metadata_repo.FAHP_MAIN_CRITERIA_LABELS[
            entry["criteria_index"]
        ]


def test_execute_pipeline_rejects_an_inconsistent_matrix():
    inconsistent = [
        [1.0, 9.0, 1 / 9],
        [1 / 9, 1.0, 9.0],
        [9.0, 1 / 9, 1.0],
    ]
    with pytest.raises(ValueError, match="inconsistent"):
        FAHPService.execute_pipeline(
            intensity_matrix=inconsistent,
            criteria_labels=["A", "B", "C"],
            matrix_format="crisp",
        )


def test_execute_pipeline_rejects_unknown_matrix_format():
    with pytest.raises(ValueError, match="matrix_format"):
        FAHPService.execute_pipeline([[1.0, 2.0], [0.5, 1.0]], matrix_format="raw")


def test_weights_by_label_maps_the_ranked_list():
    mapped = FAHPService._weights_by_label(
        {
            "weights": [
                {"label": "A", "normalized": 0.7},
                {"label": "B", "normalized": 0.3},
            ]
        }
    )
    assert mapped == {"A": 0.7, "B": 0.3}


# --------------------------------------------------------------- hierarchy

def test_solve_hierarchy_returns_a_leaf_weight_unchanged():
    assert FAHPService.solve_hierarchy(
        {"label": "Leaf", "children": []}, current_global_weight=0.3
    ) == {"Leaf": 0.3}


def test_solve_hierarchy_requires_a_matrix_or_comparisons_for_internal_nodes():
    node = {
        "label": "root",
        "children": [{"label": "A", "children": []}, {"label": "B", "children": []}],
    }
    with pytest.raises(ValueError, match="neither"):
        FAHPService.solve_hierarchy(node)


def test_solve_hierarchy_multiplies_local_weights_into_global_weights():
    node = {
        "label": "root",
        "children": [
            {
                "label": "Parent",
                "children": [{"label": "A", "children": []}, {"label": "B", "children": []}],
                "comparisons": [{"i": 0, "j": 1, "intensity": 3}],
            },
            {"label": "C", "children": []},
        ],
        "comparisons": [
            {"i": 0, "j": 1, "intensity": 2},
        ],
    }

    result = FAHPService.solve_hierarchy(node)

    assert set(result) == {"A", "B", "C"}
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-6)
    # A and B split Parent's weight; because A is preferred 3:1 over B it must
    # carry the larger share, and together they own everything C does not.
    assert result["A"] > result["B"]
    assert result["A"] + result["B"] == pytest.approx(1.0 - result["C"])


def test_run_full_pipeline_flattens_the_default_hierarchy():
    result = FAHPService.run_full_pipeline()

    assert sorted(result["weights_dict"]) == sorted(
        metadata_repo.VIKOR_CRITERIA_LABELS
    )
    assert result["criteria_labels"] == list(metadata_repo.VIKOR_CRITERIA_LABELS)
    assert len(result["vikor_weight_vector"]) == 8
    assert sum(result["vikor_weight_vector"]) == pytest.approx(1.0, abs=1e-6)
    assert set(result["consistency_log"]) == {"root", "Risiko", "Hubungan"}
    for level in result["consistency_log"].values():
        assert level["is_consistent"] is True
        assert level["CR"] <= 0.1


def test_run_full_pipeline_with_a_custom_tree_uses_its_own_label_order():
    custom = {
        "label": "root",
        "children": [{"label": "A", "children": []}, {"label": "B", "children": []}],
        "comparisons": [{"i": 0, "j": 1, "intensity": 3}],
    }

    result = FAHPService.run_full_pipeline(custom)

    assert set(result["weights_dict"]) == {"A", "B"}
    assert result["criteria_labels"] == ["A", "B"]
    assert sum(result["vikor_weight_vector"]) == pytest.approx(1.0, abs=1e-6)
    assert result["weights_dict"]["A"] > result["weights_dict"]["B"]
