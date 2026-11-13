import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.vikor.decision_matrix import (
    normalize_decision_matrix,
    get_best_and_worst_per_criterion,
)
from app.core.vikor.compromise_index import (
    compute_utility_measure,
    compute_regret_measure,
    compute_compromise_index,
    rank_alternatives,
)
from app.core.vikor.modified_vikor import (
    modified_vikor, 
    validate_compromise_solution
)
from app.core.vikor.sensitivity_metric import find_scenario
from app.db import metadata_repo
from app.db.session_store import session_store
from app.services.vikor_service import VikorService

def assert_true(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    return cond

def assert_close(actual, expected, tol, label):
    actual = np.array(actual, dtype=float)
    expected = np.array(expected, dtype=float)
    diff = np.max(np.abs(actual - expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: max|actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol

def test_decision_matrix_normalization_fix():
    """
    normalize_decision_matrix() takes RANK-scale input (1..m), not raw scores.

    Contract enforced by the docstring in app/core/vikor/decision_matrix.py:
      benefit: rank 1 = best  -> best value = min(column)
      cost:    rank 1 = worst -> best value = max(column)

    This test used to feed raw performance scores (benefit 10/15/20,
    cost 80/60/40) and expect "higher benefit is better". That expectation
    is the exact inversion the function warns about, and it contradicted
    metadata_repo.VIKOR_DECISION_MATRIX (which is 1..6 ranks). If raw
    scores ever need to be supported, it must be an explicit `scale`
    parameter -- not an implicit reinterpretation.
    """
    print("\n--- Test 1: decision_matrix normalization (rank scale, benefit vs cost) ---")
    # Column 0 (benefit): 3 = worst ... 1 = best
    # Column 1 (cost):    1 = worst ... 3 = best
    data = np.array([
        [3.0, 1.0],  # Alt 1: worst benefit, worst cost
        [2.0, 2.0],  # Alt 2: mid benefit, mid cost
        [1.0, 3.0],  # Alt 3: best benefit, best cost
    ])
    criteria_types = ["benefit", "cost"]

    best, worst = get_best_and_worst_per_criterion(data, criteria_types)
    normalized = normalize_decision_matrix(data, criteria_types)

    ok_best = assert_close(best, [1.0, 3.0], 1e-9, "best values correctly identified")
    ok_worst = assert_close(worst, [3.0, 1.0], 1e-9, "worst values correctly identified")

    ok_norm_worst = assert_close(normalized[0], [1.0, 1.0], 1e-9, "worst alternatives evaluate to 1.0 distance")
    ok_norm_best = assert_close(normalized[2], [0.0, 0.0], 1e-9, "best alternatives evaluate to 0.0 distance")

    assert ok_best and ok_worst and ok_norm_worst and ok_norm_best


def test_utility_and_regret_are_computed():
    print("\n--- Test 2: utility and regret measures are computed consistently ---")
    normalized = np.array([
        [0.0, 0.0],
        [0.5, 0.5],
        [1.0, 1.0],
    ])
    weights = np.array([0.6, 0.4])

    S = compute_utility_measure(normalized, weights)
    R = compute_regret_measure(normalized, weights)

    ok_shape = assert_true(S.shape == (3,) and R.shape == (3,), "S and R have correct output shape")
    ok_s = assert_true(S[0] == 0.0 and S[2] > S[1] > S[0], "utility measure increases with better alternatives")
    ok_r = assert_true(R[2] >= R[1] >= R[0], "regret measure is monotonic for better alternatives")

    assert ok_shape and ok_s and ok_r

def test_compromise_index_and_ranking_are_ordered():
    print("\n--- Test 3: compromise index is ordered and ranking is correct ---")
    S = np.array([0.20, 0.50, 0.80])
    R = np.array([0.10, 0.30, 0.60])
    
    Q = compute_compromise_index(S, R, v=0.5)
    
    ok_q = assert_true(Q.shape == (3,), "Q has the correct shape")
    ok_order = assert_true(Q[0] < Q[1] < Q[2], "Q values are increasing in the expected order")
    
    ranking = rank_alternatives(Q)
    ok_rank = assert_true(np.array_equal(ranking, np.array([0, 1, 2])), "rank_alternatives returns [0, 1, 2]")
    
    assert ok_q and ok_order and ok_rank

def test_compromise_validation():
    print("\n--- Test 4: VIKOR Compromise Validation (Advantage & Stability) ---")
    
    Q_sorted = np.array([0.0, 0.6, 0.8]) 
    S = np.array([0.1, 0.5, 0.9])
    R = np.array([0.2, 0.6, 0.8])
    indices = np.array([0, 1, 2])
    
    valid_A = validate_compromise_solution(Q_sorted, S, R, indices)
    ok_A = assert_true(valid_A == [0], "Scenario A: Clear winner returns only Alt 0")
    
    Q_sorted_B = np.array([0.0, 0.2, 0.8]) 
    valid_B = validate_compromise_solution(Q_sorted_B, S, R, indices)
    ok_B = assert_true(valid_B == [0, 1], "Scenario B: Fails advantage, returns both Alt 0 and Alt 1")
    
    assert ok_A and ok_B

def test_modified_vikor_with_beta():
    print("\n--- Test 5: Modified VIKOR index with Beta integration ---")
    data = np.array([
        [8.0, 7.0],
        [6.0, 8.0],
        [9.0, 6.0],
    ])
    weights = np.array([0.6, 0.4])
    criteria_types = ["benefit", "benefit"]
    
    result_base = modified_vikor(data, weights, criteria_types, v=0.5, beta=0.0)
    
    distances = np.array([0.1, 0.9, 0.2])
    result_mod = modified_vikor(data, weights, criteria_types, v=0.5, beta=0.5, cluster_distances=distances)
    
    Q_base = result_base["Q_base"]
    Q_mod = result_mod["Q_modified"]
    
    expected_Q_mod = (0.5 * Q_base) + (0.5 * distances)
    
    ok_beta = assert_close(Q_mod, expected_Q_mod, 1e-9, "Q_modified correctly blends Q_base and cluster distances")
    assert ok_beta

def test_modified_vikor_returns_ranked_alternatives():
    print("\n--- Test 6: end-to-end modified VIKOR pipeline returns ranked output ---")
    data = np.array([
        [8.0, 7.0, 9.0],
        [6.0, 8.0, 7.0],
        [9.0, 6.0, 6.0],
    ])
    weights = np.array([0.5, 0.3, 0.2])
    criteria_types = ["benefit", "benefit", "cost"]
    
    result = modified_vikor(data, weights, criteria_types)
    
    ok_keys = assert_true(all(k in result for k in ("Q_base", "Q_modified", "S", "R", "ranking", "compromise_solutions")), "result contains all required keys")
    ok_len = assert_true(len(result["ranking"]) == 3, "ranking contains one entry per alternative")
    ok_rank_order = assert_true(result["ranking"][0]["rank"] == 1, "best alternative is ranked as rank 1")
    
    assert ok_keys and ok_len and ok_rank_order

def test_execute_pipeline_exposes_trs_baseline_and_caches_sweep():
    """
    Contract used by the VIKOR and Sensitivity pages:

      - every cluster exposes sensitivity_analysis.baseline_v/baseline_beta,
        and that baseline is the base VIKOR ranking at (0.5, 0.0) -- not the
        beta=0.7 result the ranking table shows;
      - the recommended ranking at (0.5, 0.7) is the same scenario the sweep
        contains, so the UI's heatmap and ranking table cannot disagree;
      - valid_compromise_solutions is a set of alternative indices that
        exactly matches the is_valid_compromise flags;
      - the 121-scenario sweep is cached for SensitivityService.
    """
    print("\n--- Test 7: VikorService contract (baseline + cached sweep) ---")
    session_id = session_store.create_session(company_id=1)
    try:
        decision_matrix = np.array(metadata_repo.VIKOR_DECISION_MATRIX, dtype=float)
        weights = np.full(len(metadata_repo.VIKOR_CRITERIA_LABELS), 1.0 / len(metadata_repo.VIKOR_CRITERIA_LABELS))
        criteria_types = list(metadata_repo.VIKOR_CRITERIA_TYPES)
        centroids_raw = np.array([
            [0.2, 0.8, 0.7],
            [0.9, 0.1, 0.3],
        ])
        data_min = np.zeros(3)
        data_max = np.ones(3)
        data_distribution = [
            np.linspace(0.0, 1.0, 101),
            np.linspace(0.0, 1.0, 101),
            np.linspace(0.0, 1.0, 101),
        ]
        target_vectors = np.array(metadata_repo.get_target_vectors_matrix("RFM"), dtype=float)
        labels = list(metadata_repo.VIKOR_STRATEGY_LABELS)

        result = VikorService.execute_pipeline(
            session_id=session_id,
            decision_matrix=decision_matrix,
            weights=weights,
            criteria_types=criteria_types,
            centroids_raw=centroids_raw,
            target_vectors=target_vectors,
            data_min=data_min,
            data_max=data_max,
            data_distribution=data_distribution,
            alternative_labels=labels,
        )

        evaluations = result["cluster_evaluations"]
        ok_clusters = assert_true(len(evaluations) == 2, "one evaluation per centroid")

        ok_base = result.get("v") == 0.5 and result.get("beta") == 0.7
        ok_baseline = True
        ok_valid = True
        ok_consistency = True
        ok_cache = True

        for evaluation in evaluations:
            sensitivity = evaluation["sensitivity_analysis"]
            ok_baseline = ok_baseline and (
                sensitivity["baseline_v"] == 0.5
                and sensitivity["baseline_beta"] == 0.0
            )

            ranking = evaluation["recommended_ranking"]
            flagged = {
                item["alternative_index"]
                for item in ranking
                if item["is_valid_compromise"]
            }
            ok_valid = ok_valid and flagged == set(evaluation["valid_compromise_solutions"])
            ok_valid = ok_valid and len(evaluation["strategy_distances"]) == len(ranking)

            cached = session_store.get(
                session_id, f"stability_report:cluster_{evaluation['cluster_index']}"
            )
            ok_cache = ok_cache and cached is not None
            if cached is None:
                ok_consistency = False
                continue

            middle = find_scenario(cached, v=0.5, beta=0.7)
            ok_consistency = ok_consistency and (
                middle["ranking"][0]["alternative_index"] == ranking[0]["alternative_index"]
            )
            ok_consistency = ok_consistency and len(cached["scenarios"]) == 121
            # The frontend slider reads arbitrary grid points from this cache.
            other = find_scenario(cached, v=0.7, beta=0.3)
            ok_consistency = ok_consistency and len(other["ranking"]) == len(ranking)

        ok_base = assert_true(ok_base, "result records the base scenario (0.5, 0.7)")
        ok_baseline = assert_true(ok_baseline, "every cluster reports baseline (0.5, 0.0)")
        ok_valid = assert_true(ok_valid, "valid set matches flags and distances cover all alternatives")
        ok_consistency = assert_true(ok_consistency, "ranking[0] equals the sweep's (0.5, 0.7) top")
        ok_cache = assert_true(ok_cache, "121-scenario sweep cached per cluster")

        assert ok_clusters and ok_base and ok_baseline and ok_valid and ok_consistency and ok_cache
    finally:
        session_store.end_session(session_id)


def test_execute_pipeline_selects_requested_beta():
    """The headline ranking must come from the requested beta in the sweep."""
    print("\n--- Test 8: execute_pipeline honours beta ---")
    session_id = session_store.create_session(company_id=1)
    try:
        decision_matrix = np.array(metadata_repo.VIKOR_DECISION_MATRIX, dtype=float)
        weights = np.full(
            len(metadata_repo.VIKOR_CRITERIA_LABELS),
            1.0 / len(metadata_repo.VIKOR_CRITERIA_LABELS),
        )
        criteria_types = list(metadata_repo.VIKOR_CRITERIA_TYPES)
        centroids_raw = np.array([[0.2, 0.8, 0.7]])
        target_vectors = np.array(
            metadata_repo.get_target_vectors_matrix("RFM"), dtype=float
        )
        data_distribution = [np.linspace(0.0, 1.0, 101) for _ in range(3)]

        result = VikorService.execute_pipeline(
            session_id=session_id,
            decision_matrix=decision_matrix,
            weights=weights,
            criteria_types=criteria_types,
            centroids_raw=centroids_raw,
            target_vectors=target_vectors,
            data_min=np.zeros(3),
            data_max=np.ones(3),
            data_distribution=data_distribution,
            alternative_labels=list(metadata_repo.VIKOR_STRATEGY_LABELS),
            beta=0.0,
        )

        cached = session_store.get(session_id, "stability_report:cluster_0")
        expected = find_scenario(cached, v=0.5, beta=0.0)
        ok_beta = assert_true(result.get("beta") == 0.0, "result records beta=0.0")
        ok_rank = assert_true(
            result["cluster_evaluations"][0]["recommended_ranking"][0][
                "alternative_index"
            ]
            == expected["ranking"][0]["alternative_index"],
            "recommended_ranking comes from the beta=0.0 sweep scenario",
        )

        assert ok_beta and ok_rank
    finally:
        session_store.end_session(session_id)


if __name__ == "__main__":
    test_decision_matrix_normalization_fix()
    test_utility_and_regret_are_computed()
    test_compromise_index_and_ranking_are_ordered()
    test_compromise_validation()
    test_modified_vikor_with_beta()
    test_modified_vikor_returns_ranked_alternatives()
    test_execute_pipeline_exposes_trs_baseline_and_caches_sweep()
    test_execute_pipeline_selects_requested_beta()
    print("\nAll VIKOR core tests completed.")
