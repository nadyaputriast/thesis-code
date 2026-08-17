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
    print("\n--- Test 1: decision_matrix normalization (Benefit vs Cost) ---")
    data = np.array([
        [10.0, 80.0],  # Alt 1: Worst benefit, Worst cost
        [15.0, 60.0],  # Alt 2: Mid benefit, Mid cost
        [20.0, 40.0],  # Alt 3: Best benefit, Best cost
    ])
    criteria_types = ["benefit", "cost"]
    
    best, worst = get_best_and_worst_per_criterion(data, criteria_types)
    normalized = normalize_decision_matrix(data, criteria_types)
    
    ok_best = assert_close(best, [20.0, 40.0], 1e-9, "best values correctly identified")
    ok_worst = assert_close(worst, [10.0, 80.0], 1e-9, "worst values correctly identified")
    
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

if __name__ == "__main__":
    test_decision_matrix_normalization_fix()
    test_utility_and_regret_are_computed()
    test_compromise_index_and_ranking_are_ordered()
    test_compromise_validation()
    test_modified_vikor_with_beta()
    test_modified_vikor_returns_ranked_alternatives()
    print("\nAll VIKOR core tests completed.")