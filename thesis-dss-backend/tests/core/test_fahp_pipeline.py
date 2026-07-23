"""
Full FAHP Pipeline Test
========================
Tests the complete chain end-to-end:

    Linguistic intensity matrix
           ↓  tfn_conversion.py
    TFN matrices (l, m, u)
           ↓  consistency_check.py
    CR check (accept/reject)
           ↓  solve_slsqp()
    Fuzzy weights (wL, wM, wU)
           ↓  defuzzification.py
    Crisp normalized weights + ranking

Does NOT re-test individual modules in isolation -- that belongs in:
    - test_fahp_consistency.py  (tfn_conversion + consistency_check)
    - test_slsqp_*.py           (SLSQP phases 1-5)

Part C — defuzzification.py unit tests (isolated)
    C1: defuzzify_coa() = (wL+wM+wU)/3 per element
    C2: normalize_weights() sums to exactly 1.0
    C3: defuzzify_and_rank() returns correct descending order

Part D — Full end-to-end pipeline
    D1: consistent 3-criterion matrix, full chain produces valid weights
    D2: 4-criterion matrix, ranking matches expected order
    D3: inconsistent matrix blocked at consistency check, solver never called
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.fahp.tfn_conversion import (
    build_tfn_matrix,
    verify_reciprocal_property,
)
from app.core.fahp.consistency_check import (
    check_consistency,
    CR_THRESHOLD,
)
from app.core.fahp.defuzzification import (
    defuzzify_coa,
    normalize_weights,
    defuzzify_and_rank,
)
from app.core.fahp.slsqp.solver import solve_slsqp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def assert_close(actual, expected, tol, label):
    actual = float(actual)
    expected = float(expected)
    diff = abs(actual - expected)
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: |actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol


def assert_true(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    return cond


# ---------------------------------------------------------------------------
# Part C — defuzzification.py (isolated unit tests)
# ---------------------------------------------------------------------------

def test_C1_defuzzify_coa_formula():
    print("\n=== Part C: defuzzification.py ===")
    print("\n--- C1: defuzzify_coa() = (wL+wM+wU)/3 per element ---")

    wL = np.array([0.1, 0.2, 0.3])
    wM = np.array([0.2, 0.3, 0.4])
    wU = np.array([0.3, 0.4, 0.5])

    crisp = defuzzify_coa(wL, wM, wU)
    expected = np.array([0.2, 0.3, 0.4])

    all_ok = True
    for i in range(3):
        ok = assert_close(crisp[i], expected[i], 1e-10, f"crisp[{i}]")
        all_ok = all_ok and ok
    assert all_ok


def test_C2_normalize_weights_sums_to_one():
    print("\n--- C2: normalize_weights() sums to exactly 1.0 ---")

    crisp = np.array([0.2, 0.3, 0.4])  # sum = 0.9, not 1
    normalized = normalize_weights(crisp)

    ok1 = assert_close(float(np.sum(normalized)), 1.0, 1e-12, "sum = 1.0")
    for i in range(3):
        assert_close(normalized[i], crisp[i] / 0.9, 1e-10,
                     f"normalized[{i}] preserves proportion")
    assert ok1


def test_C3_defuzzify_and_rank_ordering():
    print("\n--- C3: defuzzify_and_rank() returns correct descending order ---")
    print("    CoA: C1=0.4, C2=0.2, C3=0.3 -> expected rank: C1 > C3 > C2")

    wL = np.array([0.3, 0.1, 0.2])
    wM = np.array([0.4, 0.2, 0.3])
    wU = np.array([0.5, 0.3, 0.4])
    labels = ["C1", "C2", "C3"]

    ranked = defuzzify_and_rank(wL, wM, wU, labels=labels)

    ok1 = assert_true(ranked[0]["label"] == "C1",
                      f"rank 1 = C1 (got {ranked[0]['label']})")
    ok2 = assert_true(ranked[1]["label"] == "C3",
                      f"rank 2 = C3 (got {ranked[1]['label']})")
    ok3 = assert_true(ranked[2]["label"] == "C2",
                      f"rank 3 = C2 (got {ranked[2]['label']})")
    ok4 = assert_close(float(sum(e["normalized"] for e in ranked)), 1.0, 1e-10,
                       "normalized weights sum to 1.0")
    assert ok1 and ok2 and ok3 and ok4


# ---------------------------------------------------------------------------
# Part D — Full end-to-end pipeline
# ---------------------------------------------------------------------------

def _run_full_pipeline(intensity_matrix, n, labels, verbose=False):
    """
    Shared helper: runs complete FAHP pipeline and returns ranked output.
    Asserts all structural post-conditions per roadmap Section 6.
    """
    # Step 1: TFN conversion
    l, m, u = build_tfn_matrix(intensity_matrix, n)

    # Pre-flight: reciprocal property
    recip_ok, violations = verify_reciprocal_property(l, m, u, n)
    assert recip_ok, f"Reciprocal property failed: {violations}"

    # Step 2: Consistency check
    cr_result = check_consistency(l, m, u, n)
    print(f"    CR={cr_result.CR:.4f} -> "
          f"{'CONSISTENT' if cr_result.is_consistent else 'INCONSISTENT'}")
    assert cr_result.is_consistent, (
        f"Matrix inconsistent (CR={cr_result.CR:.4f}). "
        f"Fix intensity matrix before proceeding."
    )

    # Step 3: SLSQP solver
    solver_result = solve_slsqp(
        l, m, u, n, mu=10.0, tol=1e-6, max_iter=500, verbose=verbose
    )
    assert solver_result.converged, \
        f"Solver did not converge (iter={solver_result.n_iterations})"

    # Step 4: Phase 6 structural post-conditions
    assert all(
        solver_result.wL[i] > 0 and solver_result.wM[i] > 0 and solver_result.wU[i] > 0
        for i in range(n)
    ), "Some weights are zero or negative"

    assert all(
        solver_result.wU[i] >= solver_result.wM[i] >= solver_result.wL[i]
        for i in range(n)
    ), "wU >= wM >= wL violated for some i"

    sum_wM = float(np.sum(solver_result.wM))
    assert abs(sum_wM - 1.0) < 1e-5, f"Σ wM = {sum_wM:.6f} != 1"

    sum_wLwU = float(np.sum(solver_result.wL + solver_result.wU))
    assert abs(sum_wLwU - 2.0) < 1e-5, f"Σ(wL+wU) = {sum_wLwU:.6f} != 2"

    # Step 5: Defuzzification
    ranked = defuzzify_and_rank(
        solver_result.wL, solver_result.wM, solver_result.wU, labels=labels
    )
    return ranked, solver_result, cr_result


def test_D1_full_pipeline_3_criteria():
    print("\n=== Part D: Full end-to-end pipeline ===")
    print("\n--- D1: 3-criterion consistent matrix, full pipeline ---")
    print("    Expected ranking: Recency > Frequency > Monetary")

    n = 3
    labels = ["Recency", "Frequency", "Monetary"]
    intensity = [
        [1, 5, 7],
        [5, 1, 3],
        [7, 3, 1],
    ]

    ranked, solver_result, cr_result = _run_full_pipeline(intensity, n, labels)

    print(f"\n    {'Rank':<6} {'Criterion':<15} {'wL':>8} {'wM':>8} "
          f"{'wU':>8} {'Norm.':>8}")
    print(f"    {'-'*55}")
    for entry in ranked:
        print(f"    {entry['rank']:<6} {entry['label']:<15} "
              f"{entry['wL']:>8.4f} {entry['wM']:>8.4f} "
              f"{entry['wU']:>8.4f} {entry['normalized']:>8.4f}")

    ok1 = assert_true(solver_result.converged,
                      f"Solver converged (iter={solver_result.n_iterations})")
    ok2 = assert_close(float(sum(e["normalized"] for e in ranked)), 1.0, 1e-10,
                       "Normalized weights sum to 1.0")
    ok3 = assert_true(ranked[0]["label"] == "Recency",
                      f"Top criterion = Recency (got {ranked[0]['label']})")
    assert ok1 and ok2 and ok3


def test_D2_full_pipeline_4_criteria_ranking():
    print("\n--- D2: 4-criterion matrix, ranking matches expected order ---")
    print("    Expected ranking: Length > Recency > Frequency > Monetary")

    n = 4
    labels = ["Length", "Recency", "Frequency", "Monetary"]
    intensity = [
        [1, 3, 5, 7],
        [3, 1, 3, 5],
        [5, 3, 1, 3],
        [7, 5, 3, 1],
    ]

    ranked, solver_result, cr_result = _run_full_pipeline(intensity, n, labels)

    print(f"\n    {'Rank':<6} {'Criterion':<15} {'wM':>8} {'Norm.':>8}")
    print(f"    {'-'*41}")
    for entry in ranked:
        print(f"    {entry['rank']:<6} {entry['label']:<15} "
              f"{entry['wM']:>8.4f} {entry['normalized']:>8.4f}")

    computed_order = [e["label"] for e in ranked]
    expected_order = ["Length", "Recency", "Frequency", "Monetary"]

    ok1 = assert_true(solver_result.converged,
                      f"Solver converged (iter={solver_result.n_iterations})")
    ok2 = assert_true(computed_order == expected_order,
                      f"Ranking: {computed_order}")
    assert ok1 and ok2


def test_D3_inconsistent_matrix_blocked():
    print("\n--- D3: inconsistent matrix blocked, solver never called ---")

    n = 3
    intensity = [
        [1, 9, 1],
        [9, 1, 9],
        [1, 9, 1],
    ]

    l, m, u = build_tfn_matrix(intensity, n)
    cr_result = check_consistency(l, m, u, n)

    print(f"    CR={cr_result.CR:.4f}: {cr_result.message[:70]}")

    ok1 = assert_true(not cr_result.is_consistent,
                      f"Inconsistency detected (CR={cr_result.CR:.4f} >= {CR_THRESHOLD})")

    solver_was_called = False
    if cr_result.is_consistent:
        solver_was_called = True
        solve_slsqp(l, m, u, n)

    ok2 = assert_true(not solver_was_called,
                      "Solver correctly skipped for inconsistent matrix")
    assert ok1 and ok2


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Part C: defuzzification.py
    test_C1_defuzzify_coa_formula()
    test_C2_normalize_weights_sums_to_one()
    test_C3_defuzzify_and_rank_ordering()

    # Part D: end-to-end pipeline
    test_D1_full_pipeline_3_criteria()
    test_D2_full_pipeline_4_criteria_ranking()
    test_D3_inconsistent_matrix_blocked()

    print("\n" + "=" * 60)
    print("All FAHP pipeline tests completed.")
    print("=" * 60)