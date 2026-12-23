"""
Phase 5 validation checkpoint — SLSQP Master Loop

Per slsqp_implementation_roadmap.md, Section 5 and 5.1:
    - Print every iteration: J(w), grad norm, max constraint violation.
    - If objective or violation GROWS instead of shrinking, there is a bug.

These tests exercise solve_slsqp() as the integrated entry point:
all four prior phases (linarg_core, gradient, bfgs, qp_subproblem,
line_search) are called implicitly. The tests do NOT re-test individual
phase correctness (that belongs to Phases 1-4 test files); they test
integration behavior: does the whole loop converge, does J decrease
monotonically, do constraints stay satisfied, are the Phase 6
post-condition checks satisfied?

Test 1 -- Trivial identity matrix (n=3)
    All comparison ratios = 1: every criterion equally important.
    True optimum known analytically: wL=wM=wU=1/n for all i, J*=0.
    Convergence should occur in very few iterations.

Test 2 -- Asymmetric 3x3 matrix (known ordering)
    Criterion 1 > Criterion 2 > Criterion 3 (from matrix values).
    Verify: (a) J decreases monotonically, (b) wM_1 > wM_2 > wM_3
    (the ranking is consistent with the input), (c) all Phase 6
    structural checks pass.

Test 3 -- Monotone decrease check (roadmap 5.1 "non-negotiable")
    On the asymmetric matrix, confirm J_history is non-increasing
    at every iteration. A single increase signals a line search or
    active-set bug.

Test 4 -- Phase 6 structural checks on solver output
    All checks from roadmap Section 6 applied to Test 2's result:
        - wL_i, wM_i, wU_i > 0  for all i
        - wU_i >= wM_i >= wL_i  for all i
        - Σ wM_i = 1  (within tol)
        - Σ (wL_i + wU_i) = 2  (within tol)

Test 5 -- n=4 (four criteria, more realistic for FAHP)
    Slightly larger problem to confirm the active-set and BFGS
    scale correctly beyond n=3.
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.fahp.slsqp.solver import solve_slsqp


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
# Shared test matrices
# ---------------------------------------------------------------------------

def _identity_matrix(n):
    """All criteria equally important: l_ij = m_ij = u_ij = 1 for all i,j."""
    return [[1.0] * n for _ in range(n)]


def _asymmetric_3x3():
    """
    3-criterion TFN matrix where criterion 1 > 2 > 3.
    Used in Tests 2, 3, 4.
    """
    l = [
        [1.0,  1.0, 2.0],
        [1/3,  1.0, 1.0],
        [1/4, 1/2, 1.0],
    ]
    m = [
        [1.0, 2.0, 3.0],
        [0.5, 1.0, 2.0],
        [1/3, 0.5, 1.0],
    ]
    u = [
        [1.0, 3.0, 4.0],
        [1.0, 1.0, 3.0],
        [0.5, 1.0, 1.0],
    ]
    return l, m, u


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_trivial_identity_matrix():
    print("\n--- Test 1: trivial identity matrix (n=3) ---")
    print("    All l_ij=m_ij=u_ij=1. True optimum: wL=wM=wU=1/3 for all i, J*=0.")

    n = 3
    ones = _identity_matrix(n)
    result = solve_slsqp(ones, ones, ones, n,
                         mu=10.0, tol=1e-6, max_iter=200, verbose=False)

    ok1 = assert_true(result.converged,
                      f"converged (took {result.n_iterations} iterations)")
    ok2 = assert_close(result.J_final, 0.0, 1e-10,
                       "J* == 0 (exact optimum for identity matrix)")

    # All weights must equal 1/n
    w_expected = 1.0 / n
    for i in range(n):
        ok_L = assert_close(result.wL[i], w_expected, 1e-6,
                            f"wL[{i}] == 1/3")
        ok_M = assert_close(result.wM[i], w_expected, 1e-6,
                            f"wM[{i}] == 1/3")
        ok_U = assert_close(result.wU[i], w_expected, 1e-6,
                            f"wU[{i}] == 1/3")

    assert ok1 and ok2


def test_asymmetric_3x3_ranking():
    print("\n--- Test 2: asymmetric 3x3, ranking consistency ---")
    print("    Input: criterion 1 most important, 3 least important.")
    print("    Expected: wM_1 > wM_2 > wM_3.")

    n = 3
    l, m, u = _asymmetric_3x3()
    result = solve_slsqp(l, m, u, n,
                         mu=10.0, tol=1e-6, max_iter=500, verbose=False)

    ok1 = assert_true(result.converged,
                      f"converged (took {result.n_iterations} iterations)")

    wM = result.wM
    print(f"    wM = [{wM[0]:.4f}, {wM[1]:.4f}, {wM[2]:.4f}]")
    ok2 = assert_true(wM[0] > wM[1] > wM[2],
                      f"ranking preserved: wM[0]={wM[0]:.4f} > wM[1]={wM[1]:.4f} > wM[2]={wM[2]:.4f}")

    assert ok1 and ok2


def test_monotone_decrease():
    print("\n--- Test 3: J(w) decreases monotonically across all iterations ---")
    print("    (roadmap 5.1: 'if objective grows, the line search has a bug')")

    n = 3
    l, m, u = _asymmetric_3x3()
    result = solve_slsqp(l, m, u, n,
                         mu=10.0, tol=1e-6, max_iter=500, verbose=False)

    J = result.J_history
    violations = []
    for k in range(1, len(J)):
        if J[k] > J[k - 1] + 1e-10:   # small tolerance for floating point
            violations.append((k, J[k - 1], J[k], J[k] - J[k - 1]))

    if violations:
        print(f"    INCREASES found at iterations: {[v[0] for v in violations]}")
        for k, j_prev, j_curr, diff in violations[:5]:
            print(f"      iter {k}: J={j_prev:.6f} -> {j_curr:.6f} (+{diff:.3e})")
    else:
        print(f"    No increases found across {len(J)} iterations.")

    ok = assert_true(len(violations) == 0,
                     "J is non-increasing at every iteration")
    assert ok


def test_phase6_structural_checks():
    print("\n--- Test 4: Phase 6 structural checks on solver output ---")
    print("    (roadmap Section 6 post-conditions)")

    n = 3
    l, m, u = _asymmetric_3x3()
    result = solve_slsqp(l, m, u, n,
                         mu=10.0, tol=1e-6, max_iter=500, verbose=False)

    tol = 1e-6

    # (a) All weights strictly positive
    all_positive = all(
        result.wL[i] > 0 and result.wM[i] > 0 and result.wU[i] > 0
        for i in range(n)
    )
    ok1 = assert_true(all_positive, "wL_i, wM_i, wU_i > 0 for all i")

    # (b) wU_i >= wM_i >= wL_i for all i
    all_ordered = all(
        result.wU[i] >= result.wM[i] >= result.wL[i]
        for i in range(n)
    )
    ok2 = assert_true(all_ordered, "wU_i >= wM_i >= wL_i for all i")

    # (c) Σ wM_i = 1
    ok3 = assert_close(float(np.sum(result.wM)), 1.0, tol,
                       "sum(wM_i) = 1 (constraint 3)")

    # (d) Σ (wL_i + wU_i) = 2
    ok4 = assert_close(float(np.sum(result.wL + result.wU)), 2.0, tol,
                       "sum(wL_i + wU_i) = 2 (constraint 4)")

    # (e) J_final is non-negative
    ok5 = assert_true(result.J_final >= 0.0,
                      f"J_final={result.J_final:.6f} >= 0")

    assert ok1 and ok2 and ok3 and ok4 and ok5


def test_n4_scales_correctly():
    print("\n--- Test 5: n=4 (four criteria), solver scales correctly ---")
    print("    Verifies active-set and BFGS work for dim=12.")

    n = 4

    # 4x4 TFN matrix: criterion 1 > 2 > 3 > 4
    # Built to be internally consistent so J* is reasonably small
    l = [
        [1.0, 1.0, 2.0, 3.0],
        [1/3, 1.0, 1.0, 2.0],
        [1/4, 1/2, 1.0, 1.0],
        [1/5, 1/3, 1/2, 1.0],
    ]
    m = [
        [1.0, 2.0, 3.0, 4.0],
        [0.5, 1.0, 2.0, 3.0],
        [1/3, 0.5, 1.0, 2.0],
        [1/4, 1/3, 0.5, 1.0],
    ]
    u = [
        [1.0, 3.0, 4.0, 5.0],
        [1.0, 1.0, 3.0, 4.0],
        [0.5, 1.0, 1.0, 3.0],
        [0.3, 0.5, 1.0, 1.0],
    ]

    result = solve_slsqp(l, m, u, n,
                         mu=10.0, tol=1e-6, max_iter=500, verbose=False)

    print(f"    converged: {result.converged} in {result.n_iterations} iterations")
    print(f"    J_final: {result.J_final:.6f}")
    for i in range(n):
        print(f"    Criterion {i+1}: "
              f"wL={result.wL[i]:.4f}  wM={result.wM[i]:.4f}  wU={result.wU[i]:.4f}")

    ok1 = assert_true(result.converged, "converged within max_iter")

    all_ordered = all(
        result.wU[i] >= result.wM[i] >= result.wL[i] > 0
        for i in range(n)
    )
    ok2 = assert_true(all_ordered, "wU_i >= wM_i >= wL_i > 0 for all i")

    ok3 = assert_close(float(np.sum(result.wM)), 1.0, 1e-6, "sum(wM) = 1")
    ok4 = assert_close(float(np.sum(result.wL + result.wU)), 2.0, 1e-6,
                       "sum(wL+wU) = 2")

    wM = result.wM
    ok5 = assert_true(wM[0] > wM[1] > wM[2] > wM[3],
                      "ranking wM_1 > wM_2 > wM_3 > wM_4 matches input")

    assert ok1 and ok2 and ok3 and ok4 and ok5


if __name__ == "__main__":
    test_trivial_identity_matrix()
    test_asymmetric_3x3_ranking()
    test_monotone_decrease()
    test_phase6_structural_checks()
    test_n4_scales_correctly()
    print("\nAll Phase 5 master loop tests completed.")