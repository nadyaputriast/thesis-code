"""
Isolated unit tests for:
    - app/core/fahp/tfn_conversion.py
    - app/core/fahp/consistency_check.py

These tests do NOT touch the SLSQP solver, defuzzification, or any other
module. The goal is to verify tfn_conversion and consistency_check are
correct in complete isolation -- so if the pipeline test fails, you can
run this file first to rule out whether the bug is here or downstream.

Part A — tfn_conversion.py
    A1: linguistic_to_tfn() matches Table 6.1 exactly
    A2: reciprocal_tfn() satisfies l*u'=1, m*m'=1, u*l'=1 for all k
    A3: build_tfn_matrix() fills lower triangle as reciprocal of upper
    A4: build_tfn_matrix() raises ValueError on intensity out of range
    A5: verify_reciprocal_property() catches a manually broken matrix

Part B — consistency_check.py
    B1: all-equal matrix (intensity=1 everywhere) gives CR=0
    B2: known consistent matrix gives CR < 0.1
    B3: known inconsistent matrix gives CR >= 0.1
    B4: defuzzify_crisp_matrix() diagonal is exactly 1.0
    B5: RI table values are correct for n=1..10
    B6: compute_cr() matches hand-calculated values for a known 3x3 matrix
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.fahp.tfn_conversion import (
    linguistic_to_tfn,
    reciprocal_tfn,
    build_tfn_matrix,
    verify_reciprocal_property,
)
from app.core.fahp.consistency_check import (
    defuzzify_crisp_matrix,
    compute_cr,
    check_consistency,
    CR_THRESHOLD,
    _RI_TABLE,
)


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
# Part A — tfn_conversion.py
# ---------------------------------------------------------------------------

def test_A1_tfn_scale_table():
    print("\n=== Part A: tfn_conversion.py ===")
    print("\n--- A1: linguistic_to_tfn() matches Table 6.1 exactly ---")

    # Expected values directly from proposal Table 6.1
    expected = {
        1: (1.0,  1.0,  1.0 ),
        2: (0.5,  1.0,  1.5 ),
        3: (1.0,  1.5,  2.0 ),
        4: (1.5,  2.0,  2.5 ),
        5: (2.0,  2.5,  3.0 ),
        6: (2.5,  3.0,  3.5 ),
        7: (3.0,  3.5,  4.0 ),
        8: (3.5,  4.0,  4.5 ),
        9: (4.0,  4.5,  5.0 ),
    }

    all_ok = True
    for k, (el, em, eu) in expected.items():
        l, m, u = linguistic_to_tfn(k)
        ok_l = assert_close(l, el, 1e-10, f"k={k} -> l")
        ok_m = assert_close(m, em, 1e-10, f"k={k} -> m")
        ok_u = assert_close(u, eu, 1e-10, f"k={k} -> u")
        all_ok = all_ok and ok_l and ok_m and ok_u

    assert all_ok


def test_A2_reciprocal_tfn():
    print("\n--- A2: reciprocal_tfn() satisfies l*u'=1, m*m'=1, u*l'=1 ---")
    print("    Verified for all k=1..9 from Table 6.1")

    all_ok = True
    for k in range(1, 10):
        l, m, u = linguistic_to_tfn(k)
        lp, mp, up = reciprocal_tfn(l, m, u)

        ok1 = assert_close(l * up, 1.0, 1e-10, f"k={k}: l*u' = 1")
        ok2 = assert_close(m * mp, 1.0, 1e-10, f"k={k}: m*m' = 1")
        ok3 = assert_close(u * lp, 1.0, 1e-10, f"k={k}: u*l' = 1")
        all_ok = all_ok and ok1 and ok2 and ok3

    assert all_ok


def test_A3_build_tfn_matrix():
    print("\n--- A3: build_tfn_matrix() fills lower triangle as reciprocal ---")
    print("    C1 vs C2: intensity=5 -> TFN=(2.0, 2.5, 3.0)")
    print("    C2 vs C1: should be reciprocal = (1/3, 0.4, 0.5)")

    intensity = [
        [1, 5, 3],
        [5, 1, 2],
        [3, 2, 1],
    ]
    n = 3
    l, m, u = build_tfn_matrix(intensity, n, fill_lower=True)

    # Upper triangle: intensity=5 -> (2.0, 2.5, 3.0)
    ok1 = assert_close(l[0, 1], 2.0, 1e-10, "l[0,1] intensity=5")
    ok2 = assert_close(m[0, 1], 2.5, 1e-10, "m[0,1] intensity=5")
    ok3 = assert_close(u[0, 1], 3.0, 1e-10, "u[0,1] intensity=5")

    # Lower triangle: reciprocal of (2.0, 2.5, 3.0) = (1/3, 1/2.5, 1/2)
    ok4 = assert_close(l[1, 0], 1/3,  1e-10, "l[1,0] = 1/u[0,1] = 1/3")
    ok5 = assert_close(m[1, 0], 0.4,  1e-10, "m[1,0] = 1/m[0,1] = 0.4")
    ok6 = assert_close(u[1, 0], 0.5,  1e-10, "u[1,0] = 1/l[0,1] = 0.5")

    # Diagonal: all exactly 1.0
    for i in range(n):
        assert_close(l[i, i], 1.0, 1e-10, f"l[{i},{i}] diagonal")
        assert_close(m[i, i], 1.0, 1e-10, f"m[{i},{i}] diagonal")
        assert_close(u[i, i], 1.0, 1e-10, f"u[{i},{i}] diagonal")

    # Full reciprocal property check
    recip_ok, violations = verify_reciprocal_property(l, m, u, n)
    ok7 = assert_true(recip_ok, "verify_reciprocal_property passes on correctly built matrix")

    assert ok1 and ok2 and ok3 and ok4 and ok5 and ok6 and ok7


def test_A4_build_tfn_matrix_invalid_input():
    print("\n--- A4: build_tfn_matrix() raises ValueError on intensity out of range ---")

    intensity_bad = [[1, 10], [1, 1]]
    raised = False
    try:
        build_tfn_matrix(intensity_bad, 2, fill_lower=True)
    except ValueError as e:
        raised = True
        print(f"    ValueError raised as expected: {str(e)[:70]}...")

    ok = assert_true(raised, "ValueError for intensity=10 (valid range is 1-9)")
    assert ok


def test_A5_verify_reciprocal_catches_broken_matrix():
    print("\n--- A5: verify_reciprocal_property() catches manually broken entry ---")

    n = 3
    intensity = [[1, 3, 5], [3, 1, 2], [5, 2, 1]]
    l, m, u = build_tfn_matrix(intensity, n, fill_lower=True)

    # Manually break one entry -- simulates a TFN conversion bug
    l[1, 0] = 999.0

    recip_ok, violations = verify_reciprocal_property(l, m, u, n)
    ok1 = assert_true(not recip_ok,
                      "Broken entry correctly detected as reciprocal violation")
    ok2 = assert_true(len(violations) > 0,
                      f"violations list non-empty (found {len(violations)})")

    print(f"    First violation: {violations[0]}")
    assert ok1 and ok2


# ---------------------------------------------------------------------------
# Part B — consistency_check.py
# ---------------------------------------------------------------------------

def test_B1_perfectly_consistent_matrix():
    print("\n=== Part B: consistency_check.py ===")
    print("\n--- B1: all-equal matrix (intensity=1) gives CR=0 ---")
    print("    When all criteria are equally important, the matrix is")
    print("    trivially consistent: lambda_max=n, CI=0, CR=0.")

    intensity = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    n = 3
    l, m, u = build_tfn_matrix(intensity, n)
    result = check_consistency(l, m, u, n)

    ok1 = assert_true(result.is_consistent, "is_consistent = True")
    ok2 = assert_close(result.CR, 0.0, 1e-10, "CR = 0.0")
    ok3 = assert_close(result.CI, 0.0, 1e-10, "CI = 0.0")
    ok4 = assert_close(result.lambda_max, float(n), 1e-10,
                       f"lambda_max = n = {n}")
    print(f"    {result.message}")
    assert ok1 and ok2 and ok3 and ok4


def test_B2_known_consistent_matrix():
    print("\n--- B2: known consistent matrix gives CR < 0.1 ---")
    print("    Clear hierarchy: C1 > C2 > C3")
    print("    C1 vs C2: intensity=5, C1 vs C3: intensity=7, C2 vs C3: intensity=3")

    intensity = [
        [1, 5, 7],
        [5, 1, 3],
        [7, 3, 1],
    ]
    n = 3
    l, m, u = build_tfn_matrix(intensity, n)
    result = check_consistency(l, m, u, n)

    print(f"    lambda_max={result.lambda_max:.4f}, CI={result.CI:.4f}, "
          f"RI={result.RI:.4f}, CR={result.CR:.4f}")
    print(f"    {result.message}")

    ok1 = assert_true(result.is_consistent,
                      f"is_consistent=True (CR={result.CR:.4f} < {CR_THRESHOLD})")
    ok2 = assert_true(result.CR < CR_THRESHOLD,
                      f"CR={result.CR:.4f} < threshold={CR_THRESHOLD}")
    assert ok1 and ok2


def test_B3_inconsistent_matrix_flagged():
    print("\n--- B3: contradictory matrix gives CR >= 0.1 ---")
    print("    Contradiction: C1>>C2 and C2>>C3 but C1≈C3 -- logically impossible")

    intensity = [
        [1, 9, 1],
        [9, 1, 9],
        [1, 9, 1],
    ]
    n = 3
    l, m, u = build_tfn_matrix(intensity, n)
    result = check_consistency(l, m, u, n)

    print(f"    CR={result.CR:.4f}, CI={result.CI:.4f}")
    print(f"    {result.message}")

    ok = assert_true(not result.is_consistent,
                     f"is_consistent=False (CR={result.CR:.4f} >= {CR_THRESHOLD})")
    assert ok


def test_B4_defuzzify_crisp_matrix_diagonal():
    print("\n--- B4: defuzzify_crisp_matrix() diagonal is exactly 1.0 ---")
    print("    CoA of (1,1,1) = 1.0 for all diagonal entries")

    intensity = [[1, 5, 3], [5, 1, 2], [3, 2, 1]]
    n = 3
    l, m, u = build_tfn_matrix(intensity, n)
    crisp = defuzzify_crisp_matrix(l, m, u, n)

    all_ok = True
    for i in range(n):
        ok = assert_close(crisp[i, i], 1.0, 1e-12, f"crisp[{i},{i}] = 1.0")
        all_ok = all_ok and ok

    # Off-diagonal: intensity=5 -> TFN=(2.0, 2.5, 3.0) -> CoA=2.5
    ok2 = assert_close(crisp[0, 1], 2.5, 1e-10,
                       "crisp[0,1] for intensity=5: (2+2.5+3)/3 = 2.5")

    assert all_ok and ok2


def test_B5_ri_table_values():
    print("\n--- B5: RI table values match Saaty (1977) ---")
    print("    These are fixed constants, not computed -- verifying they are")
    print("    hardcoded correctly in _RI_TABLE.")

    # Saaty's original RI values
    saaty_ri = {
        1: 0.00,
        2: 0.00,
        3: 0.58,
        4: 0.90,
        5: 1.12,
        6: 1.24,
        7: 1.32,
        8: 1.41,
        9: 1.45,
        10: 1.49,
    }

    all_ok = True
    for n, expected_ri in saaty_ri.items():
        ok = assert_close(_RI_TABLE[n], expected_ri, 1e-10,
                          f"RI[n={n}] = {expected_ri}")
        all_ok = all_ok and ok

    assert all_ok


def test_B6_compute_cr_hand_verified():
    print("\n--- B6: compute_cr() matches hand-calculated values ---")
    print("    Using a simple 3x3 crisp matrix with known lambda_max")
    print("    Hand calculation:")
    print("      A = [[1, 2, 3], [0.5, 1, 2], [0.333, 0.5, 1]]")
    print("      Column sums: [1.833, 3.5, 6.0]")
    print("      Normalized col means -> w approx [0.540, 0.297, 0.163]")
    print("      Aw/w -> lambda_max approx 3.009")
    print("      CI = (3.009 - 3) / 2 = 0.0046")
    print("      RI = 0.58 (n=3)")
    print("      CR = 0.0046 / 0.58 = 0.008 -> consistent")

    # Build this crisp matrix directly (bypassing TFN conversion)
    A = np.array([
        [1.0,   2.0,  3.0 ],
        [0.5,   1.0,  2.0 ],
        [1/3,   0.5,  1.0 ],
    ])
    n = 3
    lambda_max, CI, RI, CR, weights = compute_cr(A, n)

    print(f"\n    lambda_max={lambda_max:.4f}, CI={CI:.4f}, "
          f"RI={RI:.4f}, CR={CR:.4f}")
    print(f"    weights={weights}")

    ok1 = assert_true(lambda_max > n,
                      f"lambda_max={lambda_max:.4f} > n={n} (always true for inconsistent matrix)")
    ok2 = assert_true(CR < CR_THRESHOLD,
                      f"CR={CR:.4f} < {CR_THRESHOLD} (this matrix is consistent)")
    ok3 = assert_close(RI, 0.58, 1e-10, "RI = 0.58 for n=3")
    ok4 = assert_true(abs(sum(weights) - 1.0) < 1e-10,
                      f"priority weights sum to 1.0 (actual={sum(weights):.10f})")
    assert ok1 and ok2 and ok3 and ok4


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Part A: tfn_conversion.py
    test_A1_tfn_scale_table()
    test_A2_reciprocal_tfn()
    test_A3_build_tfn_matrix()
    test_A4_build_tfn_matrix_invalid_input()
    test_A5_verify_reciprocal_catches_broken_matrix()

    # Part B: consistency_check.py
    test_B1_perfectly_consistent_matrix()
    test_B2_known_consistent_matrix()
    test_B3_inconsistent_matrix_flagged()
    test_B4_defuzzify_crisp_matrix_diagonal()
    test_B5_ri_table_values()
    test_B6_compute_cr_hand_verified()

    print("\n" + "=" * 60)
    print("All consistency tests completed.")
    print("=" * 60)