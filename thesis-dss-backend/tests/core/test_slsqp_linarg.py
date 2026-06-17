import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.fahp.slsqp.linarg_core import (
    lu_decompose, 
    forward_substitution, 
    back_substitution, 
    solve_linear_system
)

def assert_close(actual, expected, tol=1e-8, label=""):
    actual = np.array(actual, dtype=float)
    expected = np.array(expected, dtype=float)
    diff = np.max(np.abs(actual - expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: max|actual-expected| = {diff:.3e}")
    if diff >= tol:
        print(f"         actual:   {actual}")
        print(f"         expected: {expected}")
    return diff < tol


def test_2x2():
    print("\n--- Test 1: 2x2 system ---")
    A = [[2, 3], [5, 4]]
    b = [8, 13]
    x = solve_linear_system(A, b)
    assert assert_close(x, [1.0, 2.0], label="2x2 hand-verified solution")


def test_3x3_known():
    print("\n--- Test 2: 3x3 system (hand-verified) ---")
    A = [[1, 1, 1],
         [0, 2, 5],
         [2, 5, -1]]
    b = [6, -4, 27]
    x = solve_linear_system(A, b)
    assert assert_close(x, [5.0, 3.0, -2.0], label="3x3 hand-verified solution")


def test_4x4_known():
    print("\n--- Test 3: 4x4 system (hand-verified) ---")
    A = np.array([
        [10,  2,  0,  1],
        [ 3,  9,  1,  0],
        [ 0,  1,  7,  2],
        [ 2,  0,  3,  8],
    ], dtype=float)
    x_true = np.array([1.0, 2.0, 3.0, 4.0])
    b = [18, 24, 31, 43]
    x = solve_linear_system(A, b)
    assert assert_close(x, x_true, label="4x4 hand-verified solution")


def test_3x3_ill_conditioned_needs_pivoting():
    print("\n--- Test 4: 3x3 ill-conditioned, requires partial pivoting ---")
    eps = 1e-12
    A = [[eps, 1, 1],
         [1,   1, 0],
         [1,   0, 1]]
    b = [2, 2, 2]

    x_expected = 2.0 / (2.0 - eps)
    expected = [x_expected, 2.0 - x_expected, 2.0 - x_expected]

    x = solve_linear_system(A, b)
    ok = assert_close(x, expected, tol=1e-6, label="3x3 ill-conditioned solution")

    L, U, P = lu_decompose(A)
    pivoted_away = abs(P[0, 0]) < 0.5  
    print(f"  [{'PASS' if pivoted_away else 'FAIL'}] "
          f"partial pivoting moved tiny-pivot row away from position 0 "
          f"(P[0,0]={P[0,0]:.1f})")

    A_np = np.array(A, dtype=float)
    reconstruction_diff = np.max(np.abs(P @ A_np - L @ U))
    recon_ok = reconstruction_diff < 1e-9
    print(f"  [{'PASS' if recon_ok else 'FAIL'}] PA == LU identity "
          f"(max diff = {reconstruction_diff:.3e})")

    assert ok and pivoted_away and recon_ok


def test_lu_reconstruction_identity():
    print("\n--- Test 5: PA = LU identity holds for the 4x4 case too ---")
    A = np.array([
        [10,  2,  0,  1],
        [ 3,  9,  1,  0],
        [ 0,  1,  7,  2],
        [ 2,  0,  3,  8],
    ], dtype=float)
    L, U, P = lu_decompose(A)
    diff = np.max(np.abs(P @ A - L @ U))
    ok = diff < 1e-9
    print(f"  [{'PASS' if ok else 'FAIL'}] PA == LU (max diff = {diff:.3e})")
    assert ok


def test_step_by_step_substitutions():
    print("\n--- Test 6: Explicit forward and back substitution ---")
    
    # Test forward substitution (L y = b)
    L = [[1.0, 0.0],
         [2.0, 1.0]]
    b = [3.0, 7.0]
    # If 1*y1 = 3 -> y1 = 3
    # If 2*y1 + 1*y2 = 7 -> 2(3) + y2 = 7 -> y2 = 1
    expected_y = [3.0, 1.0]
    y_calculated = forward_substitution(L, b)
    ok_y = assert_close(y_calculated, expected_y, label="forward_substitution calculation")

    # Test back substitution (U x = y)
    U = [[2.0, 1.0],
         [0.0, 1.0]]
    y = [3.0, 1.0]
    # If 1*x2 = 1 -> x2 = 1
    # If 2*x1 + 1*x2 = 3 -> 2*x1 + 1 = 3 -> x1 = 1
    expected_x = [1.0, 1.0]
    x_calculated = back_substitution(U, y)
    ok_x = assert_close(x_calculated, expected_x, label="back_substitution calculation")

    assert ok_y and ok_x


if __name__ == "__main__":
    test_2x2()
    test_3x3_known()
    test_4x4_known()
    test_3x3_ill_conditioned_needs_pivoting()
    test_lu_reconstruction_identity()
    test_step_by_step_substitutions()
    print("\nAll tests completed.")