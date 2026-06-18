"""
Phase 2.3 — Validation checkpoint (Optimizer Backbone)

Per slsqp_implementation_roadmap.md, Section 2.3:
    - Test bfgs_update in isolation on a simple unconstrained quadratic
      function f(x) = x1^2 + x2^2, confirm the Hessian approximation
      converges toward the true Hessian (2*I in this case).

Also (per the 2.1 "tuning note" instruction to test a few epsilon
values and sanity-check stability before locking one in):
    - Sweep numerical_gradient's epsilon over {1e-4, 1e-6, 1e-8} against
      a function with a KNOWN analytic gradient, to show why 1e-6 is
      the right choice (and demonstrate the failure modes at the
      other two extremes).
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.fahp.slsqp.gradient import numerical_gradient
from app.core.fahp.slsqp.bfgs import bfgs_update

def assert_close(actual, expected, tol, label):
    actual = np.array(actual, dtype=float)
    expected = np.array(expected, dtype=float)
    diff = np.max(np.abs(actual - expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: max|actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol


# Test function for the gradient sweep: f(x) = x1^2 + x2^2
# Analytic gradient: grad f(x) = [2*x1, 2*x2]   (known exactly, by hand)
def f_quadratic(x):
    return x[0] ** 2 + x[1] ** 2


def analytic_grad_quadratic(x):
    return np.array([2.0 * x[0], 2.0 * x[1]])


def test_epsilon_sweep():
    print("\n--- Test 1: numerical_gradient epsilon tuning sweep ---")
    print("    f(x) = x1^2 + x2^2 ; evaluated at x = [3.0, -2.0]")
    print("    Known analytic gradient: [6.0, -4.0]")

    x = np.array([3.0, -2.0])
    expected = analytic_grad_quadratic(x)

    results = {}
    for eps in [1e-4, 1e-6, 1e-8]:
        grad = numerical_gradient(f_quadratic, x, epsilon=eps)
        diff = np.max(np.abs(grad - expected))
        results[eps] = (grad, diff)
        print(f"    epsilon={eps:.0e}: grad={grad}, "
              f"max error vs analytic = {diff:.3e}")

    print("\n    Interpretation:")
    print("    - 1e-4 and 1e-6 should both land very close to [6.0, -4.0].")
    print("    - 1e-8 may start showing floating-point noise (subtractive")
    print("      cancellation) since float64 precision is ~1e-16 and we are")
    print("      dividing a tiny numerator difference by 2e-8.")

    # The actual pass condition we lock in: 1e-6 must be accurate to a tight
    # tolerance, confirming it's a safe choice for the rest of the pipeline.
    ok_1e6 = results[1e-6][1] < 1e-6
    print(f"\n  [{'PASS' if ok_1e6 else 'FAIL'}] "
          f"epsilon=1e-6 achieves <1e-6 error vs analytic gradient "
          f"(locked-in choice for gradient.py)")
    assert ok_1e6


def test_bfgs_skip_condition():
    print("\n--- Test 2: bfgs_update safety check (yᵗs <= 0 => skip) ---")
    B = np.eye(2)
    s = np.array([1.0, 0.0])
    y = np.array([-1.0, 0.0])  # y.s = -1 < 0 -> must skip
    B_new = bfgs_update(B, s, y)
    ok = assert_close(B_new, B, tol=1e-12,
                       label="B unchanged when curvature condition yᵗs<=0 fails")
    assert ok


def test_bfgs_converges_to_true_hessian():
    print("\n--- Test 3: bfgs_update converges toward true Hessian 2*I ---")
    print("    f(x) = x1^2 + x2^2  =>  true Hessian = [[2,0],[0,2]] everywhere")
    print("    (constant Hessian, since f is purely quadratic)")

    true_hessian = 2.0 * np.eye(2)

    # Start B at the identity (as Phase 5's master loop does: "Initialize
    # B = Identity matrix"), then walk a short path and apply bfgs_update
    # after each step, watching B -> true_hessian.
    #
    # IMPORTANT: a single search direction held fixed across all steps
    # (e.g. always walking along -grad on this quadratic) only ever
    # supplies BFGS with curvature information along ONE direction in
    # this 2D problem -- every (s, y) pair ends up parallel, so B can
    # only ever become correct along that one axis and stays wrong
    # along the orthogonal axis. This is a property of BFGS itself
    # (it needs n linearly-independent steps to pin down an n x n
    # Hessian), not a bug in bfgs_update. So the validation walk below
    # alternates step directions to explore both dimensions, which is
    # the standard way this convergence property is demonstrated.
    x = np.array([5.0, -3.0])
    B = np.eye(2)
    grad = numerical_gradient(f_quadratic, x, epsilon=1e-6)

    n_steps = 25
    step_size = 0.1

    # Alternate between non-parallel directions each iteration so the
    # walk spans both dimensions instead of collapsing onto a single line.
    directions = [np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                  np.array([1.0, 1.0]) / np.sqrt(2.0), np.array([1.0, -1.0]) / np.sqrt(2.0)]

    diffs = []
    for it in range(n_steps):
        p = directions[it % len(directions)]
        # Sign-align with -grad so each step is still descent-flavored,
        # while still varying the *direction* across iterations.
        if grad @ p > 0:
            p = -p
        x_new = x + step_size * p

        grad_new = numerical_gradient(f_quadratic, x_new, epsilon=1e-6)

        s = x_new - x
        y = grad_new - grad

        B = bfgs_update(B, s, y)

        diff = np.max(np.abs(B - true_hessian))
        diffs.append(diff)

        x, grad = x_new, grad_new

    print(f"    max|B - 2I| after iteration  1: {diffs[0]:.4f}")
    print(f"    max|B - 2I| after iteration  5: {diffs[4]:.4f}")
    print(f"    max|B - 2I| after iteration 10: {diffs[9]:.4f}")
    print(f"    max|B - 2I| after iteration 25: {diffs[-1]:.4f}")
    print(f"    Final B =\n{B}")

    # Pass condition: error should shrink substantially (monotonically
    # trending down is the expected qualitative behavior on an exact
    # quadratic — BFGS has the well-known property of recovering the
    # exact Hessian within n steps on a quadratic with exact line search;
    # here we use a fixed step rather than exact line search, so we check
    # for a strong downward trend and a small final error rather than
    # exact n-step termination).
    improved = diffs[-1] < diffs[0] * 0.1
    small_final_error = diffs[-1] < 0.05
    print(f"\n  [{'PASS' if improved else 'FAIL'}] "
          f"error shrank by >90% from iteration 1 to iteration {n_steps}")
    print(f"  [{'PASS' if small_final_error else 'FAIL'}] "
          f"final max|B - 2I| < 0.05")

    assert improved and small_final_error


if __name__ == "__main__":
    test_epsilon_sweep()
    test_bfgs_skip_condition()
    test_bfgs_converges_to_true_hessian()