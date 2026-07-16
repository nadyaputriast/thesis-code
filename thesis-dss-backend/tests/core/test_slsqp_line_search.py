"""Phase 4 validation checkpoint -- Line Search (Backtracking + Armijo)"""

import sys, os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.fahp.slsqp.line_search import backtracking_line_search
from app.core.fahp.slsqp.qp_subproblem import solve_qp_subproblem
from app.core.fahp.constraints import build_constraints, max_violation
from app.core.fahp.slsqp.gradient import numerical_gradient


def assert_close(actual, expected, tol, label):
    diff = abs(float(actual) - float(expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: |actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol

def assert_true(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    return cond

def f_quadratic(x):
    return (x[0] - 5.0)**2 + (x[1] - 3.0)**2


def test_armijo_descent_and_decrease():
    print("\n--- Test 1: pure Armijo on quadratic -- step accepted, f decreases ---")
    print("    f(x)=(x1-5)^2+(x2-3)^2, start (0,0), p=-grad=[10,6]")
    print("    Full step alpha=1 -> (10,6), overshoots past (5,3).")
    print("    Expected: backtrack to alpha=0.5 -> (5,3), f=0 (exact global min).")
    x = np.array([0.0, 0.0])
    grad = numerical_gradient(f_quadratic, x)  # [-10, -6]
    p = -grad
    alpha = backtracking_line_search(f_quadratic, x, p, grad, verbose=True)
    x_new = x + alpha * p
    ok1 = assert_true(f_quadratic(x_new) < f_quadratic(x), "f decreased")
    ok2 = assert_close(f_quadratic(x_new), 0.0, 1e-10, "landed at global minimum f(5,3)=0")
    assert ok1 and ok2


def test_armijo_must_backtrack():
    print("\n--- Test 2: Armijo rejects alpha=1.0 and must backtrack ---")
    def f_bump(x):
        return float(np.sin(x[0])**2)
    x = np.array([0.1])
    grad = numerical_gradient(f_bump, x)
    p = np.array([-10.0])
    slope = float(grad @ p)
    print(f"    slope={slope:.4f} (descent: {'yes' if slope<0 else 'NO'})")
    alpha = backtracking_line_search(f_bump, x, p, grad, verbose=True)
    ok1 = assert_true(alpha < 1.0, f"alpha={alpha:.4e} < 1.0 (backtracking occurred)")
    ok2 = assert_true(f_bump(x + alpha*p) < f_bump(x), "f decreased after backtracking")
    assert ok1 and ok2


def test_non_descent_raises():
    print("\n--- Test 3: non-descent direction raises ValueError ---")
    x = np.array([1.0, 1.0])
    grad = numerical_gradient(f_quadratic, x)
    p = +grad   # ascent direction
    raised = False
    try:
        backtracking_line_search(f_quadratic, x, p, grad)
    except ValueError as e:
        raised = True
        print(f"    ValueError raised: {str(e)[:70]}...")
    assert assert_true(raised, "ValueError raised for non-descent direction")


def test_constraint_aware_merit():
    print("\n--- Test 4: constraint-aware merit (4.2) penalises infeasible step ---")
    def f_simple(x):
        return x[0]**2 + x[1]**2
    constraints_simple = {
        "A_eq": np.zeros((0, 2)), "d_eq": np.zeros(0),
        "A_ineq": np.array([[1.0, 0.0]]),
        "d_ineq": np.array([0.5]),
        "labels_ineq": ["x1_lb"],
    }
    x = np.array([1.0, 1.0])
    p = np.array([-1.5, -1.0])   # full step -> x1=-0.5, violates x1>=0.5
    grad = numerical_gradient(f_simple, x)
    alpha_pure = backtracking_line_search(f_simple, x, p, grad, mu=0.0, verbose=True)
    alpha_mu   = backtracking_line_search(f_simple, x, p, grad,
                                           constraints=constraints_simple, mu=50.0, verbose=True)
    x_pure = x + alpha_pure * p
    x_mu   = x + alpha_mu * p
    g_pure = constraints_simple["A_ineq"] @ x_pure - constraints_simple["d_ineq"]
    g_mu   = constraints_simple["A_ineq"] @ x_mu   - constraints_simple["d_ineq"]
    print(f"    Pure Armijo: alpha={alpha_pure:.4e}, g={g_pure[0]:.4f} ({'FEASIBLE' if g_pure[0]>=0 else 'infeasible'})")
    print(f"    mu=50 merit: alpha={alpha_mu:.4e},   g={g_mu[0]:.4f} ({'FEASIBLE' if g_mu[0]>=0 else 'infeasible'})")
    ok = assert_true(alpha_mu <= alpha_pure,
                     f"mu=50 is more conservative (alpha_mu={alpha_mu:.4e} <= alpha_pure={alpha_pure:.4e})")
    assert ok


def test_integration_qp_then_line_search():
    print("\n--- Test 5: Phase 3 step -> Phase 4 line search (integration) ---")
    n = 3
    constraints = build_constraints(n)
    dim = 3 * n
    x_target = np.full(dim, 1.0 / n)
    def f_obj(x):
        diff = np.array(x, dtype=float) - x_target
        return float(np.dot(diff, diff))
    x0 = np.full(dim, 0.3)
    B = np.eye(dim)
    grad = numerical_gradient(f_obj, x0)
    p, active_ineq, _ = solve_qp_subproblem(B, grad, x0, constraints)
    slope = float(grad @ p)
    print(f"    slope={slope:.4e} (descent: {'yes' if slope<0 else 'NO'})")
    alpha = backtracking_line_search(f_obj, x0, p, grad,
                                     constraints=constraints, mu=10.0, verbose=True)
    x_new = x0 + alpha * p
    ok1 = assert_true(f_obj(x_new) < f_obj(x0), f"f decreased")
    ok2 = assert_true(alpha > 0, f"valid alpha={alpha:.4e}")
    print(f"    violation: {max_violation(constraints, x0):.3e} -> {max_violation(constraints, x_new):.3e}")
    assert ok1 and ok2


if __name__ == "__main__":
    test_armijo_descent_and_decrease()
    test_armijo_must_backtrack()
    test_non_descent_raises()
    test_constraint_aware_merit()
    test_integration_qp_then_line_search()
    print("\nAll Phase 4 line search tests completed.")