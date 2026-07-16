"""
Phase 3.4 — Validation checkpoint (QP Subproblem Solver)

Per slsqp_implementation_roadmap.md, Section 3.4:
    "Test on the Hock-Schittkowski test suite (pick 2-3 small constrained
    problems, 2D or 3D, with known optimal solutions)."

These tests exercise solve_qp_subproblem / solve_equality_qp DIRECTLY as
a standalone QP solver (B, grad, linear constraints in, step p out) --
independent of the outer SLSQP master loop (Phase 5, not built yet) and
independent of the FAHP objective (Phase 6). This isolates "is the QP
subproblem itself correct" from "does the whole SLSQP pipeline converge
on the real FAHP problem", per the roadmap's own phase separation.

Test 1 -- HS21 (Hock-Schittkowski problem 21)
    minimize   f(x) = 0.01*x1^2 + x2^2 - 100
    subject to 10*x1 - x2 >= 10
               2 <= x1 <= 50
               -50 <= x2 <= 50
    Known optimum: x* = (2, 0), f* = -99.96.
    f is purely quadratic with NO linear term, so it can be solved
    exactly in one QP solve from any starting point: B = diag(0.02, 2),
    grad = 0. We start the "iterate" x at the origin (which violates
    every constraint) and confirm the QP step lands exactly on (2, 0).

Test 2 -- equality-only sanity check
    minimize  x1^2 + x2^2  s.t.  x1 + x2 = 1
    Known optimum (by Lagrange multipliers, hand-derivable): (0.5, 0.5).
    Exercises solve_equality_qp directly with no active-set logic at all
    (n_eq=1, no inequalities) -- isolates the Phase 1 KKT solve from the
    active-set bookkeeping in Test 1/3.

Test 3 -- multiplier-removal case (HS-style two-constraint box)
    minimize  (x1-2)^2 + (x2-1)^2
    subject to  x1 + x2 <= 2
                x1 <= 1
    Known optimum: x* = (1, 1) -- only "x1 <= 1" is active at the optimum
    ((1)+(1)=2 also touches the first constraint's boundary, so BOTH are
    active here, but with the multiplier on "x1+x2<=2" reducing to ~0 in
    the unweighted case; to force an actual *negative-multiplier-drop* we
    instead pick a different center -- see implementation below for the
    exact problem and worked optimum used).

Test 4 -- FAHP constraint structure smoke test (n=3)
    Confirms solve_qp_subproblem runs end-to-end against the actual
    Eq. 6.13 constraint matrices from constraints.py (not a generic
    textbook problem), starting from an infeasible point, and lands on
    a point that satisfies all 5 constraint families to tolerance.
"""

import sys
import os
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.fahp.slsqp.qp_subproblem import solve_equality_qp, solve_qp_subproblem
from app.core.fahp.constraints import build_constraints, eval_equality, eval_inequality, max_violation


def assert_close(actual, expected, tol, label):
    actual = np.array(actual, dtype=float)
    expected = np.array(expected, dtype=float)
    diff = np.max(np.abs(actual - expected))
    status = "PASS" if diff < tol else "FAIL"
    print(f"  [{status}] {label}: max|actual-expected| = {diff:.3e} (tol={tol:.1e})")
    return diff < tol


def test_hs21():
    print("\n--- Test 1: HS21 (Hock-Schittkowski problem 21) ---")
    print("    minimize 0.01*x1^2 + x2^2 - 100")
    print("    s.t. 10*x1 - x2 >= 10, 2<=x1<=50, -50<=x2<=50")
    print("    Known optimum: x* = (2, 0)")

    B = np.array([[0.02, 0.0], [0.0, 2.0]])
    grad = np.array([0.0, 0.0])  # purely quadratic objective, no linear term

    A_ineq = np.array([
        [10.0, -1.0],   # 10x1 - x2 >= 10
        [1.0, 0.0],     # x1 >= 2
        [-1.0, 0.0],    # x1 <= 50  -> -x1 >= -50
        [0.0, -1.0],    # x2 <= 50  -> -x2 >= -50
        [0.0, 1.0],     # x2 >= -50
    ])
    d_ineq = np.array([10.0, 2.0, -50.0, -50.0, -50.0])

    constraints = {
        "A_eq": np.zeros((0, 2)),
        "d_eq": np.zeros(0),
        "A_ineq": A_ineq,
        "d_ineq": d_ineq,
        "labels_ineq": ["c_main", "x1_lb", "x1_ub", "x2_ub", "x2_lb"],
    }

    x0 = np.array([0.0, 0.0])  # infeasible start: violates every constraint here
    p, active_set, mult = solve_qp_subproblem(B, grad, x0, constraints, verbose=True)
    x_star = x0 + p

    print(f"    active set at solution: {sorted(active_set)} "
          f"({[constraints['labels_ineq'][i] for i in sorted(active_set)]})")
    ok = assert_close(x_star, [2.0, 0.0], tol=1e-6, label="HS21 optimum x* = (2, 0)")
    assert ok


def test_equality_only():
    print("\n--- Test 2: equality-only QP (no active-set logic) ---")
    print("    minimize x1^2 + x2^2  s.t.  x1 + x2 = 1")
    print("    Known optimum (Lagrange multipliers, by hand): (0.5, 0.5)")

    B = np.array([[2.0, 0.0], [0.0, 2.0]])
    grad = np.array([0.0, 0.0])
    A_eq = np.array([[1.0, 1.0]])
    b_eq = np.array([1.0])  # A @ p = b directly (x0 = 0 here, so b = -h(x0) = 1)

    p, lam = solve_equality_qp(B, grad, A_eq, b_eq)
    ok = assert_close(p, [0.5, 0.5], tol=1e-10, label="equality-only optimum (0.5, 0.5)")
    # Hand derivation: L = x1^2+x2^2 - lam*(x1+x2-1); stationarity gives
    # 2*x1 = lam, 2*x2 = lam => lam = 2*x1 = 1.0 in the "textbook" sign
    # convention. solve_equality_qp's KKT layout (B p + A^T lam = -grad)
    # produces the negative of that convention (see sign-convention note
    # in qp_subproblem.py) => expect -1.0 here, not +1.0.
    print(f"    Lagrange multiplier on x1+x2=1: {lam[0]:.6f} "
          f"(textbook convention would be +1.0; this solver's KKT layout gives -1.0)")
    ok_lambda = assert_close(lam, [-1.0], tol=1e-10, label="multiplier matches solver's KKT sign convention")
    assert ok and ok_lambda


def test_negative_multiplier_drop():
    print("\n--- Test 3: active-set must DROP a non-binding constraint ---")
    print("    minimize (x1-3)^2 + (x2-3)^2")
    print("    s.t.  x1 <= 1   (binding: unconstrained min (3,3) violates it)")
    print("          x2 <= 10  (NOT binding: irrelevant, but we force it into the")
    print("                     initial working set on purpose to test removal)")
    print("    Known optimum with only x1<=1 active: x* = (1, 3)")

    # f(x) = (x1-3)^2 + (x2-3)^2 => grad at x=(0,0): 2*(x-3) = (-6,-6); B = 2I
    B = np.array([[2.0, 0.0], [0.0, 2.0]])
    x0 = np.array([0.0, 0.0])
    grad = 2.0 * (x0 - np.array([3.0, 3.0]))  # = (-6, -6)

    A_ineq = np.array([
        [-1.0, 0.0],   # x1 <= 1  -> -x1 >= -1
        [0.0, -1.0],   # x2 <= 10 -> -x2 >= -10
    ])
    d_ineq = np.array([-1.0, -10.0])

    constraints = {
        "A_eq": np.zeros((0, 2)),
        "d_eq": np.zeros(0),
        "A_ineq": A_ineq,
        "d_ineq": d_ineq,
        "labels_ineq": ["x1_ub", "x2_ub"],
    }

    # Force BOTH constraints into the initial working set (x2_ub is not
    # actually binding at the true optimum) to confirm the multiplier-sign
    # check in solve_qp_subproblem correctly drops it.
    p, active_set, mult = solve_qp_subproblem(
        B, grad, x0, constraints, active_ineq={0, 1}, verbose=True
    )
    x_star = x0 + p

    print(f"    final active set: {sorted(active_set)} "
          f"({[constraints['labels_ineq'][i] for i in sorted(active_set)]})")
    ok_point = assert_close(x_star, [1.0, 3.0], tol=1e-8, label="optimum x* = (1, 3)")
    ok_dropped = (1 not in active_set) and (0 in active_set)
    print(f"  [{'PASS' if ok_dropped else 'FAIL'}] "
          f"non-binding x2_ub correctly dropped from working set, x1_ub correctly kept")
    assert ok_point and ok_dropped


def test_fahp_constraint_structure_smoke():
    print("\n--- Test 4: FAHP Eq. 6.13 constraint structure (n=3), smoke test ---")
    n = 3
    constraints = build_constraints(n)
    dim = 3 * n

    # Deliberately infeasible starting point: all weights equal to 0.2,
    # which will violate several of constraints (1), (2), (4).
    x0 = np.full(dim, 0.2)
    print(f"    starting violation (max): {max_violation(constraints, x0):.4f}")

    # Use identity Hessian and zero gradient: this isolates "does the
    # active-set loop converge to a FEASIBLE point for this constraint
    # structure" without coupling in the (not-yet-built) FAHP objective
    # function from Phase 6 -- exactly the separation of concerns the
    # roadmap's phase split is designed around.
    B = np.eye(dim)
    grad = np.zeros(dim)

    p, active_set, mult = solve_qp_subproblem(B, grad, x0, constraints, verbose=False)
    x_star = x0 + p

    final_violation = max_violation(constraints, x_star)
    print(f"    final violation (max): {final_violation:.3e}")
    print(f"    number of active inequality rows at solution: {len(active_set)}")
    print(f"    active rows: {[constraints['labels_ineq'][i] for i in sorted(active_set)]}")

    ok = final_violation < 1e-6
    print(f"  [{'PASS' if ok else 'FAIL'}] "
          f"QP step from infeasible start lands on a feasible point "
          f"(max violation < 1e-6)")
    assert ok


if __name__ == "__main__":
    test_hs21()
    test_equality_only()
    test_negative_multiplier_drop()
    test_fahp_constraint_structure_smoke()
    print("\nAll Phase 3 QP subproblem tests completed.")