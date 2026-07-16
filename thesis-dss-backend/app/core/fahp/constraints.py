"""
Implements the 5 constraints of Eq. 6.13 (Wang et al. Modified Fuzzy LLSM)
as constant linear-algebra objects: A_eq, d_eq, A_ineq, d_ineq, such that

    h(x) = A_eq   @ x - d_eq    must equal 0      (equality constraints)
    g(x) = A_ineq @ x - d_ineq  must be   >= 0     (inequality constraints)

x = [wL_1..wL_n, wM_1..wM_n, wU_1..wU_n]   (length 3n)

Why this module exists as a separate "build matrices" step rather than
evaluating each constraint with a Python loop every call: all 5 constraints
in Eq. 6.13 are LINEAR in x. That means their gradients are CONSTANT
matrices that do not depend on the current iterate. This is a fact about
the problem, not an approximation choice, and it is exactly what makes the
linearized constraints inside the SLSQP QP subproblem (Phase 3) exact
rather than a first-order approximation: g(x + p) = g(x) + A_ineq @ p
holds with equality for any p, not just to first order.

Building A_eq/A_ineq once (here) and reusing them for every outer SLSQP
iteration avoids re-deriving the same constant rows every iteration and
keeps qp_subproblem.py free of any knowledge of *what* the constraints
mean (it only ever sees "A @ x - d").

Constraint -> row mapping
--------------------------
Eq. 6.13 has 5 constraint families, for all i = 1..n:

  (1) wL_i + sum_{j != i} wU_j >= 1            -> n inequality rows
  (2) wU_i + sum_{j != i} wL_j <= 1            -> n inequality rows
                                                   (rewritten as
                                                    1 - wU_i - sum_{j!=i} wL_j >= 0)
  (3) sum_j wM_j = 1                           -> 1 equality row
  (4) sum_i (wL_i + wU_i) = 2                  -> 1 equality row
  (5) wU_i >= wM_i >= wL_i > 0                 -> 3n inequality rows
        (wU_i - wM_i >= 0), (wM_i - wL_i >= 0), (wL_i - eps >= 0)

Total: 5n inequality rows, 2 equality rows.
"""

import numpy as np

# Strict positivity in constraint (5), wL_i > 0, has to be turned into a
# closed inequality wL_i >= EPS_POSITIVITY for a numerical solver (no
# solver can enforce a strict ">"). This is a standard, documented
# relaxation -- not a methodological change, just how ">" becomes
# representable as "g(x) >= 0".
EPS_POSITIVITY = 1e-6


def _index_wL(i, n):
    return i


def _index_wM(i, n):
    return n + i


def _index_wU(i, n):
    return 2 * n + i


def build_constraints(n):
    """
    Build the constant constraint system for Eq. 6.13 given n
    (number of criteria / subcriteria being compared).

    Parameters
    ----------
    n : int
        Number of criteria. Decision vector x has length 3n.

    Returns
    -------
    dict with keys:
        "A_eq"   : np.ndarray, shape (2, 3n)
        "d_eq"   : np.ndarray, shape (2,)
        "A_ineq" : np.ndarray, shape (5n, 3n)
        "d_ineq" : np.ndarray, shape (5n,)
        "labels_ineq" : list[str], length 5n -- human-readable tag for
                         each inequality row, purely for debugging /
                         printing which constraint got activated.
    """
    dim = 3 * n

    # ---- Equality constraints (2 rows) ----
    A_eq = np.zeros((2, dim), dtype=float)
    d_eq = np.zeros(2, dtype=float)

    # (3) sum_j wM_j = 1
    for j in range(n):
        A_eq[0, _index_wM(j, n)] = 1.0
    d_eq[0] = 1.0

    # (4) sum_i (wL_i + wU_i) = 2
    for i in range(n):
        A_eq[1, _index_wL(i, n)] = 1.0
        A_eq[1, _index_wU(i, n)] = 1.0
    d_eq[1] = 2.0

    # ---- Inequality constraints (5n rows) ----
    n_ineq = 5 * n
    A_ineq = np.zeros((n_ineq, dim), dtype=float)
    d_ineq = np.zeros(n_ineq, dtype=float)
    labels_ineq = [""] * n_ineq

    row = 0

    # (1) wL_i + sum_{j!=i} wU_j - 1 >= 0   for each i
    for i in range(n):
        A_ineq[row, _index_wL(i, n)] = 1.0
        for j in range(n):
            if j != i:
                A_ineq[row, _index_wU(j, n)] = 1.0
        d_ineq[row] = 1.0
        labels_ineq[row] = f"c1_lower_bound_i{i}"
        row += 1

    # (2) 1 - wU_i - sum_{j!=i} wL_j >= 0   for each i
    for i in range(n):
        A_ineq[row, _index_wU(i, n)] = -1.0
        for j in range(n):
            if j != i:
                A_ineq[row, _index_wL(j, n)] = -1.0
        d_ineq[row] = -1.0
        labels_ineq[row] = f"c2_upper_bound_i{i}"
        row += 1

    # (5a) wU_i - wM_i >= 0
    for i in range(n):
        A_ineq[row, _index_wU(i, n)] = 1.0
        A_ineq[row, _index_wM(i, n)] = -1.0
        d_ineq[row] = 0.0
        labels_ineq[row] = f"c5a_U_ge_M_i{i}"
        row += 1

    # (5b) wM_i - wL_i >= 0
    for i in range(n):
        A_ineq[row, _index_wM(i, n)] = 1.0
        A_ineq[row, _index_wL(i, n)] = -1.0
        d_ineq[row] = 0.0
        labels_ineq[row] = f"c5b_M_ge_L_i{i}"
        row += 1

    # (5c) wL_i - EPS_POSITIVITY >= 0   (relaxed strict positivity)
    for i in range(n):
        A_ineq[row, _index_wL(i, n)] = 1.0
        d_ineq[row] = EPS_POSITIVITY
        labels_ineq[row] = f"c5c_L_positive_i{i}"
        row += 1

    assert row == n_ineq

    return {
        "A_eq": A_eq,
        "d_eq": d_eq,
        "A_ineq": A_ineq,
        "d_ineq": d_ineq,
        "labels_ineq": labels_ineq,
    }


def eval_equality(constraints, x):
    """h(x) = A_eq @ x - d_eq. Should be ~0 at a feasible point."""
    x = np.array(x, dtype=float)
    return constraints["A_eq"] @ x - constraints["d_eq"]


def eval_inequality(constraints, x):
    """g(x) = A_ineq @ x - d_ineq. Should be >= 0 at a feasible point."""
    x = np.array(x, dtype=float)
    return constraints["A_ineq"] @ x - constraints["d_ineq"]


def max_violation(constraints, x):
    """
    Convenience for Phase 5's debugging discipline ("print max constraint
    violation every iteration"). Returns a single scalar: the worst
    (largest-magnitude) violation across equalities (must be 0) and
    inequalities (must be >= 0).
    """
    h = eval_equality(constraints, x)
    g = eval_inequality(constraints, x)
    eq_violation = np.max(np.abs(h)) if h.size else 0.0
    ineq_violation = np.max(np.maximum(0.0, -g)) if g.size else 0.0
    return max(eq_violation, ineq_violation)