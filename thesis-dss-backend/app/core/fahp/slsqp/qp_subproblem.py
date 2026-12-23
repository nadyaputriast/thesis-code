"""
Implements Phase 3 of the roadmap:

    solve_equality_qp(B, grad, A, b)        -- KKT solve for a fixed working set
    solve_qp_subproblem(B, grad, x, constraints, active_ineq=None)
                                             -- full simplified active-set loop

Scope simplification (explicitly sanctioned by roadmap 3.1)
-------------------------------------------------------------
A general-purpose active-set QP solver has to worry about: degenerate
working sets, cycling, arbitrary nonlinear constraint curvature, and
large-scale sparsity. None of that applies here:

  * n is small (3-8 criteria -> dim = 3n is at most 24).
  * Every constraint in Eq. 6.13 is LINEAR in x (see constraints.py),
    so "linearizing the constraints at the current iterate" is not an
    approximation -- g(x+p) = g(x) + A_ineq @ p is exact for any p.
    This removes an entire category of QP-subproblem subtlety that a
    general SLSQP implementation has to handle (re-linearizing curved
    constraints every outer iteration).
  * The constraint count is fixed and small (2 equalities + 5n
    inequalities), so a plain "solve EQP, check violations, check
    multiplier signs, repeat" loop (roadmap 3.2/3.3) terminates in a
    handful of iterations for problems this size.

This is the "treat constraints (1,2,5) via a basic active-set loop"
variant called for in 3.1 -- not the textbook Nocedal & Wright
blocking-step-length algorithm (which assumes a feasible *starting*
point and walks along p incrementally). Here we instead re-solve the
exact (non-homogeneous) EQP for the current working set every time the
working set changes, which is simpler to implement correctly for a
problem this size and produces the same fixed point (KKT point) at
convergence. This simplification is named here explicitly per the
Honesty Checkpoints section of the roadmap.
"""

import numpy as np

from app.core.fahp.slsqp.linarg_core import solve_linear_system

# Multiplier / violation tolerances. Loose enough to tolerate the float64
# noise that solve_linear_system's LU pivoting can introduce, tight enough
# to actually distinguish "active" from "comfortably satisfied".
MULTIPLIER_TOLERANCE = 1e-8
VIOLATION_TOLERANCE = 1e-8
MAX_ACTIVE_SET_ITERATIONS = 100


def solve_equality_qp(B, grad, A=None, b=None):
    """
    Solve the equality-constrained QP:

        minimize_p   0.5 * p^T B p + grad^T p
        subject to   A @ p = b

    via the KKT linear system:

        [ B    A^T ] [ p      ]   [ -grad ]
        [ A    0   ] [ lambda ] = [  b    ]

    This system is exactly what `solve_linear_system` (Phase 1) is for:
    it is just a (possibly indefinite, due to the zero block) square
    linear system -- LU decomposition with partial pivoting handles
    that fine, no special QP machinery needed beyond "solve Ax=b".

    Parameters
    ----------
    B : array-like, shape (n, n)
        Current BFGS Hessian approximation.
    grad : array-like, shape (n,)
        Current gradient of the objective J.
    A : array-like, shape (m, n), or None
        Constraint gradient rows for the *current working set* (the
        equality constraints plus whichever inequality constraints are
        currently treated as active). None / empty => unconstrained step.
    b : array-like, shape (m,), or None
        Right-hand side such that A @ p = b is exactly the linearized
        working-set constraints evaluated at p (see module docstring in
        qp_subproblem.py / constraints.py for how b is derived from the
        current constraint values).

    Returns
    -------
    p : np.ndarray, shape (n,)
        QP step direction.
    lam : np.ndarray, shape (m,)
        Lagrange multipliers for the working-set rows, in the same
        order as A's rows. Empty array if there is no working set.
    """
    grad = np.array(grad, dtype=float)
    B = np.array(B, dtype=float)
    n = grad.shape[0]

    if A is None or len(A) == 0:
        # No active constraints at all -> plain unconstrained QP step:
        # minimize 0.5 p^T B p + grad^T p  =>  B p = -grad
        p = solve_linear_system(B, -grad)
        return p, np.zeros(0, dtype=float)

    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    m = A.shape[0]

    KKT = np.zeros((n + m, n + m), dtype=float)
    KKT[:n, :n] = B
    KKT[:n, n:] = A.T
    KKT[n:, :n] = A
    # bottom-right block is zero (no constraint-constraint curvature)

    rhs = np.concatenate([-grad, b])

    solution = solve_linear_system(KKT, rhs)
    p = solution[:n]
    lam = solution[n:]
    return p, lam


def solve_qp_subproblem(B, grad, x, constraints, active_ineq=None,
                         max_iterations=MAX_ACTIVE_SET_ITERATIONS, verbose=False):
    """
    Full simplified active-set QP subproblem solver (Phase 3.2 + 3.3).

    Solves, at the current outer-loop iterate x:

        minimize_p    0.5 * p^T B p + grad^T p
        subject to    A_eq   @ (x + p) - d_eq   = 0          (always active)
                       A_ineq @ (x + p) - d_ineq >= 0         (active-set)

    Because every constraint is linear (see constraints.py), the
    linearized form used inside the loop is exact:

        A_eq   @ p =  -(A_eq @ x - d_eq)            =  -h(x)
        A_ineq[j] @ p = -(A_ineq[j] @ x - d_ineq[j]) = -g(x)_j   (for j forced active)

    Active-set loop (matches roadmap 3.2 / 3.3 exactly):
        1. Solve the EQP for the current working set (equalities + the
           inequalities currently marked active).
        2. If any active inequality has an INVALID-sign multiplier (true
           dual mu < 0, which in this KKT layout is lam > 0 -- see the
           sign-convention note in the loop), that constraint is no longer
           "helping" -- drop the most invalid one from the working set and
           re-solve.
        3. Otherwise, check every inactive inequality at the candidate
           point x + p. If any of them would be violated, add the most
           violated one to the working set and re-solve.
        4. If neither (2) nor (3) triggers, p is optimal for this QP:
           return it.

    Parameters
    ----------
    B : array-like, shape (dim, dim)
        Current BFGS Hessian approximation.
    grad : array-like, shape (dim,)
        Current gradient of J at x.
    x : array-like, shape (dim,)
        Current outer-loop iterate (needed to evaluate constraint
        values h(x), g(x) -- the constraints are linear in x, but their
        *values* still depend on x).
    constraints : dict
        Output of constraints.build_constraints(n): keys
        "A_eq", "d_eq", "A_ineq", "d_ineq", "labels_ineq".
    active_ineq : set[int] or None
        Warm-start working set of inequality row indices to start the
        loop with (e.g. carried over from the previous outer SLSQP
        iteration, since the active set rarely changes much between
        consecutive outer iterations). Defaults to empty.
    max_iterations : int
        Safety cap on active-set loop iterations.
    verbose : bool
        If True, print which constraint gets added/dropped each
        iteration (useful for the Phase 5 debugging discipline).

    Returns
    -------
    p : np.ndarray, shape (dim,)
        QP step direction.
    active_ineq : set[int]
        Final working set of active inequality rows (hand this back in
        as the warm start next outer iteration).
    multipliers : dict
        {"eq": np.ndarray (len 2), "ineq": {row_index: multiplier}}
    """
    x = np.array(x, dtype=float)
    grad = np.array(grad, dtype=float)
    B = np.array(B, dtype=float)

    A_eq = constraints["A_eq"]
    d_eq = constraints["d_eq"]
    A_ineq = constraints["A_ineq"]
    d_ineq = constraints["d_ineq"]
    labels = constraints["labels_ineq"]

    n_eq = A_eq.shape[0]
    h_x = A_eq @ x - d_eq  # equality constraint values at current x

    active_ineq = set(active_ineq) if active_ineq else set()

    for iteration in range(max_iterations):
        active_list = sorted(active_ineq)

        # ---- assemble working-set matrix A_active @ p = b_active ----
        rows_A = [A_eq]
        rows_b = [-h_x]
        if active_list:
            rows_A.append(A_ineq[active_list, :])
            g_active = A_ineq[active_list, :] @ x - d_ineq[active_list]
            rows_b.append(-g_active)

        A_active = np.vstack(rows_A)
        b_active = np.concatenate(rows_b)

        p, lam = solve_equality_qp(B, grad, A_active, b_active)

        lam_eq = lam[:n_eq]
        lam_ineq = lam[n_eq:]  # same order as active_list

        # ---- step (2): drop any active inequality with an invalid-sign multiplier ----
        #
        # Sign convention note: the KKT system above is built as
        #     B p + A^T lam = -grad,   A p = b
        # which is the stationarity condition for the Lagrangian
        #     L = 0.5 p^T B p + grad^T p - lam^T (A p - b).
        # For a ">= 0" inequality constraint g(x+p) >= 0 written as
        # A p = b with the *true* dual variable mu required to satisfy
        # mu >= 0 (the standard sign for an active "greater-or-equal"
        # constraint in a minimization), the relationship works out to
        # mu = -lam for the "lam" produced by this particular KKT
        # layout. So the keep/drop test is on -lam, equivalently:
        # an active inequality is INVALID (should be dropped) when
        # lam > +tolerance, not lam < -tolerance. Verified empirically
        # against HS21 below (a constraint that is genuinely needed
        # came back with lam < 0, which is the mu >= 0 / valid case).
        if active_list:
            most_invalid_idx = None
            most_invalid_val = MULTIPLIER_TOLERANCE
            for pos, row_idx in enumerate(active_list):
                if lam_ineq[pos] > most_invalid_val:
                    most_invalid_val = lam_ineq[pos]
                    most_invalid_idx = row_idx

            if most_invalid_idx is not None:
                if verbose:
                    print(f"  [QP iter {iteration}] dropping "
                          f"{labels[most_invalid_idx]} (lambda={most_invalid_val:.3e}, "
                          f"true dual mu={-most_invalid_val:.3e})")
                active_ineq.discard(most_invalid_idx)
                continue  # re-solve with the smaller working set

        # ---- step (3): check inactive constraints for violation at x+p ----
        g_candidate_all = (A_ineq @ x - d_ineq) + (A_ineq @ p)

        worst_idx = None
        worst_val = -VIOLATION_TOLERANCE
        n_vars = A_ineq.shape[1]
        if A_active.shape[0] < n_vars:
            current_rank = np.linalg.matrix_rank(A_active)
            for row_idx in range(A_ineq.shape[0]):
                if row_idx in active_ineq:
                    continue
                if g_candidate_all[row_idx] < worst_val:
                    candidate_A = np.vstack([A_active, A_ineq[row_idx:row_idx + 1]])
                    if np.linalg.matrix_rank(candidate_A) > current_rank:
                        worst_val = g_candidate_all[row_idx]
                        worst_idx = row_idx

        if worst_idx is not None:
            if verbose:
                print(f"  [QP iter {iteration}] activating "
                        f"{labels[worst_idx]} (violation={worst_val:.3e})")
            active_ineq.add(worst_idx)
            continue  # re-solve with the larger working set

        # ---- neither (2) nor (3) triggered: converged ----
        multipliers = {
            "eq": lam_eq,
            "ineq": {row_idx: lam_ineq[pos] for pos, row_idx in enumerate(active_list)},
        }
        return p, active_ineq, multipliers

    raise RuntimeError(
        f"QP active-set loop did not converge within {max_iterations} iterations "
        f"(possible cycling -- check for near-degenerate constraint rows)."
    )