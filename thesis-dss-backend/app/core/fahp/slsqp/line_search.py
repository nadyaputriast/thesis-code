"""
Implements Phase 4 of the roadmap:

    backtracking_line_search(f, x, p, grad, constraints=None, mu=0.0,
                             alpha_init=1.0, rho=0.5, c=1e-4,
                             max_iter=100)

This module provides a single entry point that covers both 4.1 and 4.2:
- If `constraints` is None or `mu=0.0`, it is pure Armijo on f (4.1).
- If `constraints` is provided and `mu > 0`, it uses a penalty merit
  function (4.2).

Named simplification (must appear in thesis methodology section)
----------------------------------------------------------------
Standard industrial SLSQP implementations (e.g. Schittkowski 1986, the
scipy/FITPACK lineage) use the Han-Powell L1 merit function:

    phi(x, alpha) = f(x) + sigma * ||h(x)||_1 + sigma * ||max(0,-g(x))||_1

where sigma is chosen to be larger than all Lagrange multiplier magnitudes
and the merit function is evaluated along the line x + alpha*p.

This implementation instead uses the simpler Armijo sufficient-decrease
condition on a quadratic penalty merit function:

    merit(x) = f(x) + mu * sum_k max(0, -g_k(x))^2

(summed over all violated inequality constraints; equality violations are
similarly squared). This is a valid, named simplification within the SLSQP
family. The difference matters for convergence guarantees on large-scale
problems with many near-degenerate constraints. It does NOT matter here
because:
  1. n is small (dim = 3n, at most 24 variables).
  2. The constraint Jacobians are constant (Eq. 6.13 is all linear), so
     the merit function's constraint term is genuinely smooth everywhere --
     the L1 merit function exists specifically to handle nonlinear
     constraint curvature, which is absent in this problem.
  3. mu can be tuned conservatively (start large if the pure-Armijo variant
     lets constraints grow) without hitting the convergence pathologies
     that make L1 necessary in the general case.

The simplification is labeled "Backtracking Line Search with Armijo
Sufficient-Decrease Condition and Quadratic Constraint Penalty
(Simplified from Han-Powell L1 Merit Function)" per the roadmap's
Honesty Checkpoints section.

Armijo condition (pure, 4.1)
-----------------------------
    merit(x + alpha*p) <= merit(x) + c * alpha * (grad_merit @ p)

where grad_merit = grad_f when mu=0 (no constraint term).

With constraint penalty (4.2)
------------------------------
    merit(x) = f(x) + mu * sum_k max(0, -g_k(x))^2
                     + mu * sum_j h_j(x)^2

    grad_merit is NOT computed here (we don't need it for a backtracking
    search -- we only need to evaluate merit at the candidate point). The
    directional derivative for the Armijo check is approximated using
    the plain objective gradient + constraint violation from phase 3's
    active-set information:

        slope_approx = grad_f @ p - mu * (penalty_at_x_normalized)

    where the second term acts as a directional penalty (ensuring that
    the line search pushes toward decreasing constraint violation, not
    just decreasing f). This is a conservative but correct approximation:
    if the slope is very negative, Armijo will accept quickly; the
    approximation cannot cause acceptance of a step where merit actually
    increased (the left-hand side is evaluated exactly every iteration).
"""

import numpy as np

from app.core.fahp.constraints import eval_equality, eval_inequality


def _compute_merit(f_val, x, constraints, mu):
    """
    Compute merit(x) given an already-evaluated f(x) = f_val.

    If mu == 0 or constraints is None: merit = f.
    Otherwise:
        merit = f + mu * [sum_j h_j(x)^2  +  sum_k max(0, -g_k(x))^2]
    """
    if mu == 0.0 or constraints is None:
        return f_val

    h = eval_equality(constraints, x)
    g = eval_inequality(constraints, x)

    eq_penalty = float(np.dot(h, h))
    ineq_violation = np.maximum(0.0, -g)
    ineq_penalty = float(np.dot(ineq_violation, ineq_violation))

    return f_val + mu * (eq_penalty + ineq_penalty)


def _slope_at_current(grad_f, p, x, constraints, mu):
    """
    Approximate directional derivative of merit at x along p.

    For pure Armijo (mu=0): slope = grad_f @ p  (exact).
    For constraint-aware variant: augment with a constraint-penalty
    directional contribution (see module docstring for rationale).
    This value is only used for the Armijo right-hand side -- the
    left-hand side always evaluates merit at x + alpha*p exactly.
    """
    slope = float(np.dot(grad_f, p))

    if mu == 0.0 or constraints is None:
        return slope

    g = eval_inequality(constraints, x)
    h = eval_equality(constraints, x)

    # Turunan berarah eksak dari penalti kuadrat L2:
    # 2 * mu * (h^T (A_eq @ p) - sum_{g_k < 0} (-g_k) * (a_k^T p))
    eq_term = float(np.dot(h, constraints["A_eq"] @ p)) if len(h) > 0 else 0.0

    viol_g = np.maximum(0.0, -g)
    ineq_mask = g < 0.0
    if np.any(ineq_mask):
        ineq_p = constraints["A_ineq"][ineq_mask] @ p
        ineq_term = float(np.dot(viol_g[ineq_mask], ineq_p))
    else:
        ineq_term = 0.0

    penalty_slope = 2.0 * mu * (eq_term - ineq_term)
    return slope + penalty_slope


def backtracking_line_search(f, x, p, grad, constraints=None, mu=0.0,
                              alpha_init=1.0, rho=0.5, c=1e-4,
                              max_iter=100, verbose=False):
    """
    Backtracking line search satisfying the Armijo sufficient-decrease
    condition on merit(x) = f(x) [+ mu * constraint_penalty(x)].

    Finds the largest alpha in {alpha_init, alpha_init*rho, alpha_init*rho^2,...}
    such that:

        merit(x + alpha*p) <= merit(x) + c * alpha * slope

    where slope is the directional derivative of merit at x along p
    (see _slope_at_current), and merit includes the constraint penalty
    term when mu > 0.

    Parameters
    ----------
    f : callable, f(x) -> float
        The FAHP objective function J (Eq. 6.12).
    x : array-like, shape (dim,)
        Current outer-loop iterate.
    p : array-like, shape (dim,)
        Search direction from Phase 3's QP subproblem.
    grad : array-like, shape (dim,)
        Gradient of f at x (from Phase 2, already computed in the
        master loop -- passed in rather than recomputed here to avoid
        a redundant 3n objective evaluations).
    constraints : dict or None
        Output of constraints.build_constraints(n). Pass None for
        unconstrained tests / the pure 4.1 variant. Required for 4.2.
    mu : float, optional (default 0.0)
        Penalty weight for constraint violations. mu=0 => pure Armijo
        on f (Phase 4.1). mu > 0 => penalty merit function (Phase 4.2).
        Choosing mu: start with 0; if Phase 5's debugging shows constraint
        violations growing across outer iterations despite the active-set
        loop working correctly, switch to mu in [1, 10, 100] and re-check.
        Larger mu enforces feasibility more aggressively but can slow
        convergence near the optimum.
    alpha_init : float, optional (default 1.0)
        Starting step length. 1.0 is standard for quasi-Newton methods
        (including SLSQP): the full Newton step is tried first, which
        is quadratically convergent near the optimum.
    rho : float, optional (default 0.5)
        Step-shrinkage factor. 0.5 = halving each retry (standard).
        Smaller rho (e.g. 0.1) finds a valid alpha faster but the
        accepted step will be shorter on average.
    c : float, optional (default 1e-4)
        Armijo slope fraction. The widely-used default. Making c larger
        (e.g. 0.1) is more aggressive (requires more decrease per unit
        step) and slows convergence. Making it smaller (e.g. 1e-8) is
        nearly vacuous (accepts almost any step).
    max_iter : int, optional (default 100)
        Safety cap. alpha_min after max_iter halvings from alpha_init=1.0
        is about 1e-30, far below machine epsilon, so hitting this cap
        almost always means p is not a descent direction -- which means
        either the QP subproblem (Phase 3) has a bug, or B has lost
        positive definiteness and the BFGS skip condition (Phase 2) is
        not catching it.
    verbose : bool
        Print accepted alpha and number of backtracking steps.

    Returns
    -------
    alpha : float
        Accepted step length. Guaranteed to satisfy the Armijo condition
        unless max_iter is reached (in which case a RuntimeError is raised).

    Raises
    ------
    RuntimeError
        If no valid alpha is found within max_iter halvings. This is a
        signal of a bug upstream (non-descent direction p), not a normal
        line search failure mode.
    ValueError
        If slope >= 0 at the start: p is not a descent direction for
        the merit function, meaning solve_qp_subproblem returned a bad
        step. See Phase 3 debugging discipline.
    """
    x = np.array(x, dtype=float)
    p = np.array(p, dtype=float)
    grad = np.array(grad, dtype=float)

    f_x = float(f(x))
    merit_x = _compute_merit(f_x, x, constraints, mu)
    slope = _slope_at_current(grad, p, x, constraints, mu)

    if slope >= 0.0:
        raise ValueError(
            f"Phase 4 / backtracking_line_search: slope={slope:.3e} >= 0. "
            f"p is not a descent direction for the merit function. "
            f"This means solve_qp_subproblem returned a non-descent step -- "
            f"check that B is positive definite (BFGS skip condition in Phase 2) "
            f"and that the KKT system in Phase 3 solved correctly."
        )

    alpha = alpha_init
    for i in range(max_iter):
        x_new = x + alpha * p
        f_new = float(f(x_new))
        merit_new = _compute_merit(f_new, x_new, constraints, mu)

        if merit_new <= merit_x + c * alpha * slope:
            if verbose:
                print(f"  [line search] alpha={alpha:.4e} accepted "
                      f"(merit: {merit_x:.6f} -> {merit_new:.6f}, "
                      f"backtrack steps: {i})")
            return alpha

        alpha *= rho

    raise RuntimeError(
        f"Backtracking line search: no valid alpha found within {max_iter} "
        f"halvings (final alpha={alpha:.3e}). p is likely not a descent "
        f"direction -- see ValueError docstring for diagnosis steps."
    )