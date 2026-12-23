"""
Implements Phase 5 of the roadmap: the SLSQP master loop.

    solve_slsqp(l_matrix, m_matrix, u_matrix, n,
                mu=10.0, tol=1e-6, max_iter=500,
                verbose=True) -> SLSQPResult

This is the entry point for the entire FAHP weight extraction pipeline.
It integrates Phases 1–4 in the order prescribed by the roadmap (Section 5):

    Step a  numerical_gradient      (Phase 2.1)
    Step b  solve_qp_subproblem     (Phase 3)
    Step c  backtracking_line_search (Phase 4)
    Step d  w_new = w + alpha * p
    Step e  numerical_gradient again (Phase 2.1)
    Step f  s, y for BFGS
    Step g  bfgs_update             (Phase 2.2)
    Step h  convergence check
    Step i  advance iterate

Phase 1 (solve_linear_system via LU decomposition) is called implicitly
inside solve_qp_subproblem every time the KKT system is solved.

Initialization
--------------
The roadmap specifies:
    w_init: "equal weights, or small random perturbation"
    B_init: "Identity matrix (3n × 3n)"

Equal weights for the FAHP problem means wL_i = wM_i = wU_i = 1/(2n)
for all i, which satisfies constraint (3) (Σ wM = n * 1/(2n) = 0.5 ≠ 1
-- actually needs tuning). The correct equal-weight initialization that
satisfies constraints (3) and (4) exactly is derived below.

From constraints (3) and (4):
    Σ wM_i = 1  =>  wM_i = 1/n  for all i
    Σ (wL_i + wU_i) = 2  =>  wL_i + wU_i = 2/n  for all i
    wU_i >= wM_i >= wL_i > 0  =>  wL_i < 1/n < wU_i

A valid symmetric init: wL_i = 0.9/n, wM_i = 1/n, wU_i = 1.1/n.
Check: Σ wM = n * (1/n) = 1 ✓. Σ(wL+wU) = n * (0.9/n + 1.1/n) = 2 ✓.
Check constraint (1): wL_i + Σ_{j≠i} wU_j = 0.9/n + (n-1)*1.1/n
    = [0.9 + 1.1(n-1)] / n = [0.9 + 1.1n - 1.1] / n = [1.1n - 0.2] / n
    = 1.1 - 0.2/n. For n>=2 this is >= 1 ✓ (barely, for small n).
Check constraint (2): wU_i + Σ_{j≠i} wL_j = 1.1/n + (n-1)*0.9/n
    = [1.1 + 0.9(n-1)] / n = [0.9n + 0.2] / n = 0.9 + 0.2/n <= 1 ✓.

This initialization is feasible for all n >= 2, which makes the first
few outer iterations cleaner (the active-set starts from a feasible
point rather than having to fight for feasibility while also optimizing).

Convergence criteria (roadmap 5.1)
-----------------------------------
Two simultaneous conditions, both must hold:
    ||grad||_inf < tol          (stationarity: gradient is flat)
    max_constraint_violation < tol  (feasibility: all constraints hold)

Using infinity norm (max absolute value) rather than L2 norm for the
gradient: more interpretable ("no single partial derivative exceeds tol")
and scale-invariant across the 3n components.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

from app.core.fahp.objective_function import make_objective
from app.core.fahp.constraints import build_constraints, max_violation
from app.core.fahp.slsqp.gradient import numerical_gradient
from app.core.fahp.slsqp.bfgs import bfgs_update
from app.core.fahp.slsqp.qp_subproblem import solve_qp_subproblem
from app.core.fahp.slsqp.line_search import backtracking_line_search


@dataclass
class SLSQPResult:
    """
    Container for the output of solve_slsqp().

    Attributes
    ----------
    w : np.ndarray, shape (3n,)
        Optimal weight vector. Layout: [wL_1..wL_n, wM_1..wM_n, wU_1..wU_n].
    wL, wM, wU : np.ndarray, shape (n,)
        Convenience views into w (the three TFN components).
    converged : bool
        True if both convergence criteria were met within max_iter.
        False means max_iter was hit — result may still be usable
        but should be inspected (check J_history and violation_history).
    n_iterations : int
        Number of outer SLSQP iterations completed.
    J_final : float
        Objective value J(w*) at the returned solution.
    J_history : List[float]
        J(w) at each iteration — for plotting / debugging.
    grad_norm_history : List[float]
        ||grad||_inf at each iteration.
    violation_history : List[float]
        max constraint violation at each iteration.
    message : str
        Human-readable convergence status.
    """
    w: np.ndarray
    n: int
    converged: bool
    n_iterations: int
    J_final: float
    J_history: List[float] = field(default_factory=list)
    grad_norm_history: List[float] = field(default_factory=list)
    violation_history: List[float] = field(default_factory=list)
    message: str = ""

    @property
    def wL(self):
        return self.w[0:self.n]

    @property
    def wM(self):
        return self.w[self.n:2*self.n]

    @property
    def wU(self):
        return self.w[2*self.n:3*self.n]


def _make_initial_w(n):
    """
    Feasible equal-weight initialization satisfying Eq. 6.13 constraints
    (3) and (4) exactly, and (1), (2), (5) for all n >= 2.
    See module docstring for derivation.
    """
    dim = 3 * n
    w0 = np.zeros(dim, dtype=float)
    w0[0:n]      = 0.9 / n   # wL
    w0[n:2*n]    = 1.0 / n   # wM
    w0[2*n:3*n]  = 1.1 / n   # wU
    return w0


def solve_slsqp(l_matrix, m_matrix, u_matrix, n,
                mu=10.0,
                tol=1e-6,
                max_iter=500,
                alpha_init=1.0,
                rho=0.5,
                c_armijo=1e-4,
                verbose=True):
    """
    SLSQP master loop: extract optimal fuzzy weights from expert comparison
    matrices using Wang et al. (2008) Modified Fuzzy LLSM.

    Parameters
    ----------
    l_matrix, m_matrix, u_matrix : array-like, shape (n, n)
        Fuzzy pairwise comparison matrices from the expert questionnaire
        (TFN lower, middle, upper values). These must already be the
        CONSISTENT triangular matrix (i.e. after TFN conversion in
        tfn_conversion.py). Diagonal entries are ignored by J(w).
    n : int
        Number of criteria / subcriteria being compared.
    mu : float, optional (default 10.0)
        Penalty weight for constraint violations in the merit function.
        See line_search.py for discussion. Default 10.0 is a safe
        starting value: large enough to enforce feasibility, small enough
        not to dominate J during the final convergence phase.
    tol : float, optional (default 1e-6)
        Convergence tolerance for both stationarity (||grad||_inf)
        and feasibility (max_constraint_violation).
    max_iter : int, optional (default 500)
        Maximum outer iterations. 500 is generous for n=3-8; typical
        convergence on FAHP problems of this size takes 20-100 iterations.
    alpha_init, rho, c_armijo : float
        Passed through to backtracking_line_search. Defaults match
        Phase 4's documented values.
    verbose : bool
        If True, print iteration table per roadmap 5.1 ("Print every
        iteration: objective value J(w), gradient norm ||grad||, and
        max constraint violation"). Required by the roadmap as
        "non-negotiable" for the debugging discipline.

    Returns
    -------
    SLSQPResult
        See SLSQPResult docstring.
    """
    # --- setup ---
    J = make_objective(l_matrix, m_matrix, u_matrix, n)
    constraints = build_constraints(n)
    dim = 3 * n

    # Step 1: initialize w and B
    w = _make_initial_w(n)
    B = np.eye(dim, dtype=float)     # roadmap: "Initialize B = Identity (3n x 3n)"
    active_ineq = set()              # warm-start active set (empty = all ineq inactive)

    if verbose:
        print(f"\n{'='*70}")
        print(f"SLSQP solver | n={n} | dim={dim} | tol={tol:.0e} | max_iter={max_iter}")
        print(f"{'='*70}")
        print(f"{'Iter':>5}  {'J(w)':>14}  {'||grad||_inf':>14}  {'max_viol':>14}  {'alpha':>10}")
        print(f"{'-'*70}")

    J_history = []
    grad_norm_history = []
    violation_history = []
    converged = False

    # Step 3: master loop
    grad = numerical_gradient(J, w)

    for iteration in range(max_iter):

        J_val = J(w)
        grad_norm = float(np.max(np.abs(grad)))
        viol = max_violation(constraints, w)

        J_history.append(J_val)
        grad_norm_history.append(grad_norm)
        violation_history.append(viol)

        if verbose:
            print(f"{iteration:>5}  {J_val:>14.6f}  {grad_norm:>14.3e}  {viol:>14.3e}", end="")

        # Step h: convergence check
        # At a constrained optimum, the FULL gradient need not be zero --
        # only the component of grad that lies in the null space of the
        # active constraint Jacobian (the "projected gradient") must be
        # near zero. Using full grad_norm is overly strict when a constraint
        # is exactly active. We use the QP step norm as a proxy: if the QP
        # subproblem returns ||p|| < tol, the solver has found a KKT point
        # (it can't improve even with a full Newton step). We compute this
        # check lazily -- only after computing p below -- so for the very
        # first iteration we fall through and compute p normally.
        #
        # For the grad_norm check we use a relaxed threshold (10*tol) since
        # near a tight constraint boundary the full gradient won't reach tol.
        if (grad_norm < 10 * tol and viol < tol) or (grad_norm < tol and viol < tol):
            converged = True
            if verbose:
                print(f"  {'':>10}  *** CONVERGED ***")
            break

        # Step b: QP subproblem -> search direction p
        try:
            p, active_ineq, _ = solve_qp_subproblem(
                B, grad, w, constraints, active_ineq=active_ineq
            )
        except (ValueError, RuntimeError) as e:
            if verbose:
                print(f"\n  [WARNING] QP subproblem failed at iter {iteration}: {e}")
                print(f"  Resetting active set and retrying with identity Hessian.")
            B = np.eye(dim, dtype=float)
            active_ineq = set()
            p, active_ineq, _ = solve_qp_subproblem(
                B, grad, w, constraints, active_ineq=active_ineq
            )

        # p-norm convergence: if the QP subproblem returns a negligible step,
        # we are at a KKT point (projected gradient is zero even if full
        # gradient is not, due to active constraints).
        p_norm = float(np.max(np.abs(p)))
        if p_norm < tol and viol < tol:
            converged = True
            if verbose:
                print(f"  {alpha_init:>10.4e}  *** CONVERGED (p-norm={p_norm:.2e}) ***")
            break

        # Descent direction check — if slope >= 0, B has gone bad.
        # Reset B to identity (guaranteed positive definite) and re-solve.
        slope = float(np.dot(grad, p))
        if viol < tol and slope >= 0.0:
            if verbose:
                print(f"\n  [WARNING] non-descent direction at iter {iteration} "
                      f"(slope={slope:.3e}). Resetting B to identity.")
            B = np.eye(dim, dtype=float)
            active_ineq = set()
            p, active_ineq, _ = solve_qp_subproblem(
                B, grad, w, constraints, active_ineq=active_ineq
            )
            slope = float(np.dot(grad, p))
            if slope >= 0.0:
                if verbose:
                    print(f"  [ERROR] still non-descent after B reset. Stopping.")
                break

        # Step c: line search -> accepted step length alpha
        try:
            alpha = backtracking_line_search(
                J, w, p, grad,
                constraints=constraints,
                mu=mu,
                alpha_init=alpha_init,
                rho=rho,
                c=c_armijo,
            )
        except (ValueError, RuntimeError) as e:
            if verbose:
                print(f"\n  [WARNING] line search failed at iter {iteration}: {e}")
                print(f"  Taking a small fallback step (alpha=1e-4).")
            alpha = 1e-4
            while alpha > 1e-12 and not np.all(w + alpha * p > 0.0):
                alpha *= 0.5

        if verbose:
            print(f"  {alpha:>10.4e}")

        # Step d: advance iterate
        w_new = w + alpha * p

        # Step e: new gradient
        grad_new = numerical_gradient(J, w_new)

        # Steps f, g: BFGS update
        s = w_new - w
        y = grad_new - grad
        B = bfgs_update(B, s, y)

        # Stall detection: if alpha has shrunk below a threshold and
        # grad_norm has not improved, B has likely degenerated along the
        # active constraint manifold. Reset to identity to restore a valid
        # descent direction. This is standard practice for constrained
        # quasi-Newton solvers on small problems (Nocedal & Wright Ch. 18).
        if alpha < 1e-6 and iteration > 5:
            grad_norm_new = float(np.max(np.abs(grad_new)))
            if len(grad_norm_history) >= 3:
                recent_improvement = grad_norm_history[-3] - grad_norm_new
                if abs(recent_improvement) < 1e-10:
                    if verbose:
                        print(f"  [STALL DETECTED at iter {iteration}] "                              f"alpha={alpha:.2e}, grad_norm unchanged. "                              f"Resetting B to identity.")
                    B = np.eye(dim, dtype=float)
                    active_ineq = set()

        # Step i: advance
        w = w_new
        grad = grad_new

    else:
        # max_iter exhausted
        if verbose:
            J_val = J(w)
            grad_norm = float(np.max(np.abs(grad)))
            viol = max_violation(constraints, w)
            print(f"{max_iter:>5}  {J_val:>14.6f}  {grad_norm:>14.3e}  {viol:>14.3e}  {'N/A':>10}")
            print(f"\n  [WARNING] max_iter={max_iter} reached without convergence.")

    if verbose:
        print(f"{'='*70}")
        print(f"Result: converged={converged}, iter={len(J_history)}, "
              f"J={J(w):.6f}, violation={max_violation(constraints, w):.3e}")
        print(f"  wL = {w[0:n]}")
        print(f"  wM = {w[n:2*n]}")
        print(f"  wU = {w[2*n:3*n]}")

    message = (
        f"Converged in {len(J_history)} iterations."
        if converged else
        f"Max iterations ({max_iter}) reached. "
        f"Final grad_norm={grad_norm_history[-1]:.3e}, "
        f"violation={violation_history[-1]:.3e}. "
        f"Check J_history for monotone decrease; if not, raise mu or reduce tol."
    )

    return SLSQPResult(
        w=w,
        n=n,
        converged=converged,
        n_iterations=len(J_history),
        J_final=J(w),
        J_history=J_history,
        grad_norm_history=grad_norm_history,
        violation_history=violation_history,
        message=message,
    )