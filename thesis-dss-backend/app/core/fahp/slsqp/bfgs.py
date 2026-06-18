"""
Implements:
    bfgs_update(B, s, y) -> B_new

This is the curvature-tracking half of the optimizer backbone. SLSQP
does not recompute the true Hessian of J at every iteration (that would
require second derivatives of a log-based objective, which is both
expensive and unnecessary) — instead it builds up an *approximation*
B to the Hessian incrementally, using only gradient differences
observed along the optimization path. This approximation feeds the
QP subproblem in Phase 3.
"""

import numpy as np


def bfgs_update(B, s, y):
    """
    Apply one BFGS rank-2 update to the Hessian approximation B.

        B_new = B + (y yᵗ)/(yᵗs) − (B s sᵗ B)/(sᵗ B s)

    Parameters
    ----------
    B : array-like, shape (n, n)
        Current Hessian approximation (symmetric, positive definite
        by construction if previous updates were all applied validly).
    s : array-like, shape (n,)
        Step taken: s = x_new - x_old.
    y : array-like, shape (n,)
        Gradient change observed over that step: y = grad_new - grad_old.

    Returns
    -------
    B_new : np.ndarray, shape (n, n)
        Updated Hessian approximation. If the curvature condition
        yᵗs > 0 is not satisfied, B is returned UNCHANGED (the update
        is skipped for this iteration) — see "Safety check" below.

    Safety check: skip condition (yᵗs <= 0)
    -----------------------------------------
    The BFGS update is only guaranteed to preserve positive-definiteness
    of B when the curvature condition yᵗs > 0 holds. This is not a
    cosmetic detail — if you apply the formula anyway when yᵗs <= 0,
    B can pick up negative eigenvalues. A Hessian approximation that
    is no longer positive definite can make the QP subproblem in
    Phase 3 produce a search direction p that is not a descent
    direction at all, derailing convergence (or making the line search
    in Phase 4 fail repeatedly). So: skip, don't force it.

    A small numerical tolerance (rather than a strict `<= 0`) is used
    to also reject near-zero yᵗs, where the update would be valid in
    exact arithmetic but numerically explosive (dividing by something
    close to zero).
    """
    B = np.array(B, dtype=float)
    s = np.array(s, dtype=float)
    y = np.array(y, dtype=float)

    ys = float(y @ s)  # yᵗs, a scalar (plain dot product, not np.linalg)

    # --- safety check: curvature condition ---
    # Reject both negative and numerically-negligible yᵗs.
    curvature_tolerance = 1e-10
    if ys <= curvature_tolerance:
        # Skip the update this iteration; return B unchanged.
        return B.copy()

    Bs = B @ s                      # vector, shape (n,)
    sBs = float(s @ Bs)             # sᵗ B s, a scalar

    if abs(sBs) < curvature_tolerance:
        # sᵗBs in the denominator of the second term is also at risk
        # of being ~0 in degenerate cases (e.g. B already singular from
        # an earlier skipped/garbled step). Guard the same way.
        return B.copy()

    term1 = np.outer(y, y) / ys          # (y yᵗ) / (yᵗs)
    term2 = np.outer(Bs, Bs) / sBs       # (B s)(B s)ᵗ / (sᵗ B s)
    # Note: (B s sᵗ B) = (Bs)(Bs)ᵗ since B is symmetric, i.e. sᵗB = (Bs)ᵗ.

    B_new = B + term1 - term2
    return B_new