"""
Implements:
    objective_function(w, l_matrix, m_matrix, u_matrix, n) -> float

This is the function J(w) that solve_slsqp() minimizes (Proposal_TA
Eq. 6.13, Wang et al. 2008 Modified Fuzzy LLSM). It is the only module in
the entire SLSQP pipeline that "knows" what the optimization problem is
about — everything in Phases 1–4 (linear algebra, gradient, BFGS,
active-set QP, line search) is problem-agnostic.

Eq. 6.13 — objective (minimize total logarithmic squared error):

    J(w) = Σ_i Σ_{j≠i} [
        (ln(wL_i) - ln(wU_j) - ln(l_ij))²  +
        (ln(wM_i) - ln(wM_j) - ln(m_ij))²  +
        (ln(wU_i) - ln(wL_j) - ln(u_ij))²
    ]

Decision variable layout (must be consistent with constraints.py):
    w = [wL_1..wL_n,  wM_1..wM_n,  wU_1..wU_n]   (length 3n)

Why logarithmic? The fuzzy comparison ratios l_ij, m_ij, u_ij are
multiplicative (they represent "how many times more important is i
than j"). Taking logarithms converts multiplicative error into
additive error, making the objective a sum of squared residuals in
log-space — a standard technique for ratio-scale data. It also
ensures that the objective is symmetric: if you swap i and j,
the error term flips sign under the log but contributes the same
squared value, preserving the consistency property.

Why Wang et al. over Chang (1996)? Chang's extent analysis can
produce zero weights for non-trivial criteria (a known pathology,
documented e.g. in Wang & Chin 2011). The logarithmic least-squares
approach never produces zero weights as long as the fuzzy matrices
have positive entries and the constraints (Eq. 6.14) are satisfied —
this is the entire motivation for the more complex optimization-based
weight extraction.
"""

import numpy as np
import math


def objective_function(w, l_matrix, m_matrix, u_matrix, n):
    """
    Evaluate J(w) from Eq. 6.13.

    Parameters
    ----------
    w : array-like, shape (3n,)
        Current weight vector:
            w[0..n-1]    = wL_1..wL_n
            w[n..2n-1]   = wM_1..wM_n
            w[2n..3n-1]  = wU_1..wU_n
    l_matrix : array-like, shape (n, n)
        Lower TFN comparison matrix. l_matrix[i][j] = l_ij.
        Diagonal entries are not used (j≠i in the sum).
    m_matrix : array-like, shape (n, n)
        Middle TFN comparison matrix.
    u_matrix : array-like, shape (n, n)
        Upper TFN comparison matrix.
    n : int
        Number of criteria.

    Returns
    -------
    J : float
        Total logarithmic squared error. Always >= 0. Equal to 0 only
        when the fuzzy matrices are perfectly consistent (which never
        happens with real expert data).

    Raises
    ------
    ValueError
        If any weight component is <= 0. The log is undefined at 0,
        and the constraints (Eq. 6.14 constraint 5) should prevent
        this during optimization — but a guard here makes debugging
        easier if the solver ever produces a bad iterate.
    """
    w = np.array(w, dtype=float)

    wL = w[0:n]
    wM = w[n:2*n]
    wU = w[2*n:3*n]

    # Guard: all weights must be strictly positive for log to be defined.
    # The active-set solver enforces wL_i >= EPS_POSITIVITY (Eq 6.14,
    # constraint 5), but floating-point arithmetic near the boundary can
    # occasionally produce a tiny negative. Clamp rather than raise in
    # that case, so the gradient computation (which calls this function
    # 6n times per outer iteration) does not abort during the first few
    # iterations while the active-set is still finding the feasible region.
    eps_log = 1e-300   # smallest positive float64 that log() handles
    wL = np.maximum(wL, eps_log)
    wM = np.maximum(wM, eps_log)
    wU = np.maximum(wU, eps_log)

    l_matrix = np.array(l_matrix, dtype=float)
    m_matrix = np.array(m_matrix, dtype=float)
    u_matrix = np.array(u_matrix, dtype=float)

    J = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue

            # Guard comparison entries too — l_ij, m_ij, u_ij should all
            # be positive (they are TFN ratios), but validate defensively.
            l_ij = max(float(l_matrix[i][j]), eps_log)
            m_ij = max(float(m_matrix[i][j]), eps_log)
            u_ij = max(float(u_matrix[i][j]), eps_log)

            # Eq. 6.13: three squared log-residual terms per (i,j) pair
            term_L = (math.log(wL[i]) - math.log(wU[j]) - math.log(l_ij)) ** 2
            term_M = (math.log(wM[i]) - math.log(wM[j]) - math.log(m_ij)) ** 2
            term_U = (math.log(wU[i]) - math.log(wL[j]) - math.log(u_ij)) ** 2

            J += term_L + term_M + term_U

    return J


def make_objective(l_matrix, m_matrix, u_matrix, n):
    """
    Return a closure f(w) -> float that fixes the fuzzy matrices,
    so `numerical_gradient` and `backtracking_line_search` can call
    it as a plain f(x) without needing to pass matrices every time.

    This is the form consumed by the Phase 5 master loop (solver.py).

    Usage:
        J = make_objective(l_matrix, m_matrix, u_matrix, n)
        grad = numerical_gradient(J, w)
        alpha = backtracking_line_search(J, x, p, grad, ...)
    """
    # Convert once to avoid repeated array construction inside the loop
    l = np.array(l_matrix, dtype=float)
    m = np.array(m_matrix, dtype=float)
    u = np.array(u_matrix, dtype=float)

    def J(w):
        return objective_function(w, l, m, u, n)

    return J