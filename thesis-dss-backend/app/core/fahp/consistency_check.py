"""
Implements:
    defuzzify_crisp_matrix(l_matrix, m_matrix, u_matrix, n) -> crisp_matrix
    compute_cr(crisp_matrix, n)                              -> (CI, RI, CR)
    check_consistency(l_matrix, m_matrix, u_matrix, n)       -> ConsistencyResult

Checks whether an expert's pairwise comparison matrix is sufficiently
consistent before passing it to the SLSQP solver. A CR > 0.1 means the
expert's judgments are too contradictory -- the questionnaire should be
revised before running the optimizer.

Saaty's Consistency Ratio, per Proposal_TA Eq. 6.6-6.12:
    CR = CI / RI

    Eq 6.6  -- Defuzzify the fuzzy comparison matrix via Center of Area:
               a_ij = (l_ij + m_ij + u_ij) / 3
    Eq 6.7  -- Row Geometric Mean: GM_i = (prod_j a_ij) ^ (1/n)
    Eq 6.8  -- Normalize to priority weights: w_i = GM_i / sum_k GM_k
    Eq 6.9  -- (A*w)_i = sum_j a_ij * w_j
    Eq 6.10 -- lambda_i = (A*w)_i / w_i
               lambda_max = mean of lambda_i across all i
    Eq 6.11 -- CI (Consistency Index) = (lambda_max - n) / (n - 1)
    Eq 6.12 -- CR (Consistency Ratio) = CI / RI

    RI (Random Index) -- Saaty's table for n = 1..10 (proposal Table 6.2):
        n:  1     2     3     4     5     6     7     8     9    10
        RI: 0.00  0.00  0.58  0.90  1.12  1.24  1.32  1.41  1.45  1.49

    CR <= 0.1  -> acceptable (proposal p.21: "valid jika CR <= 0,1")
    CR > 0.1   -> inconsistent, questionnaire should be revised

"""

import numpy as np
from dataclasses import dataclass


# Saaty's Random Index table — n=1 through n=10
# Source: Saaty, T.L. (1977). A scaling method for priorities in hierarchical
# structures. Journal of Mathematical Psychology, 15(3), 234–281.
_RI_TABLE = {
    1:  0.00,
    2:  0.00,
    3:  0.58,
    4:  0.90,
    5:  1.12,
    6:  1.24,
    7:  1.32,
    8:  1.41,
    9:  1.45,
    10: 1.49,
}

# Standard threshold from Saaty. Proposal p.21: "valid jika CR <= 0,1"
# -- inclusive, so use <= (not <) everywhere this threshold is checked.
CR_THRESHOLD = 0.1


@dataclass
class ConsistencyResult:
    """
    Output of check_consistency().

    Attributes
    ----------
    is_consistent : bool
        True if CR <= 0.1 (acceptable per Saaty 1977, proposal Eq. 6.12).
    CR : float
        Consistency Ratio.
    CI : float
        Consistency Index.
    RI : float
        Random Index for this n.
    lambda_max : float
        Approximate dominant eigenvalue of the crisp matrix.
    n : int
        Number of criteria.
    crisp_weights : np.ndarray, shape (n,)
        Normalized geometric-mean priority weights (Eq 6.7/6.8) used for
        the lambda_max approximation. These are NOT the final FAHP
        weights (those come from SLSQP) -- they are an intermediate
        artifact of the consistency check only.
    message : str
        Human-readable interpretation.
    """
    is_consistent: bool
    CR: float
    CI: float
    RI: float
    lambda_max: float
    n: int
    crisp_weights: np.ndarray
    message: str


def defuzzify_crisp_matrix(l_matrix, m_matrix, u_matrix, n):
    """
    Convert TFN comparison matrices into a single crisp comparison matrix
    using Center of Area defuzzification per entry (Eq 6.6):

        a_ij = (l_ij + m_ij + u_ij) / 3

    This is applied entry-by-entry (not to weight vectors) to produce
    a standard crisp AHP comparison matrix for the consistency check.

    Parameters
    ----------
    l_matrix, m_matrix, u_matrix : array-like, shape (n, n)
    n : int

    Returns
    -------
    crisp_matrix : np.ndarray, shape (n, n)
        Crisp pairwise comparison matrix. Diagonal = 1.0.
        Satisfies approximate reciprocal property: A[i,j] ≈ 1/A[j,i].
    """
    l = np.array(l_matrix, dtype=float)
    m = np.array(m_matrix, dtype=float)
    u = np.array(u_matrix, dtype=float)

    crisp = (l + m + u) / 3.0

    # Enforce exact diagonal = 1 (floating point may drift slightly)
    for i in range(n):
        crisp[i, i] = 1.0

    return crisp


def compute_cr(crisp_matrix, n):
    """
    Compute Saaty's Consistency Ratio for a crisp pairwise comparison
    matrix, using the Geometric Mean method specified in
    Proposal_TA Eq. 6.7-6.12 (NOT the column-sum-normalization
    approximation -- that is a different, more common textbook shortcut,
    but it is not what this proposal specifies).

    Algorithm (Eq 6.7-6.12):
    1. Eq 6.7: Row geometric mean  GM_i = (prod_j a_ij) ^ (1/n)
    2. Eq 6.8: Normalize           w_i = GM_i / sum_k GM_k
    3. Eq 6.9: (A*w)_i = sum_j a_ij * w_j
    4. Eq 6.10: lambda_i = (A*w)_i / w_i ; lambda_max = mean_i(lambda_i)
    5. Eq 6.11: CI = (lambda_max - n) / (n - 1)
    6. RI = _RI_TABLE[n]  (Table 6.2)
    7. Eq 6.12: CR = CI / RI  (CR = 0 if RI = 0, i.e. n <= 2)

    Parameters
    ----------
    crisp_matrix : array-like, shape (n, n)
        Output of defuzzify_crisp_matrix().
    n : int

    Returns
    -------
    lambda_max : float
    CI : float
    RI : float
    CR : float
    weights : np.ndarray, shape (n,)
        Geometric-mean priority weights (Eq 6.7/6.8).
    """
    A = np.array(crisp_matrix, dtype=float)

    if n not in _RI_TABLE:
        raise ValueError(
            f"n={n} is outside the supported range [1, 10] for Saaty's RI table. "
            f"For n > 10, extend _RI_TABLE with values from Saaty (1977) or "
            f"Golden & Wang (1989)."
        )

    # Step 1 (Eq 6.7): Geometric Mean per row (GM_i)
    product_row = np.prod(A, axis=1)
    GM = np.power(product_row, 1.0 / n)

    # Step 2 (Eq 6.8): Normalize to get priority weights (w_i)
    sum_GM = np.sum(GM)
    if np.isclose(sum_GM, 0.0):
        weights = np.ones(n) / n  # Fallback for extreme degenerate cases
    else:
        weights = GM / sum_GM

    # Step 3 (Eq 6.9): A @ w
    Aw = A @ weights   # plain matrix-vector product, shape (n,)

    # Step 4 (Eq 6.10): lambda_max = mean of Aw_i / w_i
    # Guard against w_i = 0 (shouldn't happen with valid TFN inputs)
    ratios = np.where(weights > 1e-12, Aw / weights, 0.0)
    lambda_max = float(np.mean(ratios))

    # Step 5 (Eq 6.11): CI
    if n == 1:
        CI = 0.0
    else:
        CI = (lambda_max - n) / (n - 1)

    # Step 6: RI (Table 6.2)
    RI = _RI_TABLE[n]

    # Step 7 (Eq 6.12): CR
    if RI == 0.0:
        CR = 0.0   # n <= 2: always consistent by definition
    else:
        CR = CI / RI

    return lambda_max, CI, RI, CR, weights


def check_consistency(l_matrix, m_matrix, u_matrix, n):
    """
    Full consistency check pipeline for a TFN pairwise comparison matrix.

    Steps:
        1. Defuzzify TFN matrices to crisp matrix (Eq 6.6, CoA per entry).
        2. Compute CR via Saaty's Geometric Mean method (Eq 6.7-6.12).
        3. Return ConsistencyResult with is_consistent = (CR <= 0.1).

    Parameters
    ----------
    l_matrix, m_matrix, u_matrix : array-like, shape (n, n)
        TFN comparison matrices from build_tfn_matrix().
    n : int

    Returns
    -------
    ConsistencyResult
    """
    crisp = defuzzify_crisp_matrix(l_matrix, m_matrix, u_matrix, n)
    lambda_max, CI, RI, CR, weights = compute_cr(crisp, n)

    # Proposal p.21: "valid jika CR <= 0,1" -- inclusive boundary.
    is_consistent = CR <= CR_THRESHOLD

    if n <= 2:
        message = (
            f"n={n}: consistency is trivially satisfied (RI=0, CR defined as 0)."
        )
    elif is_consistent:
        message = (
            f"CR={CR:.4f} <= {CR_THRESHOLD} — CONSISTENT. "
            f"Expert judgments are acceptably consistent. "
            f"Proceed to SLSQP weight extraction."
        )
    else:
        message = (
            f"CR={CR:.4f} > {CR_THRESHOLD} — INCONSISTENT. "
            f"Expert judgments are too contradictory. "
            f"Review and revise the questionnaire responses before "
            f"running the SLSQP solver. "
            f"(lambda_max={lambda_max:.4f}, CI={CI:.4f}, RI={RI:.4f})"
        )

    return ConsistencyResult(
        is_consistent=is_consistent,
        CR=CR,
        CI=CI,
        RI=RI,
        lambda_max=lambda_max,
        n=n,
        crisp_weights=weights,
        message=message,
    )
    
def check_consistency_from_crisp(crisp_matrix, n):
    """
    Saaty consistency check on a CRISP matrix, no TFN roundtrip.

    Standard FAHP practice (Buckley 1985; Csutora & Buckley 2001):
    check CR on the crisp input, then fuzzify.

    The TFN-based check_consistency() runs CoA defuzzification first,
    which does not preserve crisp values (CoA(intensity 3) = 1.5, not 3)
    nor reciprocity. That makes it a test of the TFN scale, not of the
    expert's judgments.
    """
    crisp = np.array(crisp_matrix, dtype=float)

    for i in range(n):
        crisp[i, i] = 1.0

    lambda_max, CI, RI, CR, weights = compute_cr(crisp, n)
    is_consistent = CR <= CR_THRESHOLD

    if n <= 2:
        message = f"n={n}: consistency trivially satisfied (RI=0, CR=0)."
    elif is_consistent:
        message = (
            f"CR={CR:.4f} <= {CR_THRESHOLD} — CONSISTENT (crisp check). "
            f"Proceed to SLSQP weight extraction."
        )
    else:
        message = (
            f"CR={CR:.4f} > {CR_THRESHOLD} — INCONSISTENT (crisp check). "
            f"Revise the pairwise comparisons. "
            f"(lambda_max={lambda_max:.4f}, CI={CI:.4f}, RI={RI:.4f})"
        )

    return ConsistencyResult(
        is_consistent=is_consistent,
        CR=CR, CI=CI, RI=RI,
        lambda_max=lambda_max, n=n,
        crisp_weights=weights,
        message=message,
    )