"""
Implements:
    defuzzify_crisp_matrix(l_matrix, m_matrix, u_matrix, n) -> crisp_matrix
    compute_cr(crisp_matrix, n)                              -> (CI, RI, CR)
    check_consistency(l_matrix, m_matrix, u_matrix, n)       -> ConsistencyResult

Checks whether an expert's pairwise comparison matrix is sufficiently
consistent before passing it to the SLSQP solver. A CR >= 0.1 means the
expert's judgments are too contradictory — the questionnaire should be
revised before running the optimizer.

Saaty's Consistency Ratio:
    CR = CI / RI

    CI (Consistency Index) = (lambda_max - n) / (n - 1)
        where lambda_max = max eigenvalue of the crisp comparison matrix,
        approximated as: lambda_max = (1/n) * sum_i [ (Aw)_i / w_i ]
        with w = normalized column mean weights.

    RI (Random Index) — Saaty's table for n = 1..10:
        n:  1     2     3     4     5     6     7     8     9    10
        RI: 0.00  0.00  0.58  0.90  1.12  1.24  1.32  1.41  1.45  1.49

    CR < 0.1  → acceptable (standard threshold from Saaty 1977)
    CR >= 0.1 → inconsistent, questionnaire should be revised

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

# Standard threshold from Saaty
CR_THRESHOLD = 0.1


@dataclass
class ConsistencyResult:
    """
    Output of check_consistency().

    Attributes
    ----------
    is_consistent : bool
        True if CR < 0.1 (acceptable per Saaty 1977).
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
        Normalized column-mean weights used for lambda_max approximation.
        These are NOT the final FAHP weights (those come from SLSQP) —
        they are an intermediate artifact of the consistency check only.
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
    using Center of Area defuzzification per entry:

        A_crisp[i][j] = (l_ij + m_ij + u_ij) / 3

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
    Compute Saaty's Consistency Ratio for a crisp pairwise comparison matrix.

    Algorithm (Saaty's practical approximation, no eigenvalue solver needed):
    1. Normalize columns: divide each entry by its column sum.
    2. Row means of the normalized matrix = priority weights w_i.
    3. Compute A @ w (matrix-vector product with original matrix).
    4. lambda_max = mean of (Aw)_i / w_i  for all i.
    5. CI = (lambda_max - n) / (n - 1)
    6. RI = _RI_TABLE[n]
    7. CR = CI / RI  (CR = 0 if RI = 0, i.e. n <= 2)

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
        Intermediate priority weights (column-mean method).
    """
    A = np.array(crisp_matrix, dtype=float)

    if n not in _RI_TABLE:
        raise ValueError(
            f"n={n} is outside the supported range [1, 10] for Saaty's RI table. "
            f"For n > 10, extend _RI_TABLE with values from Saaty (1977) or "
            f"Golden & Wang (1989)."
        )

    # Step 1: normalize each column by its sum
    col_sums = np.sum(A, axis=0)   # shape (n,)
    # Guard against zero column sums (degenerate matrix)
    col_sums = np.where(col_sums == 0, 1.0, col_sums)
    A_norm = A / col_sums[np.newaxis, :]   # broadcast division

    # Step 2: priority weights = row means of normalized matrix
    weights = np.mean(A_norm, axis=1)   # shape (n,)

    # Step 3: A @ w
    Aw = A @ weights   # plain matrix-vector product, shape (n,)

    # Step 4: lambda_max = mean of Aw_i / w_i
    # Guard against w_i = 0 (shouldn't happen with valid TFN inputs)
    ratios = np.where(weights > 1e-12, Aw / weights, 0.0)
    lambda_max = float(np.mean(ratios))

    # Step 5: CI
    if n == 1:
        CI = 0.0
    else:
        CI = (lambda_max - n) / (n - 1)

    # Step 6: RI
    RI = _RI_TABLE[n]

    # Step 7: CR
    if RI == 0.0:
        CR = 0.0   # n <= 2: always consistent by definition
    else:
        CR = CI / RI

    return lambda_max, CI, RI, CR, weights


def check_consistency(l_matrix, m_matrix, u_matrix, n):
    """
    Full consistency check pipeline for a TFN pairwise comparison matrix.

    Steps:
        1. Defuzzify TFN matrices to crisp matrix (CoA per entry).
        2. Compute CR via Saaty's column-mean approximation.
        3. Return ConsistencyResult with is_consistent = (CR < 0.1).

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

    is_consistent = CR < CR_THRESHOLD

    if n <= 2:
        message = (
            f"n={n}: consistency is trivially satisfied (RI=0, CR defined as 0)."
        )
    elif is_consistent:
        message = (
            f"CR={CR:.4f} < {CR_THRESHOLD} — CONSISTENT. "
            f"Expert judgments are acceptably consistent. "
            f"Proceed to SLSQP weight extraction."
        )
    else:
        message = (
            f"CR={CR:.4f} >= {CR_THRESHOLD} — INCONSISTENT. "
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