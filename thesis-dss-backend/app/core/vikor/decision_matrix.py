from typing import Iterable, List, Sequence, Tuple
import numpy as np


def _validate_matrix_shape(data: np.ndarray, criteria_types: Sequence[str]) -> None:
    if data.ndim != 2:
        raise ValueError(f"data must be a 2D array; got shape {data.shape}")
    if len(criteria_types) != data.shape[1]:
        raise ValueError(
            f"Number of criteria types ({len(criteria_types)}) does not match "
            f"number of columns in data ({data.shape[1]})."
        )
        
    valid_types = {"benefit", "cost"}
    for c in criteria_types:
        if c not in valid_types:
            raise ValueError(f"Unsupported criteria type '{c}'. Use 'benefit' or 'cost'.")

def get_best_and_worst_per_criterion(
    matrix: np.ndarray,
    criteria_types: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return best and worst values per criterion for VIKOR normalization.

    INPUT MUST BE IN RANK SCALE (1..6), per Tabel 7.3 / Eq. 6.18-6.19:
      - benefit : rank 1 = best condition,        rank 6 = worst condition
      - cost    : rank 1 = worst/most dangerous,  rank 6 = best/safest

    The matrix is NOT raw performance scores. If you have raw scores
    (higher = better for benefit, lower = better for cost), do NOT reuse
    this function -- silently reinterpreting rank as score will invert
    the final VIKOR ranking. Add an explicit `scale` parameter and flip
    the min/max logic if raw-score input is genuinely needed downstream.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"matrix must be 2D; got shape {matrix.shape}")

    best = np.empty(matrix.shape[1], dtype=float)
    worst = np.empty(matrix.shape[1], dtype=float)

    for j, ctype in enumerate(criteria_types):
        column = matrix[:, j]
        if ctype == "benefit":
            best[j] = np.min(column)  # Rank 1 is best
            worst[j] = np.max(column) # Rank 6 is worst
        else:
            best[j] = np.max(column)  # Rank 6 is safest
            worst[j] = np.min(column) # Rank 1 is most dangerous

    return best, worst


def normalize_decision_matrix(
    data: np.ndarray,
    criteria_types: Sequence[str],
) -> np.ndarray:
    """Normalize a decision matrix using the standard VIKOR distance-to-best form."""
    data = np.asarray(data, dtype=float)
    _validate_matrix_shape(data, criteria_types)

    best, worst = get_best_and_worst_per_criterion(data, criteria_types)
    normalized = np.zeros_like(data, dtype=float)
    
    for j, ctype in enumerate(criteria_types):
        denom = best[j] - worst[j]
        if np.isclose(denom, 0.0):
            normalized[:, j] = 0.0
        else:
            normalized[:, j] = (best[j] - data[:, j]) / denom
    
    return normalized


def build_decision_matrix(
    data: np.ndarray,
    criteria_types: Sequence[str],
) -> np.ndarray:
    """Compatibility wrapper: returns the normalized matrix as used in VIKOR."""
    return normalize_decision_matrix(data, criteria_types)