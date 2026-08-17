from typing import Sequence
import numpy as np


def compute_utility_measure(
    normalized_matrix: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute VIKOR utility measure S_i from the normalized distance-to-best matrix."""
    normalized_matrix = np.asarray(normalized_matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if normalized_matrix.ndim != 2:
        raise ValueError(f"normalized_matrix must be 2D; got shape {normalized_matrix.shape}")
    if weights.shape[0] != normalized_matrix.shape[1]:
        raise ValueError("weights length must match number of criteria")

    if np.any(weights < 0.0):
        raise ValueError("weights must be non-negative")

    total_weight = np.sum(weights)
    if np.isclose(total_weight, 0.0):
        raise ValueError("sum of weights must be positive")

    S = np.sum((normalized_matrix * weights[np.newaxis, :]), axis=1)
    return S


def compute_regret_measure(
    normalized_matrix: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute VIKOR regret measure R_i = max_j [w_j * normalized_ij]."""
    normalized_matrix = np.asarray(normalized_matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if normalized_matrix.ndim != 2:
        raise ValueError(f"normalized_matrix must be 2D; got shape {normalized_matrix.shape}")
    if weights.shape[0] != normalized_matrix.shape[1]:
        raise ValueError("weights length must match number of criteria")

    if np.any(weights < 0.0):
        raise ValueError("weights must be non-negative")

    weighted = normalized_matrix * weights[np.newaxis, :]
    return np.max(weighted, axis=1)


def compute_compromise_index(
    S: np.ndarray,
    R: np.ndarray,
    v: float = 0.5,
) -> np.ndarray:
    """Compute VIKOR compromise index Q_i."""
    S = np.asarray(S, dtype=float)
    R = np.asarray(R, dtype=float)

    if S.shape != R.shape:
        raise ValueError(f"S and R must have same shape; got {S.shape} and {R.shape}")

    S_min, S_max = np.min(S), np.max(S)
    R_min, R_max = np.min(R), np.max(R)

    denom_s = S_max - S_min
    denom_r = R_max - R_min

    # Hardcoded degenerate fallback per proposal spec
    if np.isclose(denom_s, 0.0) or np.isclose(denom_r, 0.0):
        return np.zeros_like(S)

    s_term = (S - S_min) / denom_s
    r_term = (R - R_min) / denom_r

    Q = v * s_term + (1.0 - v) * r_term
    return Q


def rank_alternatives(Q: np.ndarray) -> np.ndarray:
    """Return alternative indices ordered from best to worst by lowest Q value."""
    Q = np.asarray(Q, dtype=float)
    return np.argsort(Q)


def vikor_scores(
    normalized_matrix: np.ndarray,
    weights: np.ndarray,
    criteria_types: Sequence[str],
    v: float = 0.5,
) -> dict:
    """Convenience function returning S, R, Q, and ranking from a normalized VIKOR matrix."""
    normalized_matrix = np.asarray(normalized_matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)

    S = compute_utility_measure(normalized_matrix, weights)
    R = compute_regret_measure(normalized_matrix, weights)
    Q = compute_compromise_index(S, R, v=v)
    ranking = rank_alternatives(Q)

    return {
        "S": S,
        "R": R,
        "Q": Q,
        "ranking": ranking,
    }
