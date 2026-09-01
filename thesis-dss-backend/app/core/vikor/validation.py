"""
Implements:
    validate_input_data(data, weights, criteria_types,
                        check_weight_sum=True,
                        weight_sum_tolerance=1e-4) -> None

Pre-flight validation for the modified VIKOR pipeline (modified_vikor.py).
Called as the very first line of modified_vikor(), before any
normalization or ranking computation begins.

Why this exists as a separate check instead of just letting downstream
code fail naturally: it WOULD fail naturally -- decision_matrix.py's
_validate_matrix_shape() checks data vs criteria_types, and
compute_utility_measure() / compute_regret_measure() in
compromise_index.py both check weights vs the normalized matrix shape.
But those checks fire deep inside the call stack, after some work has
already happened, and their error messages are scoped to whatever that
one function was doing. Putting one consolidated check at the entry
point catches every input problem before any computation starts, with
a message that describes the whole picture (data shape + weights +
criteria_types together).

Not validated here (out of scope for this function, by design):
    - cluster_distances: shape-checked directly inside modified_vikor()
      once beta > 0 is confirmed. cluster_distances is optional and its
      validity depends on beta, not on data/weights/criteria_types alone.
"""

from typing import Sequence
import numpy as np

_VALID_CRITERIA_TYPES = {"benefit", "cost"}

# Matches the convention already used in hierarchical_weights.py
# (compute_global_weights: "must sum to ~1.0, atol=1e-4") -- kept
# identical so both "weights must sum to 1" checks in this codebase
# agree with each other instead of using different thresholds.
_WEIGHT_SUM_TOLERANCE = 1e-4


def validate_input_data(
    data: np.ndarray,
    weights: np.ndarray,
    criteria_types: Sequence[str],
    check_weight_sum: bool = True,
    weight_sum_tolerance: float = _WEIGHT_SUM_TOLERANCE,
) -> None:
    """
    Validate the three core inputs to modified_vikor() before any
    normalization or ranking computation begins.

    Parameters
    ----------
    data : array-like, shape (m, n)
        Decision matrix: m alternatives (rows) x n criteria (columns).
    weights : array-like, shape (n,)
        Criterion weights. Expected to sum to ~1.0, as produced by
        defuzzify_and_rank() / normalize_weights() in the FAHP pipeline
        (or global_weights_to_vector() for hierarchical criteria).
    criteria_types : sequence of str, length n
        Each entry must be "benefit" or "cost".
    check_weight_sum : bool, optional (default True)
        If True, raise when weights don't sum to ~1.0. Set False only if
        you deliberately want raw/unnormalized importance scores to pass
        through -- note S_i/R_i/Q_i are only interpretable as
        priority-weighted normalized distances when weights ARE
        normalized, so this changes what the output means, not just
        whether an error is raised.
    weight_sum_tolerance : float, optional
        Absolute tolerance for the weights-sum-to-1 check.

    Raises
    ------
    ValueError
        On any structural or numerical problem with the inputs. Every
        message names the specific offending value/shape/index.
    """
    data = np.asarray(data, dtype=float)

    if data.ndim != 2:
        raise ValueError(
            f"data must be a 2D array (alternatives x criteria); got shape {data.shape}."
        )

    m, n = data.shape

    if m == 0:
        raise ValueError("data has zero rows -- at least one alternative is required.")
    if n == 0:
        raise ValueError("data has zero columns -- at least one criterion is required.")

    if not np.all(np.isfinite(data)):
        bad_rows, bad_cols = np.where(~np.isfinite(data))
        positions = list(zip(bad_rows.tolist(), bad_cols.tolist()))
        raise ValueError(
            f"data contains {len(positions)} NaN/Inf value(s), first few at "
            f"(row, col) = {positions[:5]}. VIKOR's best/worst-per-criterion "
            f"normalization (decision_matrix.py) will silently propagate "
            f"these into every downstream S_i/R_i/Q_i -- fix the source data "
            f"rather than letting this through."
        )

    criteria_types = list(criteria_types)

    if len(criteria_types) != n:
        raise ValueError(
            f"criteria_types has {len(criteria_types)} entries but data has "
            f"{n} columns -- these must match 1:1 (one type per criterion column)."
        )

    invalid_types = sorted({c for c in criteria_types if c not in _VALID_CRITERIA_TYPES})
    if invalid_types:
        raise ValueError(
            f"criteria_types contains unsupported value(s) {invalid_types}. "
            f"Only {sorted(_VALID_CRITERIA_TYPES)} are allowed (case-sensitive)."
        )

    weights = np.asarray(weights, dtype=float)

    if weights.ndim != 1:
        raise ValueError(f"weights must be a 1D array; got shape {weights.shape}.")

    if weights.shape[0] != n:
        raise ValueError(
            f"weights has length {weights.shape[0]} but data has {n} columns "
            f"-- every criterion needs exactly one weight."
        )

    if not np.all(np.isfinite(weights)):
        raise ValueError(f"weights contains NaN or Inf: {weights.tolist()}.")

    if np.any(weights < 0.0):
        negative_idx = np.where(weights < 0.0)[0].tolist()
        raise ValueError(
            f"weights must be non-negative; negative value(s) at index(es) "
            f"{negative_idx} (values: {weights[negative_idx].tolist()})."
        )

    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0:
        raise ValueError(
            f"weights sum to {weight_sum:.6f} -- at least one weight must be "
            f"strictly positive, or S_i/R_i/Q_i collapse to 0 for every "
            f"alternative identically (no criterion has any influence)."
        )

    if check_weight_sum and not np.isclose(weight_sum, 1.0, atol=weight_sum_tolerance):
        raise ValueError(
            f"weights sum to {weight_sum:.6f}, expected ~1.0 (tolerance "
            f"{weight_sum_tolerance:.0e}). This usually means weights were "
            f"passed in before normalize_weights() / global_weights_to_vector() "
            f"ran, or the wrong array was passed. Pass check_weight_sum=False "
            f"if unnormalized weights are genuinely intended here."
        )