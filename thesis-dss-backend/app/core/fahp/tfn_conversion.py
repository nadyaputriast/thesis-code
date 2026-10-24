"""
Implements:
    linguistic_to_tfn(intensity)           -> (l, m, u)
    reciprocal_tfn(l, m, u)               -> (l', m', u')
    build_tfn_matrix(intensity, n, fill_lower=True) -> l, m, u arrays
    build_tfn_matrix_from_crisp(crisp_matrix, n) -> l, m, u arrays
    verify_reciprocal_property(l, m, u, n) -> (bool, violations)

Scale from proposal Table 6.1 (DEFINED METHOD -- do not change casually):
    Intensity 1       : (1, 1, 1)
    Intensity k (2..9): ((k-1)/2, k/2, (k+1)/2)
    Reciprocal        : (1/u, 1/m, 1/l)

This is NOT the standard (k-1, k, k+1) Saaty fuzzification. The modal
value is k/2, not k, so the 1-9 judgments are compressed onto a [1, 5]
range (intensity 9 has modal 4.5; intensity 2 has the same modal value
as intensity 1). That is intentional per Table 6.1, and it is why the
FAHP weights differ materially from crisp AHP priorities: for the
consistent matrix [[1,3,5],[1/3,1,3],[1/5,1/3,1]] this path returns
~0.478/0.317/0.205, while Saaty's geometric mean gives
0.637/0.258/0.105. If the scale ever changes, Table 6.1 and the
methodology chapter must change with it -- and the TFN tests in
tests/core/test_fahp_consistency.py (Part A1) will fail on purpose.
"""
import numpy as np
import warnings

# Verbatim Table 6.1 values. See the module docstring for the semantics:
# the modal value is k/2 for k >= 2, not k.
_TFN_SCALE = {
    1: (1.0,  1.0,  1.0),
    2: (0.5,  1.0,  1.5),
    3: (1.0,  1.5,  2.0),
    4: (1.5,  2.0,  2.5),
    5: (2.0,  2.5,  3.0),
    6: (2.5,  3.0,  3.5),
    7: (3.0,  3.5,  4.0),
    8: (3.5,  4.0,  4.5),
    9: (4.0,  4.5,  5.0),
}

def linguistic_to_tfn(intensity):
    if intensity not in _TFN_SCALE:
        raise ValueError(
            f"Intensity {intensity} is out of range. Valid range: 1-9. "
            f"Got {intensity}."
        )
    return _TFN_SCALE[intensity]

def _tfn_for_ratio(value):
    """
    Map one Saaty ratio cell to its TFN.

    Accepts an integer 1..9 (preferred side is the row criterion) or its
    reciprocal 1/k (preferred side is the column criterion). Non-representable
    values are rejected instead of being rounded silently: the form only emits
    intensity/preferred pairs, so anything else is a caller bug.
    """
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"Saaty ratio must be finite and > 0; got {value!r}.")

    if value >= 1.0:
        k = int(round(value))
        if k > 9 or abs(value - k) > 1e-9:
            raise ValueError(
                f"Saaty ratio {value!r} is not representable: use an integer "
                f"1-9, or send the reciprocal side via preferred='j'."
            )
        return linguistic_to_tfn(k)

    reciprocal_k = int(round(1.0 / value))
    if reciprocal_k > 9 or abs(value - 1.0 / reciprocal_k) > 1e-9:
        raise ValueError(
            f"Saaty ratio {value!r} is not representable: use 1/k for an "
            f"integer k in 1-9, or send the other side via preferred='j'."
        )
    return reciprocal_tfn(*linguistic_to_tfn(reciprocal_k))

def reciprocal_tfn(l, m, u):
    return (1.0/u, 1.0/m, 1.0/l)

def build_tfn_matrix(intensity_matrix, n, fill_lower=True):
    l = np.ones((n, n), dtype=float)
    m = np.ones((n, n), dtype=float)
    u = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                l[i,j] = m[i,j] = u[i,j] = 1.0
            elif i < j:
                li, mi, ui = _tfn_for_ratio(intensity_matrix[i][j])
                l[i,j], m[i,j], u[i,j] = li, mi, ui
                if fill_lower:
                    lp, mp, up = reciprocal_tfn(li, mi, ui)
                    l[j,i], m[j,i], u[j,i] = lp, mp, up
            else:
                if not fill_lower:
                    li, mi, ui = _tfn_for_ratio(intensity_matrix[i][j])
                    l[i,j], m[i,j], u[i,j] = li, mi, ui
    return l, m, u

def build_tfn_matrix_from_crisp(crisp_matrix, n):
    crisp_matrix = np.array(crisp_matrix, dtype=float)
    if np.any(crisp_matrix <= 0):
        zeros = np.argwhere(crisp_matrix <= 0)
        raise ValueError(
            f"Saaty comparison matrix must have all strictly positive entries "
            f"(scale 1-9). Found non-positive value(s) at positions "
            f"(row, col) = {zeros.tolist()[:5]}. Check the input matrix."
        )
    
    # Validate diagonal = 1
    if not np.allclose(np.diag(crisp_matrix), 1.0):
        raise ValueError(
            "Diagonal of a pairwise comparison matrix must be 1.0. "
            f"Got diagonal = {np.diag(crisp_matrix).tolist()}."
        )
    
    # Validate approximate reciprocity (a_ij * a_ji ≈ 1)
    # Warn only, don't raise -- some manually-entered matrices have slight drift
    reciprocity_error = np.abs(crisp_matrix * crisp_matrix.T - 1.0)
    max_err = np.max(reciprocity_error)
    if max_err > 0.01:
        warnings.warn(
            f"Pairwise comparison matrix is not reciprocal "
            f"(max |a_ij * a_ji - 1| = {max_err:.4f}). Solver will still run, "
            f"but consistency check may fail."
        )
        
    l = np.ones((n, n), dtype=float)
    m = np.ones((n, n), dtype=float)
    u = np.ones((n, n), dtype=float)
    
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            val = float(crisp_matrix[i,j])
            if val >= 1.0:
                k = int(round(val))
                li, mi, ui = linguistic_to_tfn(k)
            else:
                k = int(round(1.0 / val))
                li, mi, ui = reciprocal_tfn(*linguistic_to_tfn(k))
            l[i,j], m[i,j], u[i,j] = li, mi, ui
        
    return l, m, u
    
def verify_reciprocal_property(l, m, u, n, tol=1e-6):
    violations = []
    for i in range(n):
        for j in range(i+1, n):
            err_l = abs(l[i,j] * u[j,i] - 1.0)
            err_m = abs(m[i,j] * m[j,i] - 1.0)
            err_u = abs(u[i,j] * l[j,i] - 1.0)
            if err_l > tol or err_m > tol or err_u > tol:
                violations.append(
                    f"[{i},{j}]: l*u'={l[i,j]*u[j,i]:.4f} "
                    f"m*m'={m[i,j]*m[j,i]:.4f} u*l'={u[i,j]*l[j,i]:.4f}"
                )
    return len(violations) == 0, violations