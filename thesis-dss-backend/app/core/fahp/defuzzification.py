"""
Implements:
    defuzzify_coa(wL, wM, wU)      -> crisp weights (Center of Area)
    normalize_weights(crisp_weights) -> normalized crisp weights summing to 1

This module converts the fuzzy weight triplets (wL_i, wM_i, wU_i) produced
by solve_slsqp() into a single crisp priority weight per criterion, which is
what downstream MCDM steps (VIKOR, ranking) actually consume.

Center of Area (CoA) formula for a triangular fuzzy number (l, m, u):

    CoA(l, m, u) = (l + m + u) / 3

This is the simplest and most widely used defuzzification method for TFNs.
It gives equal weight to all three vertices of the triangle. For the FAHP
context (Wang et al. 2008), this is the standard defuzzification choice
documented in the literature (e.g. Buckley 1985, Chang 1996) — no
justification needed beyond "it is the standard".

Why not centroid of the full triangular area? For a symmetric triangle
(l and u equidistant from m), CoA and centroid coincide. For an
asymmetric triangle they differ by O((u-l)^2 / 12(u-l)) — negligible
for the weight magnitudes produced by the FAHP solver (wU - wL is
typically < 0.3 for n=3-8 criteria). The simpler formula is preferred.

Why normalize after CoA? The CoA weights do NOT necessarily sum to 1 even
though Σ wM_i = 1 is enforced by the solver. That constraint only fixes
the middle values; the lower and upper values spread the sum away from 1.
Normalizing at the end restores the "priority weight" interpretation
(each weight = fraction of total importance).
"""

import numpy as np


def defuzzify_coa(wL, wM, wU):
    """
    Apply Center of Area defuzzification to each fuzzy weight triplet.

    Parameters
    ----------
    wL : array-like, shape (n,)
        Lower bounds of fuzzy weights from solve_slsqp().wL.
    wM : array-like, shape (n,)
        Middle (modal) values from solve_slsqp().wM.
    wU : array-like, shape (n,)
        Upper bounds from solve_slsqp().wU.

    Returns
    -------
    crisp : np.ndarray, shape (n,)
        Un-normalized crisp weights. Sum is approximately 1 but not
        guaranteed exactly (see module docstring). Call normalize_weights()
        if you need exact sum-to-1.
    """
    wL = np.array(wL, dtype=float)
    wM = np.array(wM, dtype=float)
    wU = np.array(wU, dtype=float)

    if not (wL.shape == wM.shape == wU.shape):
        raise ValueError(
            f"wL, wM, wU must have the same shape. "
            f"Got {wL.shape}, {wM.shape}, {wU.shape}."
        )

    crisp = (wL + wM + wU) / 3.0
    return crisp


def normalize_weights(crisp):
    """
    Normalize a crisp weight vector to sum to 1.

    Parameters
    ----------
    crisp : array-like, shape (n,)
        Un-normalized weights (e.g. output of defuzzify_coa()).

    Returns
    -------
    normalized : np.ndarray, shape (n,)
        Weights scaled so that sum == 1.0 exactly.

    Raises
    ------
    ValueError
        If the sum of crisp weights is zero or negative (should never
        happen with valid FAHP weights, since wL_i > 0 for all i).
    """
    crisp = np.array(crisp, dtype=float)
    total = float(np.sum(crisp))

    if total <= 0.0:
        raise ValueError(
            f"Sum of crisp weights is {total:.3e} <= 0. "
            f"This should not happen if the SLSQP solver enforced wL_i > 0. "
            f"Check solver output for zero or negative weights."
        )

    return crisp / total


def defuzzify_and_rank(wL, wM, wU, labels=None):
    """
    Convenience: defuzzify, normalize, and return a ranked list.

    Parameters
    ----------
    wL, wM, wU : array-like, shape (n,)
        Fuzzy weight components from SLSQPResult.
    labels : list[str] or None
        Human-readable criterion names, length n. If None, uses
        ["C1", "C2", ..., "Cn"].

    Returns
    -------
    list of dict, sorted by normalized weight descending:
        [{"rank": 1, "label": "...", "wL": ..., "wM": ..., "wU": ...,
          "crisp": ..., "normalized": ...}, ...]
    """
    wL = np.array(wL, dtype=float)
    wM = np.array(wM, dtype=float)
    wU = np.array(wU, dtype=float)
    n = len(wL)

    if labels is None:
        labels = [f"C{i+1}" for i in range(n)]

    crisp = defuzzify_coa(wL, wM, wU)
    normalized = normalize_weights(crisp)

    entries = []
    for i in range(n):
        entries.append({
            "label": labels[i],
            # Keep the original position: the list is re-sorted below, and
            # callers that zip weights against their input labels would
            # otherwise attach every weight to the wrong criterion.
            "criteria_index": i,
            "wL": float(wL[i]),
            "wM": float(wM[i]),
            "wU": float(wU[i]),
            "crisp": float(crisp[i]),
            "normalized": float(normalized[i]),
        })

    entries.sort(key=lambda e: e["normalized"], reverse=True)
    for rank, entry in enumerate(entries, start=1):
        entry["rank"] = rank

    return entries