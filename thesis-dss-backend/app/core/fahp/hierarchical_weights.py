"""
Implements Eq 6.15 (Proposal_TA, p.22):

    w_global_k = w_lokal_k * w_utama_j

Combines a subcriterion's locally-solved SLSQP/defuzzified weight with its
parent main-criterion's weight to produce the final global weight vector
that VIKOR actually consumes as `weights`.

Only needed if your criteria structure has two levels (main criteria +
subcriteria under each). If your questionnaire is a flat single-level
list of criteria, skip this file entirely -- the SLSQP + defuzzification
output IS already your final weight vector.

Pure Python/NumPy elementwise arithmetic only -- no numpy.linalg, no
scipy -- consistent with the from-scratch policy.
"""

from typing import Dict, List, Sequence
import numpy as np


def compute_global_weights(
    main_weights: Dict[str, float],
    local_weights: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """
    Eq 6.15: w_global_k = w_lokal_k * w_utama_j

    Parameters
    ----------
    main_weights : dict
        {main_criterion_label: crisp_normalized_weight}
        Output of defuzzify_and_rank() at the top level, collapsed into
        a label -> weight dict. Must sum to ~1.0.
    local_weights : dict
        {main_criterion_label: {subcriterion_label: crisp_normalized_weight}}
        Each inner dict is the output of defuzzify_and_rank() run
        SEPARATELY for the subcriteria under that one main criterion.
        Each inner dict must sum to ~1.0 (subcriteria weights are
        normalized *within* their own parent, not globally).

    Returns
    -------
    dict
        {subcriterion_label: global_weight}, flattened across all main
        criteria. Sums to ~1.0 over the whole set (since each parent's
        share of 1.0 is redistributed proportionally to its children).

    Raises
    ------
    ValueError
        If a main criterion referenced in local_weights has no entry in
        main_weights (or vice versa -- every main criterion with
        subcriteria must have both), or if either weight set doesn't
        sum close to 1.0 (defuzzification should already guarantee
        this; a mismatch here means something upstream is broken).
    """
    main_labels = set(main_weights.keys())
    local_labels = set(local_weights.keys())

    missing_main = local_labels - main_labels
    if missing_main:
        raise ValueError(
            f"local_weights references main criteria not present in "
            f"main_weights: {missing_main}. Every main criterion with "
            f"subcriteria must have a top-level weight."
        )

    main_sum = sum(main_weights.values())
    if not np.isclose(main_sum, 1.0, atol=1e-4):
        raise ValueError(
            f"main_weights must sum to ~1.0, got {main_sum:.6f}. "
            f"Check defuzzify_and_rank() output upstream."
        )

    global_weights: Dict[str, float] = {}

    for main_label, sub_dict in local_weights.items():
        w_utama_j = main_weights[main_label]

        sub_sum = sum(sub_dict.values())
        if not np.isclose(sub_sum, 1.0, atol=1e-4):
            raise ValueError(
                f"Subcriteria weights under '{main_label}' must sum to "
                f"~1.0, got {sub_sum:.6f}."
            )

        for sub_label, w_lokal_k in sub_dict.items():
            global_weights[sub_label] = w_lokal_k * w_utama_j

    return global_weights


def global_weights_to_vector(
    global_weights: Dict[str, float],
    label_order: Sequence[str],
) -> np.ndarray:
    """
    Convert the {label: weight} dict from compute_global_weights() into
    the plain ordered np.ndarray that modified_vikor()'s `weights`
    parameter expects.

    Parameters
    ----------
    global_weights : dict
        Output of compute_global_weights().
    label_order : sequence of str
        Explicit column order matching your decision matrix's criteria
        columns. Order must be provided explicitly (not inferred from
        dict order) since dict iteration order must match the decision
        matrix's column order exactly, and getting that silently wrong
        would misalign every weight with the wrong criterion column.

    Returns
    -------
    np.ndarray, shape (len(label_order),)
        Weight vector in the exact order requested. Sums to ~1.0.

    Raises
    ------
    KeyError
        If a label in label_order has no corresponding weight (a real
        bug, not something to silently default to 0 -- a missing
        criterion weight would silently zero out that criterion's
        influence on every VIKOR ranking downstream).
    """
    missing = [label for label in label_order if label not in global_weights]
    if missing:
        raise KeyError(
            f"label_order references criteria with no computed weight: "
            f"{missing}. Every criterion column in your decision matrix "
            f"must have a corresponding global weight."
        )

    return np.array([global_weights[label] for label in label_order], dtype=float)