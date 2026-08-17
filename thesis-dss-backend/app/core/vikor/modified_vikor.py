from typing import Sequence, Optional, List
import numpy as np

from app.core.vikor.compromise_index import (
    compute_compromise_index, 
    compute_regret_measure, 
    compute_utility_measure, 
    rank_alternatives
)
from app.core.vikor.decision_matrix import build_decision_matrix, get_best_and_worst_per_criterion
from app.core.vikor.validation import validate_input_data

def validate_compromise_solution(Q_sorted: np.ndarray, S: np.ndarray, R: np.ndarray, sorted_indices: np.ndarray) -> List[int]:
    """
    Validates the compromise solution based on VIKOR's Acceptable Advantage and Stability.
    Returns a list of alternative indices that qualify as valid compromise solutions.
    """
    m = len(Q_sorted)
    if m == 1:
        return [int(sorted_indices[0])]

    A1_idx = int(sorted_indices[0])
    A2_idx = int(sorted_indices[1])
    
    # 1. Acceptable Advantage (DQ)
    DQ = 1.0 / (m - 1)
    acceptable_advantage = (Q_sorted[1] - Q_sorted[0]) >= DQ
    
    # 2. Acceptable Stability
    best_S_idx = int(np.argmin(S))
    best_R_idx = int(np.argmin(R))
    acceptable_stability = (A1_idx == best_S_idx) or (A1_idx == best_R_idx)
    
    compromise_solutions = []
    
    if acceptable_advantage and acceptable_stability:
        # A1 is the single best compromise
        compromise_solutions.append(A1_idx)
    else:
        # A1 and A2 are both compromise solutions
        compromise_solutions.extend([A1_idx, A2_idx])
        
        # If acceptable advantage is not met, find all Am where Q(Am) - Q(A1) < DQ
        if not acceptable_advantage:
            for i in range(2, m):
                if (Q_sorted[i] - Q_sorted[0]) < DQ:
                    compromise_solutions.append(int(sorted_indices[i]))
                else:
                    break
                    
    return compromise_solutions


def modified_vikor(
    data: np.ndarray,
    weights: np.ndarray,
    criteria_types: Sequence[str],
    v: float = 0.5,
    beta: float = 0.0,
    cluster_distances: Optional[np.ndarray] = None
) -> dict:
    """Run the modified VIKOR pipeline including cluster distance integration and validation."""
    data = np.asarray(data, dtype=float)
    weights = np.asarray(weights, dtype=float)
    criteria_types = list(criteria_types)
    
    validate_input_data(data, weights, criteria_types)
    
    normalized = build_decision_matrix(data, criteria_types)
    
    S = compute_utility_measure(normalized, weights)
    R = compute_regret_measure(normalized, weights)
    Q_base = compute_compromise_index(S, R, v=v)
    
    if beta > 0.0:
        if cluster_distances is None:
            raise ValueError("cluster_distances cannot be None when beta > 0.0")
            
        cluster_distances = np.asarray(cluster_distances, dtype=float)
        if cluster_distances.shape[0] != data.shape[0]:
            raise ValueError("cluster_distances length must match number of alternatives")
        
        Q_final = (1.0 - beta) * Q_base + beta * cluster_distances
    else:
        Q_final = Q_base
        
    ranking_indices = rank_alternatives(Q_final)
    Q_sorted = Q_final[ranking_indices]
    
    valid_compromise_set = validate_compromise_solution(Q_sorted, S, R, ranking_indices)
    
    ranking = [
        {
            "alternative_index": int(idx), 
            "rank": int(rank_pos + 1), 
            "Q": float(Q_final[idx]),
            "is_valid_compromise": int(idx) in valid_compromise_set
        }
        for rank_pos, idx in enumerate(ranking_indices)
    ]
    
    return {
        "S": S,
        "R": R,
        "Q_base": Q_base,
        "Q_modified": Q_final,
        "ranking": ranking,
        "compromise_solutions": valid_compromise_set
    }