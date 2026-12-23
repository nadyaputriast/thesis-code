from typing import Sequence
import numpy as np
from app.core.vikor.modified_vikor import modified_vikor

def compute_spearman_rho(rank_base: np.ndarray, rank_compare: np.ndarray) -> float:
    """Eq 6.27: Compute Spearman's Rank Correlation rs."""
    n = len(rank_base)
    if n < 2:
        return 1.0
    
    pos_base = np.zeros(n)
    pos_compare = np.zeros(n)
    
    for pos, alt_idx in enumerate(rank_base):
        pos_base[alt_idx] = pos + 1
        
    for pos, alt_idx in enumerate(rank_compare):
        pos_compare[alt_idx] = pos + 1
        
    d_sq = (pos_base - pos_compare)**2
    sum_d_sq = np.sum(d_sq)
    
    rho = 1.0 - (6.0 * sum_d_sq) / (n**3 - n)
    return float(rho)

def evaluate_stability(
    data: np.ndarray, 
    weights: np.ndarray, 
    criteria_types: Sequence[str], 
    cluster_distances: np.ndarray,
    baseline_v=0.5,
    baseline_beta=0.0,
) -> dict:
    """Sweep v and beta across 121 combinations to compute TRS and Spearman metrics.
    Stores the full modified_vikor() result for every scenario
    (not just the ranking indices), so a caller that needs one specific scenario
    (e.g. the headline (v, beta) scenario used elsewhere in the pipeline)
    can look it up here instead of paying for a second, duplicated modified_vikor() call"""
    data = np.asarray(data, dtype=float)
    weights = np.asarray(weights, dtype=float)
    cluster_distances = np.asarray(cluster_distances, dtype=float)

    v_values = np.round(np.linspace(0.0, 1.0, 11), 1)
    beta_values = np.round(np.linspace(0.0, 1.0, 11), 1)
    
    # Baseline condition (v=0.5, beta=0.0)
    baseline_res = modified_vikor(data, weights, criteria_types, v=baseline_v, beta=baseline_beta, cluster_distances=cluster_distances)
    baseline_rank = np.array([item["alternative_index"] for item in baseline_res["ranking"]])
    baseline_top = baseline_rank[0]
    
    results = []
    stable_top_count_full = 0
    stable_top_count_unique = 0
    total_unique = 0
    
    for v in v_values:
        for beta in beta_values:
            res = modified_vikor(data, weights, criteria_types, v=v, beta=beta, cluster_distances=cluster_distances)
            current_rank = np.array([item["alternative_index"] for item in res["ranking"]])
            current_top = current_rank[0]
            
            rho = compute_spearman_rho(baseline_rank, current_rank)
            is_top_stable = bool(current_top == baseline_top)
            
            if is_top_stable:
                stable_top_count_full += 1
            
            # De-duplicate beta=1 rows for TRS_unique
            is_unique_scenario = not (beta == 1.0 and v != baseline_v)  # only beta=1.0 rows with v != 0.5 are duplicates of the baseline scenario
            
            if is_unique_scenario:
                total_unique += 1
                if is_top_stable:
                    stable_top_count_unique += 1
                    
            results.append({
                "v": float(v),
                "beta": float(beta),
                "ranking": current_rank.tolist(),
                "spearman_rho": rho,
                "top_stable": is_top_stable,
                # full result kept so callers can reuse a specific scenario (e.g. the headline (v, beta)) without re-running modified_vikor()
                "full_result": res,
            })
            
    # Eq 6.26: TRS
    trs_full = (stable_top_count_full / 121.0) * 100.0
    trs_unique = (stable_top_count_unique / float(total_unique)) * 100.0
    
    return {
        "baseline_v": baseline_v,
        "baseline_beta": baseline_beta,
        "trs_full_percent": trs_full,
        "trs_unique_percent": trs_unique,
        "scenarios": results
    }
    
def find_scenario(stability_report: dict, v: float, beta: float) -> dict:
    """Look up one specific (v, beta) scenario's full modified_vikor() result
    from an evaluate_stability() report, instead of calling modified_vikor again
    for a scenario that is already inside the 121-combination sweep.

    Values are rounded to the nearest 0.1 grid point; API routes should reject
    off-grid values before calling this. Raises KeyError if the rounded
    (v, beta) is not present in the report."""
    v_r, beta_r = round(float(v), 1), round(float(beta), 1)
    for scenario in stability_report["scenarios"]:
        if scenario["v"] == v_r and scenario["beta"] == beta_r:
            return scenario["full_result"]
    raise KeyError(
        f"No scenario found for v={v_r}, beta={beta_r}. evaluate_stability() only sweeps multiples of 0.1 in [0.0, 1.0]."
    )
    
def rank_change_count(base_rank: np.ndarray, new_rank: np.ndarray) -> int:
    """Count how many alternatives changed positions between two rankings."""
    base_rank = np.asarray(base_rank, dtype=int)
    new_rank = np.asarray(new_rank, dtype=int)
    
    if base_rank.shape != new_rank.shape:
        raise ValueError("base_rank and new_rank must have the same shape")
    
    return int(np.sum(base_rank != new_rank))