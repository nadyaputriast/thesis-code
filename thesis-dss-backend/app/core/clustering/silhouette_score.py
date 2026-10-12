from typing import Optional
import numpy as np

_MAX_BLOCK_ELEMENTS = 4_000_000

def _row_dist_sums(A: np.ndarray, B: np.ndarray, max_elems: int = _MAX_BLOCK_ELEMENTS) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(
            f"A and B must be 2D; got shapes {A.shape} and {B.shape}."
        )
    if A.shape[1] != B.shape[1]:
        raise ValueError(
            f"A and B must have same feature count; got {A.shape[1]} "
            f"and {B.shape[1]}."
        )

    n_a = A.shape[0]
    n_b = B.shape[0]
    d = A.shape[1]

    # Fixed-memory block size: guarantee block * n_b * d <= max_elems.
    block = max(1, max_elems // max(1, n_b * d))

    sums = np.empty(n_a, dtype=float)
    for start in range(0, n_a, block):
        end = min(start + block, n_a)
        # (block, 1, d) - (1, n_b, d) -> (block, n_b, d), then reduce
        diff = A[start:end, np.newaxis, :] - B[np.newaxis, :, :]
        sq = diff * diff
        sums[start:end] = np.sqrt(sq.sum(axis=2)).sum(axis=1)

    return sums

def silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    n_samples = X.shape[0]
    unique_labels = np.unique(labels)
    
    if len(unique_labels) < 2:
        raise ValueError(
			"silhouette_samples requires at least 2 distinct clusters "
            f"(got {len(unique_labels)}). Silhouette is undefined for a "
            "single cluster -- there is no 'nearest other cluster' b(i) "
            "to compare against."
		)
        
    cluster_indices = {c: np.where(labels == c)[0] for c in unique_labels}
    cluster_points = {c: X[idx] for c, idx in cluster_indices.items()}
    
    s = np.zeros(n_samples, dtype=float)
    
    for c in unique_labels:
        idx_c = cluster_indices[c]
        points_c = cluster_points[c]
        n_c = len(idx_c)
        
        # a(i): mean distance to other points in the same cluster
        if n_c == 1:
            a_i = np.zeros(1, dtype=float)
        else:
            row_sums = _row_dist_sums(points_c, points_c)
            a_i = row_sums / (n_c - 1)
        
        # b(i): mean distance to every other cluster, take the min
        b_i = np.full(n_c, np.inf, dtype=float)
        for other_c in unique_labels:
            if other_c == c:
                continue
            points_other = cluster_points[other_c]
            row_sums = _row_dist_sums(points_c, points_other)
            mean_dist_to_other = row_sums / len(points_other)
            b_i = np.minimum(b_i, mean_dist_to_other)
        
        denom = np.maximum(a_i, b_i)
        # denom == 0 only when a_i==b_i==0, i.e. i is at the exact same
        # coordinates as its own cluster mates AND the nearest other
        # cluster's points -- a fully degenerate tie. Silhouette is conventionally 0 in that case (no separation signal either way)
        denom_safe = np.where(denom == 0.0, 1.0, denom)
        s_c = np.where(denom == 0.0, 0.0, (b_i - a_i) / denom_safe)
        
        if n_c == 1:
            s_c = np.zeros(1, dtype=float)

        s[idx_c] = s_c
        
    return s

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(silhouette_samples(X, labels)))