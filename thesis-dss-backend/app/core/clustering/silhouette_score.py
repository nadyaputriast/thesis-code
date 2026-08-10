from typing import Optional
import numpy as np

def _pairwise_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    diff = A[:, np.newaxis, :] - B[np.newaxis, :, :]
    sq_dist = np.sum(diff * diff, axis=2)
    
    return np.sqrt(np.maximum(sq_dist, 0.0))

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
            dist_within = _pairwise_distances(points_c, points_c)
            a_i = (np.sum(dist_within, axis=1)) / (n_c - 1)
        
        # b(i): mean distance to every other cluster, take the min
        b_i = np.full(n_c, np.inf, dtype=float)
        for other_c in unique_labels:
            if other_c == c:
                continue
            points_other = cluster_points[other_c]
            dist_between = _pairwise_distances(points_c, points_other)
            mean_dist_to_other = np.mean(dist_between, axis=1)
            b_i = np.minimum(b_i, mean_dist_to_other)
        
        denom = np.maximum(a_i, b_i)
        # denom == 0 only when a_i==b_i==0, i.e. i is at the exact same
        # coordinates as its own cluster mates AND the nearest other
        # cluster's points -- a fully degenerate tie. Silhouette is conventionally 0 in that case (no separation signal either way)
        denom_safe = np.where(denom == 0.0, 1.0, denom)
        s_c = np.where(denom == 0.0, 0.0, (b_i - a_i) / denom_safe)
        
        s[idx_c] = s_c
        
    return s

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(silhouette_samples(X, labels)))