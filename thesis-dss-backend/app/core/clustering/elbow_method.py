from typing import List, Dict, Any, Optional
import numpy as np

from app.core.clustering.kmeans_pp import kmeans_pp_fit

# WCSS
def compute_wcss(sq_distances: np.ndarray) -> float:
    return float(np.sum(np.asarray(sq_distances, dtype=float)))

# Kmax bound
def compute_kmax(n_samples: int, hard_cap: Optional[int] = 10) -> int:
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    raw_kmax = int(np.floor(np.sqrt(n_samples))) + 1
    if hard_cap is None:
        return raw_kmax
    return min(raw_kmax, hard_cap)

# Elbow sweep (run K-means++ across a range of k)
def run_elbow_search(X: np.ndarray,
                     k_min: int = 3,
                     k_max: int = 10,
                     max_iter: int = 300,
                     tol: float = 1e-4,
                     n_init: int = 10,
                     random_state: Optional[int] = None,
                     init_method: str = "kmeans++"
                     ) -> List[Dict[str, Any]]:
    if k_min < 1 or k_max < k_min:
        raise ValueError(f"Invalid range: k_min={k_min}, k_max={k_max}")
    
    results = []
    for k in range(k_min, k_max + 1):
        centroids, labels, wcss, n_iter = kmeans_pp_fit(
            X,
            k=k,
            max_iter=max_iter,
            tol=tol,
            n_init=n_init,
            random_state=random_state,
            init_method=init_method
        )
        results.append({
			"k": k,
   			"centroids": centroids,
			"labels": labels,
			"wcss": wcss,
			"n_iter": n_iter,
		})
    return results

# Automatic elbow point
def detect_elbow_point(k_values: np.ndarray, wcss_values: np.ndarray) -> int:
    k_values = np.asarray(k_values, dtype=float)
    wcss_values = np.asarray(wcss_values, dtype=float)
    
    if len(k_values) < 3:
        raise ValueError(
            "detect_elbow_point needs at least 3 (k, WCSS) points "
            "(one interior point to test against the chord)"
        )
        
    # step 1: normalize both axes to [0, 1]
    k_span = k_values.max() - k_values.min()
    wcss_span = wcss_values.max() - wcss_values.min()
    k_norm = (k_values - k_values.min()) / (k_span if k_span > 0 else 1.0)
    wcss_norm = (wcss_values - wcss_values.min()) / (wcss_span if wcss_span > 0 else 1.0)
    
    # step 2: chord from (k_norm[0], wcss_norm[0]) to (k_norm[-1], wcss_norm[-1])
    p1 = np.array([k_norm[0], wcss_norm[0]])
    p2 = np.array([k_norm[-1], wcss_norm[-1]])
    chord_vec = p2 - p1
    chord_len = np.sqrt(np.sum(chord_vec ** 2))
    
    if chord_len < 1e-12:
        return int(k_values[0])
    
    # step 3: perpendicular distance of every point to the chord, via the standard 2D point-to-line distance formula:
    # dist = |cross(chord_vec, point - p1)| / |chord_vec|
    points = np.stack([k_norm, wcss_norm], axis=1)
    vec_to_points = points - p1
    cross = chord_vec[0] * vec_to_points[:, 1] - chord_vec[1] * vec_to_points[:, 0]
    distances = np.abs(cross) / chord_len
    
    # step 4: argmax over interior points only (index 0 and -1 are the chord's own endpoints and trivially have distance 0)
    interior_distances = distances[1:-1]
    best_interior_idx = int(np.argmax(interior_distances))
    elbow_idx = best_interior_idx + 1
    
    return int(k_values[elbow_idx])