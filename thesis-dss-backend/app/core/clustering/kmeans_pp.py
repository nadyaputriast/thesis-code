from typing import Tuple, Optional
import numpy as np

# Euclidean distance
def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    diff = a - b
    return float(np.sqrt(np.sum(diff * diff)))

def pairwise_sq_distances(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Squared Euclidean distances, shape (n_samples, k), via the matrix
    identity ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x.c.

    The previous implementation materialised an (n_samples, k, n_features)
    difference tensor on every Lloyd iteration. For 9,000 customers, k=10,
    d=4 that is 360k temporary floats per iteration, times ~40 iterations,
    times 160 fits in the elbow sweep. The BLAS formulation is several
    times faster and allocates one (n_samples, k) block instead.
    """
    X = np.asarray(X, dtype=float)
    centroids = np.asarray(centroids, dtype=float)

    x_sq = np.einsum("ij,ij->i", X, X)[:, np.newaxis]
    c_sq = np.einsum("ij,ij->i", centroids, centroids)[np.newaxis, :]

    sq = X @ centroids.T
    sq *= -2.0
    sq += x_sq
    sq += c_sq
    # Floating-point cancellation can yield a tiny negative value for a
    # point that sits exactly on a centroid; WCSS must never go negative.
    np.maximum(sq, 0.0, out=sq)
    return sq

# K-means start initialization
def kmeans_pp_init(X: np.ndarray, k: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    n_samples = X.shape[0]
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > n_samples:
        raise ValueError(f"k={k} exceeds n_samples={n_samples}")
    
    rng = rng or np.random.default_rng()
    centroids = np.zeros((k, X.shape[1]), dtype=float)
    
    # step 1: first centroid uniformly at random
    first_idx = rng.integers(0, n_samples)
    centroids[0] = X[first_idx]
    
    # squared distance to the nearest chosen centroid so far, so update incremently as each new centroid is added
    closest_sq_dist = np.sum((X - centroids[0]) ** 2, axis=1)
    for i in range(1, k):
        total = np.sum(closest_sq_dist)
        if total <= 0.0:
            # every remaining point incides exactly with an already chosen centroid
            probs = np.full(n_samples, 1.0 / n_samples)
        else:
            probs = closest_sq_dist / total
        
        next_idx = rng.choice(n_samples, p=probs)
        centroids[i] = X[next_idx]
        
        # update running "distance to the nearest chosen centroid" with the newly added centroid
        new_sq_dist = np.sum((X - centroids[i]) ** 2, axis=1)
        closest_sq_dist = np.minimum(closest_sq_dist, new_sq_dist)
    
    return centroids

def random_init(X: np.ndarray, k: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Uniformly sample k distinct data points as initial centroids.
    This is the "vanilla" K-Means initialization used as the baseline
    for the K-Means++ ablation study (see kmeans_pp_init for the
    distance-weighted variant).
    """
    X = np.asarray(X, dtype=float)
    n_samples = X.shape[0]
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > n_samples:
        raise ValueError(f"k={k} exceeds n_samples={n_samples}")

    rng = rng or np.random.default_rng()
    indices = rng.choice(n_samples, size=k, replace=False)
    return X[indices].copy()

# Lloyd's algoritm (assignment + centroid update), driven by the K-Means++ init above
def assign_clusters(X: np.ndarray, centroids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sq_dist_matrix = pairwise_sq_distances(X, centroids)
    labels = np.argmin(sq_dist_matrix, axis=1)
    sq_distances = sq_dist_matrix[np.arange(X.shape[0]), labels]
    return labels, sq_distances

def compute_centroids(X: np.ndarray,
                      labels: np.ndarray,
                      k: int,
                      rng: Optional[np.random.Generator] = None
                      ) -> np.ndarray:
    """
    Recompute centroids as the mean of their members.

    Uses one np.bincount per feature instead of k boolean masks. The old
    mask loop allocated a length-n boolean array plus a fancy-indexed copy
    for every cluster on every Lloyd iteration -- with 4,344 iterations in
    a single RFM run that was the second-largest cost in the pipeline.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    n_features = X.shape[1]

    counts = np.bincount(labels, minlength=k)
    centroids = np.zeros((k, n_features), dtype=float)

    for j in range(n_features):
        sums = np.bincount(labels, weights=X[:, j], minlength=k)
        np.divide(sums, counts, out=centroids[:, j], where=counts > 0)

    empty_clusters = np.flatnonzero(counts == 0)
    if len(empty_clusters):
        filled = np.flatnonzero(counts > 0)
        if len(filled):
            filled_centroids = centroids[filled]
            sq_dist_to_filled = pairwise_sq_distances(X, filled_centroids)
            nearest_filled_sq_dist = np.min(sq_dist_to_filled, axis=1)
        else:
            global_mean = X.mean(axis=0, keepdims=True)
            nearest_filled_sq_dist = np.sum((X - global_mean) ** 2, axis=1)
        
        remaining_candidates = nearest_filled_sq_dist.copy()
        for j in empty_clusters:
            farthest_idx = int(np.argmax(remaining_candidates))
            centroids[j] = X[farthest_idx]
            remaining_candidates[farthest_idx] = -np.inf
    return centroids

def kmeans_pp_fit(X: np.ndarray,
                  k: int,
                  max_iter: int = 300,
                  tol: float = 1e-4,
                  n_init: int = 10,
                  random_state: Optional[int] = None,
                  init_method: str = "kmeans++"
                  ) -> Tuple[np.ndarray, np.ndarray, float, int]:
    X = np.asarray(X, dtype=float)
    seed_seq = np.random.SeedSequence(random_state)
    child_seeds = seed_seq.spawn(n_init)
    
    best_centroids = None
    best_labels = None
    best_wcss = np.inf
    best_n_iter = 0
    
    for restart in range(n_init):
        rng = np.random.default_rng(child_seeds[restart])
        if init_method == "kmeans++":
            centroids = kmeans_pp_init(X, k, rng=rng)
        elif init_method == "random":
            centroids = random_init(X, k, rng=rng)
        else:
            raise ValueError(f"init_method must be 'kmeans++' or 'random', got {init_method!r}.")

        n_iter_used = max_iter
        for iteration in range(max_iter):
            labels, sq_distances = assign_clusters(X, centroids)
            new_centroids = compute_centroids(X, labels, k, rng=rng)

            diff = new_centroids - centroids
            shift = np.sqrt(np.sum(diff ** 2, axis=1))

            centroids = new_centroids
            
            if np.max(shift) < tol:
                n_iter_used = iteration + 1
                break
        
        labels, sq_distances = assign_clusters(X, centroids)
        wcss = float(np.sum(sq_distances))
        
        if wcss < best_wcss:
            best_wcss = wcss
            best_centroids = centroids
            best_labels = labels
            best_n_iter = n_iter_used
            
    return best_centroids, best_labels, best_wcss, best_n_iter